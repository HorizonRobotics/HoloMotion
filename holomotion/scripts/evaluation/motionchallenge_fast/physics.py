"""Deterministic per-world launches for MJWarp 3.11.0."""

import ast

from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from unittest.mock import patch


@lru_cache(maxsize=None)
def _shared_writes(function):
    """Conservatively include indirect calls and implicit array += atomics."""
    return _visit_shared_writes(function, set())


def _visit_shared_writes(function, visiting):
    if id(function) in visiting:
        return False
    visiting.add(id(function))
    try:
        tree = function.adj.tree
        if any(
            (
                isinstance(node, (ast.Attribute, ast.Name))
                and "atomic_" in getattr(node, "attr", getattr(node, "id", ""))
            )
            or (
                isinstance(node, ast.AugAssign)
                and isinstance(node.target, ast.Subscript)
            )
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, (ast.Call, ast.Subscript))
            )
            for node in ast.walk(tree)
        ):
            return True
        _, _, called = function.adj.get_references()
        return any(_visit_shared_writes(child, visiting) for child in called)
    except Exception:
        # An uninspectable kernel cannot safely take the unordered path.
        return True
    finally:
        visiting.remove(id(function))


@contextmanager
def ordered_physics(*, optimize_seed=False):
    import warp as wp
    from mujoco_warp._src import solver

    if version("mujoco-warp") != "3.11.0" or version("warp-lang") != "1.18.0":
        raise RuntimeError(
            "The local launch profile requires MJWarp 3.11.0 and Warp 1.18.0"
        )
    from holomotion.src.evaluation.reference_tracking.canonical_gpu import (
        row_kernels,
    )

    original = wp.launch

    @lru_cache(None)
    def world_rows(kernel, row_shape):
        suffix = "_ordered_world_" + "_".join(map(str, row_shape))
        module = wp.get_module(kernel.module.name + suffix)
        wp.set_module_options(dict(kernel.module.options), module=module)
        return wp.Kernel(
            kernel.func,
            key=kernel.key + "_ordered_world",
            module=module,
            options={"enable_backward": False, "grid_stride": False},
            code_transformers=[row_kernels.BoundedRows(row_shape)],
        )

    @lru_cache(None)
    def needs_order(kernel):
        source = kernel.adj.source
        module = kernel.func.__module__
        # Generated collision and constraint kernels can call atomic helpers.
        return (
            (
                "wp.atomic_" in source
                or "collision" in module
                or "constraint" in module
            )
            and "wp.tile" not in source
            and "syncthreads" not in source
        )

    pair_buffers = {}
    contact_buffers = {}
    motor_rows = {
        "_transmission",
        "_qfrc_actuator",
        "_qderiv_actuator_passive_actuation_sparse",
    }

    def launch(*args, **kwargs):
        kernel = args[0] if args else kwargs["kernel"]
        if optimize_seed and kernel.key == "_primitive_narrowphase__locals__primitive_narrowphase":
            from .ordered_contacts import launch as launch_contacts

            return launch_contacts(original, kernel, kwargs, contact_buffers)
        if optimize_seed and kernel.key == "_efc_contact_init__locals__kernel":
            from .ordered_contacts import active_constraint_kernel

            dim = kwargs["dim"]
            capacity = dim if isinstance(dim, int) else dim[0]
            changed = active_constraint_kernel(kernel, capacity)
            kwargs.update(dim=32, block_dim=32)
            if args:
                return original(changed, *args[1:], **kwargs)
            return original(**dict(kwargs, kernel=changed))
        if kernel.key == "_nxn_broadphase__locals__kernel":
            from .ordered_pairs import broadphase

            if broadphase(original, kernel, kwargs, pair_buffers):
                return
        if kernel.key == "_gravity_force":
            from .focused_kernels import gravity

            kernel_args = kwargs["inputs"] + kwargs["outputs"]
            worlds, bodies, dofs = kwargs["dim"]
            return original(
                gravity, dim=(worlds, dofs), inputs=[*kernel_args, bodies]
            )
        if (
            kernel.key
            == "_update_constraint_init_qfrc_constraint_sparse__locals__kernel"
            and not kernel.adj.resolve_external_reference("COMPACT")
        ):
            from .focused_kernels import warp_force

            result = kwargs["outputs"][0]
            return original(
                warp_force,
                dim=(result.shape[0], 32),
                block_dim=32,
                inputs=kwargs["inputs"],
                outputs=[result],
            )
        # These reductions accumulate into per-world force and gradient.
        # Accumulate rows in their original index order within each world.
        if kernel.key in {
            "_update_constraint_init_qfrc_constraint_sparse__locals__kernel",
            "_update_gradient_grad__locals__kernel",
            "_subtree_com_acc",
            "_crb_accumulate",
            "_cfrc_backward",
        } or (optimize_seed and kernel.key in motor_rows):
            worlds, *row_shape = kwargs["dim"]
            kwargs["dim"] = worlds
            ordered = world_rows(kernel, tuple(row_shape))
            if args:
                return original(ordered, *args[1:], **kwargs)
            kwargs["kernel"] = ordered
            return original(**kwargs)
        if kernel.key == "_update_constraint_efc__locals__kernel":
            from .changed_rows import sort_rows

            result = original(*args, **kwargs)
            if kernel.adj.resolve_external_reference("TRACK_CHANGES"):
                changed_ids, changed_count = kwargs["outputs"][2:4]
                original(
                    sort_rows,
                    dim=kwargs["dim"][0],
                    inputs=[changed_ids, changed_count],
                )
            return result
        dim = kwargs.get("dim")
        if (
            kernel.key
            in {
                "_solve_init_jaref_kernel__locals__kernel",
                "_linesearch_jv_fused_kernel__locals__kernel",
            }
            and isinstance(dim, tuple)
            and len(dim) == 3
            and dim[2] == 1
        ):
            return original(*args, **kwargs)
        if (
            kernel.key
            in {
                "_JTDAJ_sparse__locals__kernel",
                "_update_gradient_h_incremental_sparse__locals__kernel",
            }
            and isinstance(dim, tuple)
            and dim[1:] == (1, 32)
        ):
            kwargs["block_dim"] = 32
            return original(*args, **kwargs)
        if needs_order(kernel) and _shared_writes(kernel):
            kwargs.update(block_dim=32, max_blocks=1)
        return original(*args, **kwargs)

    # One slot still strides through every sparse Hessian group.
    with (
        patch.object(wp, "launch", launch),
        patch.object(
            solver, "_jtdaj_groups_per_world", lambda nworld, njmax: 1
        ),
    ):
        yield
