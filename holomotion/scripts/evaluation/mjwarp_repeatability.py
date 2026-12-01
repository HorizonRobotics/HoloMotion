"""Local execution order for comparing private MotionChallenge rollouts."""

import json
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from unittest.mock import patch


@contextmanager
def ordered_physics():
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

    def launch(*args, **kwargs):
        kernel = args[0] if args else kwargs["kernel"]
        # These two reductions accumulate into per-world force and gradient.
        # Accumulate rows in their original index order within each world.
        if kernel.key in {
            "_update_constraint_init_qfrc_constraint_sparse__locals__kernel",
            "_update_gradient_grad__locals__kernel",
        }:
            worlds, *row_shape = kwargs["dim"]
            kwargs["dim"] = worlds
            ordered = world_rows(kernel, tuple(row_shape))
            if args:
                return original(ordered, *args[1:], **kwargs)
            kwargs["kernel"] = ordered
            return original(**kwargs)
        if needs_order(kernel):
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


def trace_comparison(first, second):
    """Compare the trace inventories bound to the two CPU-verified results."""

    def inventory(directory):
        result = json.loads((directory / "result.json").read_text())
        return [
            (t["path"], t["samples"], t["sha256"]) for t in result["traces"]
        ]

    left, right = inventory(first), inventory(second)
    return bool(left) and left == right


def require_repeatability(report):
    """Accept a result only if both verified runs agree."""
    if (
        report["changed_success_motions"] != []
        or report["numerically_identical_metrics"] is not True
        or report["identical_trajectory_bytes"] is not True
    ):
        raise RuntimeError(
            "MotionChallenge repeatability failed; see reproduction.json "
            "in the affected suite output"
        )
