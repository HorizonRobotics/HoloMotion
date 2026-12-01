"""Lane-local scratch addressing for the pinned convex grid-stride kernel.

The original collision counters and capacity checks remain unchanged. A lane
finishes each contact before advancing its grid-stride loop, so its temporary
EPA and multicontact rows can be reused for the next contact. Separate lanes
retain separate rows. Neither upstream functions nor their globals are changed.
"""

import ast
import inspect
import sys
import types
from textwrap import dedent

from holomotion.src.env.reference_tracking.collision_workspace import (
    CollisionWorkspace,
)

SCRATCH_ARGUMENTS = frozenset(
    "epa_vert_in epa_vert_index_in epa_face_in epa_pr_in epa_norm2_in "
    "epa_horizon_in multiccd_polygon_in multiccd_clipped_in "
    "multiccd_pnormal_in multiccd_pdist_in multiccd_idx1_in multiccd_idx2_in "
    "multiccd_n1_in multiccd_n2_in multiccd_endvert_in multiccd_face1_in "
    "multiccd_face2_in".split()
)


class ScratchRows(ast.NodeTransformer):
    """Change only temporary-array row subscripts; preserve CCD accounting."""

    def __init__(self):
        self.counts = {}

    def visit_Subscript(self, node):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in SCRATCH_ARGUMENTS
        ):
            index = (
                node.slice.elts[0]
                if isinstance(node.slice, ast.Tuple)
                else node.slice
            )
            if not isinstance(index, ast.Name) or index.id != "ccdid":
                raise ValueError("Unexpected pinned collision scratch index")
            replacement = ast.Name(id="scratch_lane", ctx=ast.Load())
            if isinstance(node.slice, ast.Tuple):
                node.slice.elts[0] = replacement
            else:
                node.slice = replacement
            self.counts[node.value.id] = self.counts.get(node.value.id, 0) + 1
        return self.generic_visit(node)


class PassScratchLane(ast.NodeTransformer):
    def __init__(self):
        self.calls = 0

    def visit_Call(self, node):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "eval_ccd_write_contact"
        ):
            node.args.append(ast.Name(id="tid", ctx=ast.Load()))
            self.calls += 1
        return self.generic_visit(node)


def lane_kernel(wp, original, namespace):
    """Clone the closure's evaluator with a supported Warp AST transformer."""
    function = original.func
    names = function.__code__.co_freevars
    if names.count("eval_ccd_write_contact") != 1 or not function.__closure__:
        raise ValueError("Unexpected pinned convex kernel closure")
    index = names.index("eval_ccd_write_contact")
    evaluator = function.__closure__[index].cell_contents
    tree = ast.parse(dedent(inspect.getsource(evaluator.func)))
    transform = ScratchRows()
    transform.visit(tree)
    if (
        set(transform.counts) != SCRATCH_ARGUMENTS
        or sum(transform.counts.values()) != 20
    ):
        raise ValueError("Unexpected pinned convex scratch accesses")
    module = wp.get_module(
        original.module.name + namespace + "_lane_scratch_v1"
    )
    wp.set_module_options(dict(original.module.options), module=module)
    replacement = wp.Function(
        func=evaluator.func,
        key=evaluator.key + "_lane_scratch_v1",
        namespace=evaluator.namespace,
        module=module,
        code_transformers=[ScratchRows()],
        # Warp's overload signature supplies this additional scalar argument.
        # tid() is evaluated in the kernel, never inside a Warp function.
        overloaded_annotations=dict(evaluator.adj.arg_types, scratch_lane=int),
    )
    cells = list(function.__closure__)
    cells[index] = types.CellType(replacement)
    cloned = types.FunctionType(
        function.__code__,
        function.__globals__,
        function.__name__,
        function.__defaults__,
        tuple(cells),
    )
    cloned.__kwdefaults__ = function.__kwdefaults__
    cloned.__annotations__ = function.__annotations__
    cloned.__module__ = function.__module__
    cloned.__qualname__ = function.__qualname__
    passing = PassScratchLane()
    result = wp.Kernel(
        cloned,
        key=original.key,
        module=module,
        options=dict(original.options),
        code_transformers=[passing],
    )
    if passing.calls != 1:
        raise ValueError("Unexpected pinned convex evaluator calls")
    return result


class LaneCollisionWorkspace(CollisionWorkspace):
    def __init__(self, warp_facade, host, namespace):
        super().__init__(warp_facade)
        self._host = host
        self._namespace = namespace
        self._rows = None
        self._kernels = {}
        self._selected_ids = set()
        self._builder = None
        self._original_capacity = None

    def install(self, original_module):
        private = self._host.module(original_module)
        advance = private.convex_narrowphase
        self._builder = private.ccd_kernel_builder
        private.ccd_kernel_builder = self.kernel_builder

        def narrowphase(model, data, context, collision_table):
            if self._rows is None:
                self._prepare(private, model, data, collision_table)
            return advance(model, data, context, collision_table)

        from mujoco_warp._src import collision_driver

        private.convex_narrowphase = narrowphase
        self._host.module(collision_driver).convex_narrowphase = narrowphase
        private.wp = self

    def _prepare(self, private, model, data, collision_table):
        from mujoco_warp._src.types import DisableBit, GeomType

        counts = model.geom_pair_type_count

        def index(a, b):
            return private.upper_trid_index(len(GeomType), a.value, b.value)

        total = sum(counts[index(*pair)] for pair in collision_table)
        box_pair = (GeomType.BOX, GeomType.BOX)
        box_count = (
            counts[index(*box_pair)] if box_pair in collision_table else 0
        )
        epa = 16 if box_count == total else model.opt.ccd_iterations
        multiccd = (model.opt.disableflags & DisableBit.MULTICCD) == 0
        grids = []
        for first, second in collision_table:
            pair = index(first, second)
            if not counts[pair]:
                continue
            if GeomType.HFIELD in (first, second):
                raise ValueError(
                    "Lane collision scratch does not support heightfields"
                )
            kernel = private.ccd_kernel_builder(
                first.value,
                second.value,
                model.opt.ccd_iterations,
                epa,
                multiccd,
                pair,
                model.block_dim.convex_ccd,
                int(model.opt.warn_overflow),
            )
            grids.append(
                private._ccd_grid_size(
                    kernel, data.naconmax, data.ncollision.device
                )
            )
        if not grids:
            raise ValueError(
                "Lane collision scratch requires convex collision kernels"
            )
        self._rows = max(grids)
        self._original_capacity = data.naccdmax

    def empty(self, shape, dtype=float, device=None, **kwargs):
        if (
            self._rows is None
            or len(shape) != 2
            or shape[0] != self._original_capacity
        ):
            raise ValueError("Unexpected pinned convex scratch allocation")
        if kwargs:
            raise ValueError("Unsupported pinned collision allocation options")
        caller = sys._getframe(1)
        site = (caller.f_code, caller.f_lasti)
        del caller
        return self._acquire(
            (min(shape[0], self._rows), shape[1]), dtype, device, site
        )

    def kernel_builder(self, *args):
        original = self._builder(*args)
        if id(original) not in self._kernels:
            if self._sealed:
                raise RuntimeError("Convex kernel changed after warmup")
            selected = lane_kernel(self._fallback, original, self._namespace)
            self._kernels[id(original)] = selected
            self._selected_ids.add(id(selected))
        return self._kernels[id(original)]

    def selected_kernel(self, kernel, dimension):
        if id(kernel) not in self._selected_ids:
            return kernel
        if not isinstance(dimension, int) or dimension > self._rows:
            raise ValueError("Collision launch exceeds scratch lanes")
        return kernel

    def metadata(self):
        return dict(
            super().metadata(),
            policy="pinned_convex_lane_scratch_v1",
            scratch_rows=self._rows,
            original_ccd_capacity=self._original_capacity,
            capacity_or_kernel_changes=True,
            capacity_changes=False,
            numerical_change=(
                "Temporary row addresses only; CCD counters retained"
            ),
        )
