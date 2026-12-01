"""Parallelize contact generation while preserving the original 32-lane allocation order."""
import ast
from functools import lru_cache
from types import FunctionType

import warp as wp
from warp.utils import array_scan

from holomotion.src.evaluation.reference_tracking.canonical_gpu.row_kernels import RowContinues


class PerWarpCounter(ast.NodeTransformer):
    def visit_Name(self, node):
        if node.id == "nacon_out" and isinstance(node.ctx, ast.Load):
            return ast.copy_location(ast.parse("nacon_out[tid // 32]", mode="eval").body, node)
        return node


@lru_cache(None)
def grouped_kernel(kernel):
    original = kernel.func
    fn = FunctionType(original.__code__, original.__globals__, original.__name__,
                      original.__defaults__, original.__closure__)
    fn.__qualname__ = original.__qualname__
    fn.__annotations__ = dict(original.__annotations__, nacon_out=wp.array2d(dtype=int))
    module = wp.get_module(kernel.module.name + "_per_warp_counter")
    wp.set_module_options(dict(kernel.module.options), module=module)
    return wp.Kernel(fn, key=kernel.key+"_per_warp_counter", module=module,
                     options={"enable_backward":False}, code_transformers=[PerWarpCounter()])


@wp.kernel(enable_backward=False)
def start_cursors(prefix: wp.array[int], total: wp.array[int], cursors: wp.array2d[int]):
    group = wp.tid()
    start = int(0)
    if group > 0:
        start = prefix[group - 1]
    cursors[group, 0] = total[0] + start


@wp.kernel(enable_backward=False)
def finish_count(prefix: wp.array[int], total: wp.array[int]):
    total[0] += prefix[prefix.shape[0] - 1]


def launch(launch_kernel, kernel, kwargs, buffers):
    dim = kwargs["dim"]
    count = dim if isinstance(dim, int) else dim[0]
    groups = (count+31)//32
    inputs, outputs = kwargs["inputs"], kwargs["outputs"]
    total = outputs[-1]
    key = (total.ptr, count, wp.get_stream(total.device).is_capturing)
    if key not in buffers:
        buffers[key] = (wp.zeros((groups,1),dtype=int,device=total.device),
                        wp.empty(groups,dtype=int,device=total.device))
    cursors, prefix = buffers[key]
    cursors.zero_()
    transformed = grouped_kernel(kernel)
    args = list(inputs)
    index = list(kernel.func.__annotations__).index("naconmax_in")
    if inputs[index] != outputs[0].shape[0]:
        raise ValueError("Unexpected narrowphase contact capacity")
    # write_contact reserves a counter before its bounds check. A zero capacity
    # counts exactly the same contacts without writing any output packet.
    args[index] = 0
    private_outputs = [*outputs[:-1], cursors]
    launch_kernel(transformed, dim=count, block_dim=32, inputs=args, outputs=private_outputs)
    array_scan(cursors.flatten(), prefix, inclusive=True)
    launch_kernel(start_cursors, dim=groups, inputs=[prefix,total], outputs=[cursors])
    launch_kernel(transformed, dim=count, block_dim=32, inputs=inputs, outputs=private_outputs)
    launch_kernel(finish_count, dim=1, inputs=[prefix], outputs=[total])

class ActiveContactWarp(ast.NodeTransformer):
    """Keep original lane assignments and visit only allocated contacts."""

    def __init__(self, capacity):
        self.capacity = capacity

    def visit_FunctionDef(self, node):
        init, guard, *body = node.body
        expected = ast.parse("conid = wp.tid()\nif conid >= nacon_in[0]:\n    return").body
        if [ast.dump(init), ast.dump(guard)] != [ast.dump(x) for x in expected]:
            raise ValueError("Unexpected contact constraint kernel layout")
        loop = ast.parse(
            f"for conid in range(wp.tid(), wp.min({self.capacity}, nacon_in[0]), 32):\n    pass"
        ).body[0]
        loop.body = [RowContinues().visit(item) for item in body]
        node.body = [loop]
        return ast.fix_missing_locations(node)


@lru_cache(None)
def active_constraint_kernel(kernel, capacity):
    module = wp.get_module(kernel.module.name + "_active_warp_" + str(capacity))
    wp.set_module_options(dict(kernel.module.options), module=module)
    return wp.Kernel(
        kernel.func, key=kernel.key + "_active_warp", module=module,
        options={"enable_backward": False, "grid_stride": False},
        code_transformers=[ActiveContactWarp(capacity)],
    )
