"""Opt-in FP32 expert GEMM using NVIDIA's grouped cuBLAS API.

Reference: NVIDIA/CUDALibrarySamples/cuBLAS/Level-3/gemmGroupedBatched.
No expert routing, precision, loss or optimizer policy changes are made here.
A plan copies offsets once and is shared by both expert projections and their
input and weight backward. This full backend keeps inactive-expert gradients
explicitly zero; finite rounding deltas are observed in the native short test.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import ctypes
import ctypes.util
import threading

import torch
from torch.autograd.function import once_differentiable


@dataclass(frozen=True)
class GroupPlan:
    experts: int
    rows: int
    indices: tuple[int, ...]
    starts: tuple[int, ...]
    counts: tuple[int, ...]
    offsets: torch.Tensor = field(compare=False, repr=False)


def make_group_plan(offsets, *, experts, rows):
    if offsets.ndim != 1 or offsets.numel() != experts or offsets.dtype != torch.int32:
        raise ValueError('Expected one cumulative int32 end offset per expert')
    ends = offsets.detach().to(device='cpu').tolist()
    start, indices, starts, counts = 0, [], [], []
    for expert, end in enumerate(ends):
        if end < start or end > rows:
            raise ValueError('Offsets must be monotone and bounded by input rows')
        if end > start:
            indices.append(expert); starts.append(start); counts.append(end - start)
        start = end
    if start != rows:
        raise ValueError('Last expert offset must cover every input row')
    return GroupPlan(experts, rows, tuple(indices), tuple(starts), tuple(counts), offsets.detach())


@lru_cache(maxsize=1)
def _library():
    candidates = [ctypes.util.find_library('cublas'), 'libcublas.so.12']
    # Torch's CUDA wheels keep cuBLAS in a sibling nvidia package.
    from pathlib import Path
    candidates += [str(Path(torch.__file__).resolve().parents[1] / 'nvidia/cublas/lib/libcublas.so.12')]
    error = None
    for path in candidates:
        if not path:
            continue
        try:
            lib = ctypes.CDLL(path)
            fn = lib.cublasSgemmGroupedBatched
            break
        except (OSError, AttributeError) as exc:
            error = exc
    else:
        raise RuntimeError('FP32 grouped cuBLAS API is unavailable') from error
    vp, ip, fp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
    fn.argtypes = [vp, ip, ip, ip, ip, ip, fp, vp, ip, vp, ip, fp, vp, ip, ctypes.c_int, ip]
    fn.restype = ctypes.c_int
    for name, args in [('cublasCreate_v2', [ctypes.POINTER(vp)]),
                       ('cublasSetStream_v2', [vp, vp]),
                       ('cublasSetPointerMode_v2', [vp, ctypes.c_int]),
                       ('cublasSetMathMode', [vp, ctypes.c_int])]:
        f = getattr(lib, name); f.argtypes = args; f.restype = ctypes.c_int
    return lib


def _check(status, operation):
    if status != 0:
        raise RuntimeError(f'{operation}: cuBLAS status {status}')


_local = threading.local()


def _handle(device):
    lib = _library()
    if not hasattr(_local, 'handles'):
        _local.handles = {}
    index = torch.cuda.current_device() if device.index is None else device.index
    if index not in _local.handles:
        handle = ctypes.c_void_p()
        _check(lib.cublasCreate_v2(ctypes.byref(handle)), 'create handle')
        _check(lib.cublasSetPointerMode_v2(handle, 0), 'host scalar mode')
        _local.handles[index] = handle
    handle = _local.handles[index]
    _check(lib.cublasSetStream_v2(handle, ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)), 'set stream')
    # Preserve the caller's existing FP32/TF32 policy; never enable BF16/FP16.
    _check(lib.cublasSetMathMode(handle, 3 if torch.backends.cuda.matmul.allow_tf32 else 0), 'set FP32 math mode')
    return lib, handle


def _grouped_product(mode, x, weight, grad_y, plan, out):
    if not plan.indices:
        return out
    k, n = weight.shape[1:]
    if mode == 'forward':
        ta, tb, ms, ns, ks, lda, ldb, ldc = 0, 0, [n] * len(plan.counts), plan.counts, [k] * len(plan.counts), n, k, n
        ap = [weight.data_ptr() + e * k * n * 4 for e in plan.indices]
        bp = [x.data_ptr() + s * k * 4 for s in plan.starts]
        cp = [out.data_ptr() + s * n * 4 for s in plan.starts]
    elif mode == 'input_gradient':
        ta, tb, ms, ns, ks, lda, ldb, ldc = 1, 0, [k] * len(plan.counts), plan.counts, [n] * len(plan.counts), n, n, k
        ap = [weight.data_ptr() + e * k * n * 4 for e in plan.indices]
        bp = [grad_y.data_ptr() + s * n * 4 for s in plan.starts]
        cp = [out.data_ptr() + s * k * 4 for s in plan.starts]
    elif mode == 'weight_gradient':
        ta, tb, ms, ns, ks, lda, ldb, ldc = 0, 1, [n] * len(plan.counts), [k] * len(plan.counts), plan.counts, n, k, n
        ap = [grad_y.data_ptr() + s * n * 4 for s in plan.starts]
        bp = [x.data_ptr() + s * k * 4 for s in plan.starts]
        cp = [out.data_ptr() + e * k * n * 4 for e in plan.indices]
    else:
        raise ValueError('Unknown grouped product')
    groups = len(plan.indices)
    ints = lambda values: (ctypes.c_int * groups)(*values)
    floats = lambda value: (ctypes.c_float * groups)(*([value] * groups))
    # cuBLAS requires device pointer arrays, while geometry and scalars are host arrays.
    pointers = [torch.tensor(v, dtype=torch.int64, device=x.device) for v in (ap, bp, cp)]
    lib, handle = _handle(x.device)
    status = lib.cublasSgemmGroupedBatched(handle, ints([ta] * groups), ints([tb] * groups),
        ints(ms), ints(ns), ints(ks), floats(1.), ctypes.c_void_p(pointers[0].data_ptr()), ints([lda] * groups),
        ctypes.c_void_p(pointers[1].data_ptr()), ints([ldb] * groups), floats(0.),
        ctypes.c_void_p(pointers[2].data_ptr()), ints([ldc] * groups), groups, ints([1] * groups))
    _check(status, mode)
    return out


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, plan):
        if (x.device.type != 'cuda' or weight.device != x.device or
                x.dtype != torch.float32 or weight.dtype != torch.float32):
            raise ValueError('Grouped cuBLAS requires CUDA FP32 inputs and weights')
        if x.ndim != 2 or weight.ndim != 3 or x.shape[1] != weight.shape[1]:
            raise ValueError('Expected [tokens,in] and [experts,in,out]')
        if x.shape[0] != plan.rows or weight.shape[0] != plan.experts:
            raise ValueError('Group plan and tensors disagree')
        if not x.is_contiguous() or not weight.is_contiguous():
            raise ValueError('Expert input and weight must be contiguous')
        out = x.new_empty((x.shape[0], weight.shape[2]))
        with torch.cuda.device(x.device):
            _grouped_product('forward', x, weight, None, plan, out)
        ctx.save_for_backward(x, weight)
        ctx.plan = plan
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        x, weight = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        dx = dw = None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                dx = _grouped_product('input_gradient', x, weight, grad_y, ctx.plan, torch.empty_like(x))
            if ctx.needs_input_grad[1]:
                # Unused experts retain explicit zero gradients and existing momentum semantics.
                dw = _grouped_product('weight_gradient', x, weight, grad_y, ctx.plan, torch.zeros_like(weight))
        return dx, dw, None


def grouped_linear(x, weight, *, offs=None, plan=None):
    if plan is None:
        if offs is None:
            raise ValueError('Expert offsets or a precomputed plan are required')
        plan = make_group_plan(offs, experts=weight.shape[0], rows=x.shape[0])
    return _GroupedLinear.apply(x, weight, plan)


def configure_expert_backend(actor, backend):
    """Explicitly switch only compatible sparse expert blocks; default stays native."""
    if backend not in ('torch', 'cublas_fp32'):
        raise ValueError('Unknown expert GEMM backend')
    blocks = [m for m in actor.modules() if hasattr(m, '_compute_with_grouped_mm')
              and isinstance(getattr(m, 'gate_up_proj', None), torch.Tensor)
              and m.gate_up_proj.ndim == 3]
    if not blocks:
        raise ValueError('No compatible grouped expert blocks in the Actor')
    for block in blocks:
        if backend == 'cublas_fp32' and block.gate_up_proj.dtype != torch.float32:
            raise ValueError('cuBLAS expert backend requires original FP32 expert parameters')
        block.expert_gemm_backend = backend
    return dict(backend=backend,expert_blocks=len(blocks),router_changed=False,precision_changed=False,
                weight_gradient_backend='cublas_fp32_grouped')
