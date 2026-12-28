"""Runtime Tensor assertions with opt-in eager coalescing.

The default path raises immediately. Only a caller holding the collector may
postpone arithmetic-value checks; validate before backward or an optimizer step.
Python shape, dtype, name and index preconditions remain immediate. Callers can
force a Tensor precondition to remain immediate with ``defer=False``.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_active_checks = ContextVar("deferred_tensor_checks", default=None)


def require_tensor(condition, message, error_type=ValueError, *, defer=True):
    if not isinstance(condition, torch.Tensor) or condition.dtype != torch.bool or condition.numel() != 1:
        raise TypeError("Tensor validation requires one boolean tensor")
    if type(defer) is not bool:
        raise TypeError("Tensor validation defer flag must be boolean")
    collector = _active_checks.get() if defer else None
    if collector is None:
        if not bool(condition):
            raise error_type(message)
    else:
        collector.conditions.append((condition.detach().reshape(()), message, error_type))


class DeferredTensorChecks:
    def __init__(self):
        self.conditions = []

    @contextmanager
    def collect(self):
        if _active_checks.get() is not None or self.conditions:
            raise RuntimeError("Use one fresh nonnested collector per capture")
        token = _active_checks.set(self)
        try:
            yield self
        finally:
            _active_checks.reset(token)

    def validate(self, distributed=None, *, device=None):
        """Validate before an optimizer step, optionally rejecting all ranks.

        The original no-argument capture call remains local. Eager distributed
        callers explicitly pass their process group API and device. Assertion
        counts may differ by rank; only a scalar validity flag is reduced.
        """
        active = (distributed is not None and distributed.is_available()
                  and distributed.is_initialized())
        if not self.conditions and not active:
            return
        if self.conditions:
            values = torch.stack([row[0] for row in self.conditions])
            local_valid = values.all()
        else:
            if device is None:
                raise ValueError('Distributed empty tensor checks require an explicit device')
            values = None
            local_valid = torch.ones((), device=device, dtype=torch.bool)
        valid = local_valid.to(torch.int32)
        if active:
            distributed.all_reduce(valid, op=distributed.ReduceOp.MIN)
        if bool(valid):
            return
        # Preserve the local first-failure type/message. Ranks whose inputs
        # passed also stop here, before backward/optimizer side effects.
        if values is not None and not bool(local_valid):
            failed = (~values).nonzero().flatten().cpu().tolist()
            _, message, error_type = self.conditions[failed[0]]
            raise error_type(message)
        raise ValueError('Deferred tensor validation failed on another distributed rank')


_active_constants = ContextVar("capture_static_tensor_constants", default=None)


def _static_value(value):
    if isinstance(value, (tuple, list)):
        return tuple(_static_value(item) for item in value)
    if type(value) in (int, float, bool):
        return value
    raise TypeError("Capture constants must contain Python numeric values")


class StaticTensorConstants:
    """Prepare host constants during warmup; capture only reuses device storage."""
    def __init__(self):
        self.values = {}
        self.frozen = False

    @contextmanager
    def activate(self, *, frozen=False):
        if _active_constants.get() is not None:
            raise RuntimeError("Do not nest static constant preparation")
        previous = self.frozen
        self.frozen = frozen
        token = _active_constants.set(self)
        try:
            yield self
        finally:
            _active_constants.reset(token)
            self.frozen = previous

    def tensor(self, like, value, dtype):
        key = (like.device, dtype, _static_value(value))
        if key not in self.values:
            if self.frozen:
                raise RuntimeError("CUDA capture encountered an unwarmed host constant")
            self.values[key] = torch.tensor(value, dtype=dtype, device=like.device)
        return self.values[key]


def static_indices(like, indices):
    """Keep original advanced indexing; remove only host index allocation."""
    constants = _active_constants.get()
    if constants is None or type(indices) is int:
        return indices
    if isinstance(indices, torch.Tensor):
        if indices.device == like.device:
            return indices
        if indices.device.type != 'cpu' or indices.requires_grad:
            raise ValueError("Only static CPU indices can be prepared")
        indices = indices.tolist()
    if not isinstance(indices, (tuple, list)) or any(type(i) is not int for i in indices):
        raise TypeError("Capture indexing requires static integer indices")
    return constants.tensor(like, indices, torch.long)


def static_tensor(like, value):
    constants = _active_constants.get()
    if constants is None:
        return like.new_tensor(value)
    return constants.tensor(like, value, like.dtype)


class _CaptureProduct(torch.autograd.Function):
    """First-order dense real prod with a device-resident zero predicate.

    PyTorch 2.9 prod_backward reads a global zero count with item(), which is
    forbidden during capture. Keep its forward, nonzero division order and
    global zero fallback; only select the two backward branches on the device.
    Reference: pytorch/pytorch v2.9.1 FunctionsManual.cpp, prod_backward.
    """
    @staticmethod
    def forward(ctx, value, dim):
        if value.ndim == 0 or not value.is_floating_point():
            raise ValueError("Capture product requires a dense real floating tensor with a dimension")
        if not -value.ndim <= dim < value.ndim:
            raise IndexError("Capture product reduction dimension is out of range")
        dim %= value.ndim
        result = value.prod(dim)
        ctx.dim = dim
        ctx.save_for_backward(value, result)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Capture product supports first-order training gradients only")
        value, result = ctx.saved_tensors
        dim = ctx.dim
        grad = grad.unsqueeze(dim)
        if value.numel() == 0:
            return grad.expand_as(value), None
        if value.shape[dim] == 1:
            return grad, None
        zeros = value == 0
        # Use a safe denominator only where division is not the selected branch.
        nonzero_gradient = grad * (result.unsqueeze(dim) / torch.where(zeros, 1., value))
        shape = list(value.shape)
        shape[dim] = 1
        ones = value.new_ones(shape)
        prefix = torch.cat((ones, value.narrow(dim, 0, value.shape[dim] - 1)), dim).cumprod(dim)
        suffix = torch.cat((ones, value.narrow(dim, 1, value.shape[dim] - 1).flip((dim,))), dim).cumprod(dim).flip((dim,))
        zero_gradient = grad * (prefix * suffix)
        # PyTorch chooses this fallback globally if any row contains a zero.
        return torch.where(zeros.any(), zero_gradient, nonzero_gradient), None


def capture_safe_prod(value, dim):
    """Use the unchanged native operation outside explicit capture preparation."""
    if _active_constants.get() is None:
        return value.prod(dim)
    return _CaptureProduct.apply(value, dim)
