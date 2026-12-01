"""Owned Torch/JAX optimizer exchange without host-side completion barriers.

Parameter snapshots are copied on the Torch stream and exported read-only.
The DLPack consumer stream waits once for each completed copy group. JAX
never observes mutable model storage. Gradients use reusable Torch storage;
producer allocations stay alive until a recorded copy event has completed.
"""

from collections import defaultdict
from threading import Lock
from weakref import WeakKeyDictionary

import jax
import jax.numpy as jnp
import torch

_gradient_buffers = WeakKeyDictionary()
_pending_transfers = []
_transfer_lock = Lock()


def to_jax(value):
    if isinstance(value, torch.Tensor):
        return jax.dlpack.from_dlpack(value.detach().contiguous())
    return jnp.asarray(value)


def to_torch(value):
    return torch.utils.dlpack.from_dlpack(value)


class ExecutionLease:
    """Retain borrowed inputs until all executable outputs reach Torch streams.

    Export every output, including unused auxiliary values, before recording
    completion events. No single output is assumed to cover other outputs or
    devices. Event queries avoid repeated per-array JAX readiness polling.
    """

    def __init__(self, outputs, inputs):
        self.outputs, self.inputs = outputs, inputs
        self.arrays = tuple(
            x for x in jax.tree.leaves(outputs) if isinstance(x, jax.Array)
        )
        self.views = []
        self.events = None

    def record(self):
        # The caller registers this lease first. If export or event creation
        # fails, readiness checks still protect every original input/output.
        self.views = [to_torch(x) for x in self.arrays]
        events = []
        for device in {x.device for x in self.views if x.is_cuda}:
            with torch.cuda.device(device):
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(device))
            events.append(event)
        self.events = tuple(events)

    def ready(self):
        if self.events:
            return all(event.query() for event in self.events)
        return all(x.is_ready() for x in self.arrays)


def _reap_transfers():
    # A borrowed CUDA allocation cannot use Torch allocator record_stream().
    # Keep the actual producer alive, including when its model is destroyed.
    with _transfer_lock:
        _pending_transfers[:] = [
            entry
            for entry in _pending_transfers
            if not all(event.query() for event in entry[0])
        ]


class _SnapshotExport:
    """Share one stream fence across immutable snapshot exports."""

    def __init__(self, tensor, event, waited_streams):
        self.tensor = tensor
        self.event = event
        self.waited_streams = waited_streams

    def __dlpack_device__(self):
        return self.tensor.__dlpack_device__()

    def __dlpack__(self, stream=None, **kwargs):
        if self.event is None:
            return self.tensor.__dlpack__(stream=stream, **kwargs)
        if stream is None or stream == 1:
            consumer = torch.cuda.default_stream(self.tensor.device)
        elif stream == 2:
            raise BufferError("Per-thread default stream is unsupported")
        else:
            consumer = torch.cuda.ExternalStream(
                stream, device=self.tensor.device
            )
        key = consumer.cuda_stream
        if key not in self.waited_streams:
            consumer.wait_event(self.event)
            self.waited_streams.add(key)
        # The common fence above has already ordered the consumer stream.
        return self.tensor.__dlpack__(stream=-1, **kwargs)


def parameters(model, *, names=None):
    _reap_transfers()
    groups = defaultdict(list)
    for name, value in model.named_parameters():
        if names is None or name in names:
            groups[value.device, value.dtype].append((name, value.detach()))
    snapshots = {}
    for (device, dtype), entries in groups.items():
        # Align each view for zero-copy DLPack consumers, including small
        # biases and noncontiguous source parameters. No RNG is consumed.
        alignment = max(1, 256 // torch.empty((), dtype=dtype).element_size())
        sizes = [value.numel() for _, value in entries]
        padded = [
            max(alignment, (n + alignment - 1) // alignment * alignment)
            for n in sizes
        ]
        packed = torch.empty(sum(padded), device=device, dtype=dtype)
        copies = []
        offset = 0
        for (_, value), size, capacity in zip(
            entries, sizes, padded, strict=True
        ):
            copies.append(packed[offset : offset + size].view(value.shape))
            offset += capacity
        torch._foreach_copy_(copies, [value for _, value in entries])
        event = None
        if device.type == "cuda":
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
        waited_streams = set()
        for (name, _), value in zip(entries, copies, strict=True):
            # The exported tensor retains its packed storage through DLPack.
            snapshots[name] = jax.dlpack.from_dlpack(
                _SnapshotExport(value, event, waited_streams), copy=False
            )
    return snapshots


def buffers(model):
    return {name: to_jax(value) for name, value in model.named_buffers()}


def attach_owned_gradients(model, gradients):
    """Copy gradients asynchronously without mutating JAX storage."""
    _reap_transfers()
    named = [
        (name, p) for name, p in model.named_parameters() if p.requires_grad
    ]
    signature = tuple(
        (
            name,
            id(p),
            p.shape,
            p.dtype,
            p.device,
            torch.cuda.current_stream(p.device).cuda_stream
            if p.is_cuda
            else None,
        )
        for name, p in named
    )
    cached = _gradient_buffers.get(model)
    if cached is None or cached[0] != signature:
        targets = [
            torch.empty_like(p, memory_format=torch.contiguous_format)
            for _, p in named
        ]
        _gradient_buffers[model] = signature, targets
    else:
        targets = cached[1]
    sources = [to_torch(gradients[name]) for name, _ in named]
    for (name, p), source in zip(named, sources, strict=True):
        if source.shape != p.shape:
            raise ValueError(f"Gradient shape differs for {name}")
    devices = {p.device for _, p in named if p.is_cuda}
    try:
        if targets:
            torch._foreach_copy_(targets, sources)
        for (_, p), target in zip(named, targets, strict=True):
            p.grad = target
    finally:
        # Also retain sources after a partially enqueued copy raises. CUDA
        # events establish release readiness without blocking the host.
        events = []
        for device in devices:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            events.append(event)
        if events:
            with _transfer_lock:
                _pending_transfers.append((events, gradients, sources))
