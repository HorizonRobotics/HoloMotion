"""Opt-in collection transport and bounded, ordered episode persistence."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import torch
from holomotion.src.data.rollout.windows import write_episode


def numpy_batch(values):
    """One owned host snapshot per dtype/device; retain original dtypes/shapes."""
    groups = {}
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError("Snapshot values must be tensors")
        groups.setdefault((value.device, value.dtype), []).append((name, value))
    result = {}
    for group in groups.values():
        host = torch.cat([value.detach().reshape(-1) for _, value in group]).cpu().numpy().copy()
        offset = 0
        for name, value in group:
            size = value.numel()
            result[name] = host[offset:offset + size].reshape(tuple(value.shape))
            offset += size
    return {name: result[name] for name in values}


def _persist_episode(*args, **kwargs):
    result = []
    write_episode(*args, metadata_sink=result.append, **kwargs)
    return result[0]


class EpisodeWriter:
    """Original writer on bounded worker threads, catalog callbacks in submit order.

    Submitted arrays are owned immutable snapshots. Completion drains every write
    and propagates errors before the caller can publish its COMPLETE marker.
    """
    def __init__(self, workers=0, pending=16):
        if type(workers) is not int or workers < 0 or type(pending) is not int or pending < 1:
            raise ValueError("Invalid episode writer concurrency")
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers else None
        self.pending = deque()
        self.limit = pending
        self.closed = False
        self.max_pending = 0

    def _drain_one(self):
        future, sink = self.pending.popleft()
        metadata = future.result()
        if sink is not None:
            sink(metadata)

    def write(self, *args, metadata_sink=None, **kwargs):
        if self.closed:
            raise RuntimeError("Episode writer is closed")
        if self.pool is None:
            return write_episode(*args, metadata_sink=metadata_sink, **kwargs)
        if len(self.pending) >= self.limit:
            self._drain_one()
        future = self.pool.submit(_persist_episode, *args, **kwargs)
        self.pending.append((future, metadata_sink))
        self.max_pending = max(self.max_pending, len(self.pending))
        # Surface already-completed failures without waiting for a full queue.
        while self.pending and self.pending[0][0].done():
            self._drain_one()
        return None

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            while self.pending:
                self._drain_one()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)


def resolve_collector_device(local_rank, world_size, local_world_size, visible_gpus, processes_per_gpu=1, approved_physical_gpus=None):
    """Separate physical CUDA devices from disjoint logical data-collector ranks."""
    values=(local_rank,world_size,local_world_size,visible_gpus,processes_per_gpu)
    if any(type(x) is not int for x in values) or visible_gpus<1 or processes_per_gpu not in (1,2):
        raise ValueError("Invalid collector physical/logical topology")
    if world_size!=local_world_size or world_size!=visible_gpus*processes_per_gpu or not 0<=local_rank<world_size:
        raise ValueError("Collector ranks do not match physical GPUs and processes per GPU")
    if approved_physical_gpus is not None and visible_gpus not in approved_physical_gpus:
        raise ValueError("Collector physical GPU count is not recipe-approved")
    return local_rank % visible_gpus
