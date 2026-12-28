"""Opt-in time batching of pure tracking computations after sequential imagination."""
from dataclasses import fields
import torch
from holomotion.src.algo.mbrl.motion_tracking.tracking_task import TrackingReference


def flatten_reference_windows(reference, starts, frames=6):
    """Flatten [batch,time] in batch-major order; frame zero stays current.

    Static masks are repeated without changing sparse-point ownership. Every
    temporal tensor keeps its original source frame, including named reward
    bodies, velocities and validity; this function makes no random draws.
    """
    if not starts or frames < 1:
        raise ValueError('Nonempty starts and positive window length are required')
    batch, available = reference.root_pos.shape[:2]
    if min(starts) < 0 or max(starts) + frames > available:
        raise ValueError('Reference window exceeds the original sequence')
    indices = torch.tensor(starts, device=reference.root_pos.device)[:, None]
    indices = indices + torch.arange(frames, device=indices.device)[None]
    values = {}
    for f in fields(reference):
        value = getattr(reference, f.name)
        if isinstance(value, torch.Tensor):
            if f.name == 'mask':
                value = value[:, None].expand(-1, len(starts), -1).reshape(batch * len(starts), -1)
            else:
                value = value[:, indices].flatten(0, 1)
        values[f.name] = value
    return TrackingReference(**values)


def flatten_time(values):
    return torch.stack(values, 1).flatten(0, 1)


def verify_tracking_batching(trainer, batch):
    from dataclasses import replace
    from holomotion.src.algo.mbrl.runtime.rollout_execution_parity import verify_rollout_execution
    original = trainer.config
    if not original.batched_rollout_values:
        raise ValueError('Tracking batching verification requires batched values')
    def select(enabled):
        trainer.config = original if enabled is None else replace(original, batch_tracking_computations=enabled)
    return verify_rollout_execution(trainer, batch, select)
