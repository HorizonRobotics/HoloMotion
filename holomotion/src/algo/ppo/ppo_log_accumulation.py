"""Task-private detached PPO log batching; not a training-control accumulator.

Analytic KL, LR, early-stop, gradients, and safety are deliberately not here.
The PPOTF integration patch opts in with ``batch_pure_logging: true``.
"""

import math

import torch


PUBLISHED_CORE_LOSSES = frozenset({
    "value_function", "critic_explained_variance", "surrogate", "entropy", "kl_analytic",
})


class DeviceLogAccumulator:
    """One vector accumulation per minibatch instead of per-field kernels."""

    def __init__(self, count, device):
        self.sums = torch.zeros(count, dtype=torch.float64, device=device)
        self.zero = torch.zeros((), dtype=torch.float32, device=device)

    @torch.no_grad()
    def add(self, values):
        if len(values) != self.sums.numel():
            raise ValueError("Fixed log vector schema changed within an update")
        # Preserve source scalar dtype until the fp64 sum. Mixed scalar dtypes
        # promote in stack; never turn a tensor into a Python numeric value.
        packed = torch.stack([
            self.zero if value is None else value.detach().reshape(())
            for value in values
        ])
        self.sums.add_(packed)


def minimal_loss_publication(loss_out):
    """Retain old all-loss finite gate BEFORE making diagnostics unpublished.

    Optional losses still train and get detached/packed numeric verification.
    None means deliberately unpublished, never a measured zero. Keep this a
    fixed per-job mode; changing masks mid-run needs report schema migration.
    """
    if any(value is not None and not math.isfinite(float(value)) for value in loss_out.values()):
        raise FloatingPointError("Non-finite PPOTF loss in native tracking update")
    return {key: value if key in PUBLISHED_CORE_LOSSES else None for key, value in loss_out.items()}


class DeferredClipFraction:
    """Store per-minibatch numerators; reduce all ranks once at update end.

    Averaging ratios only after their own cross-rank denominator reduction is
    essential: total_clipped / total_tokens across the update is NOT equivalent.
    No host reads, collectives, RNG, or retained autograd graphs during add().
    """

    def __init__(self, capacity, device):
        if capacity < 1:
            raise ValueError("Positive explicit minibatch capacity required")
        self.values = torch.zeros((capacity, 2), dtype=torch.float32, device=device)
        self.count = 0

    @torch.no_grad()
    def add(self, ratio, weight, clip_param):
        if self.count == self.values.shape[0]:
            raise RuntimeError("Logging capacity exceeded; never silently drop minibatches")
        clipped = ((ratio.detach() < 1.0 - clip_param) | (ratio.detach() > 1.0 + clip_param)).float()
        if weight is None:
            self.values[self.count, 0] = clipped.sum()
            self.values[self.count, 1] = clipped.numel()
        else:
            detached_weight = weight.detach().float()
            self.values[self.count, 0] = (clipped * detached_weight).sum()
            self.values[self.count, 1] = detached_weight.sum()
        self.count += 1

    @torch.no_grad()
    def finalize(self, accelerator, distributed, num_updates):
        # Actual executed updates are globally aligned by the unchanged KL gate.
        if self.count != num_updates:
            raise ValueError("Clip log count differs from successful optimizer updates")
        if self.count == 0:
            return torch.zeros(2, device=self.values.device, dtype=torch.float64)
        packed = self.values[:self.count]
        if distributed:
            packed = accelerator.reduce(packed, reduction="sum")
        ratios = packed[:, 0] / packed[:, 1].clamp_min(1.0)
        # Convert each fp32 global mean to fp64 before averaging, like Python.
        return torch.stack((ratios.double().sum() / max(1, num_updates), ratios[-1].double()))


@torch.no_grad()
def finalize_loss_logs(loss_out, accelerator, distributed, device, clip_summary):
    """Same fp32 per-rank loss conversion as legacy; one packed reduction/D2H.

    Optional None keys must have the same mask/order on all ranks, the same
    requirement as the original per-key collective loop. Do not use this helper
    to suppress nonfinite values: the original post-update gate still sees them.
    """
    keys = [key for key, value in loss_out.items() if value is not None]
    dtype = torch.float32 if distributed else torch.float64
    # Python zeros/analytic-KL/explained-variance used to create one tiny H2D
    # tensor per key. Transfer their vector once, then fill existing device
    # scalars without asking Python to read a Tensor's numeric value.
    packed = torch.tensor([
        0.0 if isinstance(loss_out[key], torch.Tensor) else float(loss_out[key])
        for key in keys
    ], device=device, dtype=dtype)
    for index, key in enumerate(keys):
        value = loss_out[key]
        if isinstance(value, torch.Tensor):
            packed[index].copy_(value.detach().reshape(()))
    if distributed and keys:
        packed = accelerator.reduce(packed, reduction="mean")
    # Single concentrated device-to-host transfer for all final loss and clip logs.
    host = torch.cat((packed.double(), clip_summary.double())).cpu().tolist()
    result = dict(loss_out)
    for key, value in zip(keys, host[:len(keys)]):
        result[key] = float(value)
    return result, float(host[-2]), float(host[-1])
