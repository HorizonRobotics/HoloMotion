"""Optional World-only statistics and physical-context representations."""

import torch
from torch import nn

from holomotion.src.algo.supermimic.models.networks import RunningNorm


class ClampedWorldNorm(RunningNorm):
    """Fit population moments during physical warmup, then freeze them.

    Uses max(std, floor), including the output denormalization. The floor is
    0.01 for inputs and the existing physical error floor for output deltas.
    Actor and critic normalizers retain their original online behavior.
    """

    def __init__(self, dim, floor):
        super().__init__(dim)
        self.register_buffer("floor", floor.clone())
        self.register_buffer("frozen", torch.tensor(False))

    @torch.no_grad()
    def update(self, x):
        if not bool(self.frozen):
            super().update(x)

    @torch.no_grad()
    def freeze(self):
        if self.count <= 0:
            raise ValueError("Cannot freeze unfitted World statistics")
        self.frozen.fill_(True)

    def std(self):
        return torch.maximum(self.var.clamp_min(0).sqrt(), self.floor)

    def forward(self, x):
        return (x - self.mean) / self.std()


class ExpandedPhysicsContext(nn.Module):
    """Expand compact training random variables to actual simulator parameters.

    Input uses the existing normalized 33-variable contract. Output is all
    geometry friction triples, absolute local torso COM, then encoder offsets.
    The unchanged training task uses shared sliding friction, fixed torsional
    and rolling friction, and fixed floor sliding friction. Reconstructing this
    array avoids storing redundant constants for every replay transition.
    This serves training/imagination context. Physical policy evaluation
    retains independent friction and does not use the World.
    """

    def __init__(self, schema):
        super().__init__()
        friction = torch.as_tensor(
            schema["geom_friction"], dtype=torch.float32
        )
        self.register_buffer("friction", friction.clone())
        self.register_buffer(
            "torso_com",
            torch.as_tensor(schema["torso_com"], dtype=torch.float32).clone(),
        )
        mask = torch.ones(friction.shape[0], dtype=torch.bool)
        mask[schema["floor_id"]] = False
        self.register_buffer("moving_friction", mask)
        self.floor_sliding = float(schema["training_floor_friction"])
        self.output_dim = friction.numel() + 3 + 29

    def forward(self, normalized):
        mu = normalized[..., :1] * 0.45 + 0.75
        sliding = torch.where(self.moving_friction, mu, self.floor_sliding)
        other = self.friction[:, 1:].expand(*normalized.shape[:-1], -1, -1)
        friction = torch.cat((sliding.unsqueeze(-1), other), -1).flatten(-2)
        com = self.torso_com + normalized[..., 30:33] * 0.05
        offsets = normalized[..., 1:30] * 0.01
        return torch.cat((friction, com, offsets), -1)
