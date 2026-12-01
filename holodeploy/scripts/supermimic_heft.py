"""Reference packing and observation assembly for the HEFT-style actor.

Reference v1 is intentionally separate from the older 1334-dimensional
SuperMimic contract: current root matrix followed by four target records
(delta position in current reference coordinates, root matrix, joint angles,
root height). The reference key identifies the frame offsets at 50 Hz.
"""

from __future__ import annotations

import torch

REFERENCE_KEY = "supermimic_heft_reference_v1"
RELEASE_REFERENCE_KEY = "holomotion_1_5_reference_v1"
REFERENCE_KEYS = {1: REFERENCE_KEY, 5: RELEASE_REFERENCE_KEY}
REFERENCE_DIM = 177
OBSERVATION_DIM = 383


def pack_reference(
    root_p: torch.Tensor,
    root_r: torch.Tensor,
    joints: torch.Tensor,
    frames: torch.Tensor,
    *,
    goal_stride: int = 1,
) -> torch.Tensor:
    if (
        root_p.ndim != 2
        or root_p.shape[-1] != 3
        or root_r.shape != (len(root_p), 3, 3)
        or joints.shape != (len(root_p), 29)
    ):
        raise ValueError(
            "expected root positions, root rotations and 29 joints per frame"
        )
    if len(root_p) < 2:
        raise ValueError("at least two reference frames are required")
    if goal_stride not in REFERENCE_KEYS:
        raise ValueError(f"Unsupported goal stride: {goal_stride}")
    offsets = 1 + goal_stride * torch.arange(4, device=frames.device)
    future = (frames[:, None] + offsets).clamp(max=len(root_p) - 1)
    current_r = root_r[frames]
    position = root_p[future]
    delta = (
        current_r.transpose(-1, -2)[:, None]
        @ (position - root_p[frames, None]).unsqueeze(-1)
    ).squeeze(-1)
    record = torch.cat(
        (
            delta,
            root_r[future].flatten(-2),
            joints[future],
            position[..., 2:3],
        ),
        -1,
    )
    return torch.cat((current_r.flatten(-2), record.flatten(-2)), -1)


class HeftDeploymentPolicy(torch.nn.Module):
    def __init__(self, actor, default_q, quat_to_mat):
        super().__init__()
        self.actor = actor
        self.quat_to_mat = quat_to_mat
        self.register_buffer(
            "default_q", torch.as_tensor(default_q, dtype=torch.float32)
        )

    def observation(self, proprio, reference, previous):
        rotation = self.quat_to_mat(proprio[:, 61:65])
        q = proprio[:, :29]
        current_r = reference[:, :9].reshape(-1, 3, 3)
        record = reference[:, 9:].reshape(-1, 4, 42)
        target_r = record[..., 3:12].reshape(-1, 4, 3, 3)
        target_q = record[..., 12:41]
        relative = rotation.transpose(-1, -2)[:, None] @ target_r
        # HEFT target uses column-major 6D; bridge uses row-major 6D.
        target6 = relative[..., :, :2].transpose(-1, -2).reshape(-1, 4, 6)
        alignment = (rotation.transpose(-1, -2) @ current_r)[
            ..., :, :2
        ].reshape(-1, 6)
        target = torch.cat(
            (
                record[..., :3],
                target6,
                target_q,
                target_q - q[:, None],
                record[..., 41:42],
                -target_r[..., 2, :],
            ),
            -1,
        )
        sensor = torch.cat(
            (
                q - self.default_q,
                proprio[:, 29:58],
                proprio[:, 58:61],
                -rotation[:, 2, :],
                previous,
            ),
            -1,
        )
        return torch.cat((sensor, alignment, target.flatten(1)), -1)

    def forward(self, proprio, reference, previous_action, memory, step):
        obs = self.observation(proprio, reference, previous_action)
        token = self.actor.obs_norm(obs)
        # Routed ONNX export additionally exposes routing diagnostics.
        # They are not part of the controller's inference contract.
        action, present = self.actor.net._forward_inference_onnx(
            token, memory, step, functional_cache=True
        )[:2]
        return action.float(), present.float(), obs
