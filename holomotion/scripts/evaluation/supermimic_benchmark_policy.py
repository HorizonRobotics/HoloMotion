"""Compact SuperMimic policy for the MotionChallenge tensor interface."""

from functools import lru_cache

import torch

from holomotion.scripts.evaluation.benchmark_checkpoint import (
    build_compact_actor,
    load_policy,
)
from holomotion.src.env.reference_tracking.robot import (
    G1_JOINT_NAMES,
    _kd,
    _kp,
    action_scale,
    default_joint_pos_list,
    motor_of,
)
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_6d,
    quat_to_mat,
)

REFERENCE_OFFSETS = (0.0, 0.02, 0.12, 0.22, 0.32)


@lru_cache(None)
def _wxyz_indices(device):
    return torch.tensor([3, 0, 1, 2], device=device)


class TensorSuperMimic:
    def __init__(
        self,
        root,
        runtime,
        joint_names,
        slots,
        device,
        converted_weights,
        *,
        checkpoint=None,
    ):
        from pathlib import Path

        if list(joint_names) != G1_JOINT_NAMES:
            raise ValueError("G1 joint order differs from training")
        if tuple(runtime["reference_offsets_s"]) != REFERENCE_OFFSETS:
            raise ValueError(
                "Policy requires current and +1, +6, +11, +16 references"
            )
        path = checkpoint or Path(converted_weights) / "policy.pt"
        weights, config = load_policy(path, runtime["weights_sha256"])
        if runtime.get("history", config["history"]) != config["history"]:
            raise ValueError("Runtime history differs from checkpoint")
        self.policy = build_compact_actor(weights, config, device)
        self.policy.begin_rollout()
        self.default = torch.tensor(default_joint_pos_list(), device=device)
        self.scale = torch.tensor(
            [action_scale(n) for n in joint_names], device=device
        )
        self.kp = torch.tensor(
            [_kp(motor_of(n)[2]) for n in joint_names], device=device
        )
        self.kd = torch.tensor(
            [_kd(motor_of(n)[2]) for n in joint_names], device=device
        )
        self.last = torch.zeros((slots, 29), device=device)
        self.fresh = torch.ones(slots, device=device, dtype=torch.bool)

    def reset(self, slots):
        self.last[slots] = 0
        self.fresh[slots] = True

    def observation(self, state, ref):
        q = state.joint_position_rad.float()
        rotation = quat_to_mat(
            state.root_orientation_xyzw[:, _wxyz_indices(q.device)].float()
        )
        inv = rotation.transpose(-1, -2)
        omega = (
            inv @ state.root_angular_velocity_world_rad_s.float().unsqueeze(-1)
        ).squeeze(-1)
        ref_rot = quat_to_mat(
            ref.root_orientation_xyzw[..., _wxyz_indices(q.device)].float()
        )
        pos = ref.root_position_world_m.float()
        joint = ref.joint_position_rad[:, 1:].float()
        delta = (
            ref_rot[:, :1].transpose(-1, -2)
            @ (pos[:, 1:] - pos[:, :1]).unsqueeze(-1)
        ).squeeze(-1)
        relative = inv[:, None] @ ref_rot[:, 1:]
        target = torch.cat(
            (
                delta,
                relative[..., :, :2].transpose(-1, -2).flatten(-2),
                joint,
                joint - q[:, None],
                pos[:, 1:, 2:3],
                -ref_rot[:, 1:, 2, :],
            ),
            -1,
        )
        return torch.cat(
            (
                q - self.default,
                state.joint_velocity_rad_s.float(),
                omega,
                -rotation[:, 2, :],
                self.last,
                mat_to_6d(inv @ ref_rot[:, 0]),
                target.flatten(1),
            ),
            -1,
        )

    @torch.inference_mode()
    def act(self, state, reference):
        obs = self.observation(state, reference)
        self.last.copy_(self.policy.rollout_action(obs, None, self.fresh))
        self.fresh.zero_()
        target = self.default + self.scale * self.last
        zero = torch.zeros_like(target)
        return torch.stack(
            (
                target,
                zero,
                self.kp.expand_as(target),
                self.kd.expand_as(target),
                zero,
            ),
            dim=1,
        )
