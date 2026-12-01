"""Bound training reset velocity without modifying stored reference motions."""

from __future__ import annotations
import math

import torch

from holomotion.src.env.reference_tracking.unitree import joint_parameters


class ResetVelocityGuard:
    def __init__(
        self, device, *, root_linear_limit=10.0, root_angular_limit=20.0
    ):
        if not all(
            math.isfinite(v) and v > 0
            for v in (root_linear_limit, root_angular_limit)
        ):
            raise ValueError(
                "Reset root velocity limits must be finite and positive"
            )
        self.linear_limit, self.angular_limit = (
            root_linear_limit,
            root_angular_limit,
        )
        self.joint_limits = torch.tensor(
            joint_parameters()["X2"], device=device, dtype=torch.float32
        )
        if not bool((self.joint_limits > 0).all()):
            raise ValueError("Actuator speed limits must be positive")
        self.counts = torch.zeros(4, dtype=torch.int64, device=device)

    def apply(self, state):
        v, w, qd = state[2], state[3], state[5]
        finite = (
            torch.isfinite(v).all(-1)
            & torch.isfinite(w).all(-1)
            & torch.isfinite(qd).all(-1)
        )
        linear_norm, angular_norm = (
            v.double().norm(dim=-1),
            w.double().norm(dim=-1),
        )
        linear = finite & (linear_norm > self.linear_limit)
        angular = finite & (angular_norm > self.angular_limit)
        joint = finite & (qd.abs() > self.joint_limits).any(-1)
        self.counts.add_(
            torch.stack(
                (
                    torch.ones_like(finite).sum(),
                    linear.sum(),
                    angular.sum(),
                    joint.sum(),
                )
            )
        )
        # Preserve invalid input for the ground/finite-state rejection path.
        v.copy_(
            torch.where(
                finite[:, None],
                v
                * (
                    self.linear_limit
                    / linear_norm.clamp_min(self.linear_limit)
                )[:, None],
                v,
            )
        )
        w.copy_(
            torch.where(
                finite[:, None],
                w
                * (
                    self.angular_limit
                    / angular_norm.clamp_min(self.angular_limit)
                )[:, None],
                w,
            )
        )
        qd.copy_(
            torch.where(
                finite[:, None],
                qd.clamp(-self.joint_limits, self.joint_limits),
                qd,
            )
        )

    def summary(self):
        attempts, linear, angular, joints = self.counts.cpu().tolist()
        return dict(
            mode="reset_velocity_limits_v1",
            candidate_resets=attempts,
            root_linear_clipped_candidates=linear,
            root_angular_clipped_candidates=angular,
            joint_velocity_clipped_candidates=joints,
            root_linear_norm_limit_m_s=self.linear_limit,
            root_angular_norm_limit_rad_s=self.angular_limit,
            joint_limits_rad_s=self.joint_limits.cpu().tolist(),
            joint_limit_source=(
                "Existing G1 Unitree motor X2 torque-speed envelope"
            ),
            scope=(
                "Training reset candidates only, before ground rejection; "
                "stored references and final evaluation unchanged"
            ),
        )
