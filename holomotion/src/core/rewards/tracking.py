"""Pure tensor height and orientation tracking objectives."""
from __future__ import annotations
import math
import torch


def _check_std(std: float) -> float:
    value = float(std)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("std must be finite and positive")
    return value


def height_tracking_exp_from_positions(
    reference_pos_w: torch.Tensor,
    robot_pos_w: torch.Tensor,
    std: float,
) -> torch.Tensor:
    """Return exp(-squared Z error / std squared) for matching [B, 3]."""
    std = _check_std(std)
    if (
        reference_pos_w.shape != robot_pos_w.shape
        or reference_pos_w.ndim != 2
        or reference_pos_w.shape[-1] != 3
    ):
        raise ValueError(
            "Reference and robot positions must have matching [B,3] shapes"
        )
    error_squared = (reference_pos_w[:, 2] - robot_pos_w[:, 2]).square()
    return torch.exp(-error_squared / std**2)


def quaternion_angle_error_wxyz(
    reference_quat_wxyz: torch.Tensor,
    robot_quat_wxyz: torch.Tensor,
) -> torch.Tensor:
    """Return the shortest full SO(3) angle, invariant to quaternion sign.

    Both inputs must have matching [..., 4] shapes. Invalid zero or nonfinite
    quaternions yield nonfinite angles instead of an undeserved high reward.
    """
    if (
        reference_quat_wxyz.shape != robot_quat_wxyz.shape
        or reference_quat_wxyz.shape[-1] != 4
    ):
        raise ValueError(
            "Reference and robot quaternions must have matching [...,4] shapes"
        )
    reference = reference_quat_wxyz / torch.linalg.vector_norm(
        reference_quat_wxyz, dim=-1, keepdim=True
    )
    robot = robot_quat_wxyz / torch.linalg.vector_norm(
        robot_quat_wxyz, dim=-1, keepdim=True
    )
    # Relative quaternion is reference * conjugate(robot), in WXYZ order.
    scalar = (reference * robot).sum(dim=-1)
    vector = (
        robot[..., :1] * reference[..., 1:]
        - reference[..., :1] * robot[..., 1:]
    )
    vector = vector - torch.linalg.cross(
        reference[..., 1:], robot[..., 1:], dim=-1
    )
    return 2.0 * torch.atan2(
        torch.linalg.vector_norm(vector, dim=-1), scalar.abs()
    )


def body_rotation_tracking_exp_from_quaternions(
    reference_quat_wxyz: torch.Tensor,
    robot_quat_wxyz: torch.Tensor,
    std: float,
) -> torch.Tensor:
    """Exponentiate mean squared full-body angular error, yielding [B]."""
    std = _check_std(std)
    if reference_quat_wxyz.ndim != 3 or reference_quat_wxyz.shape[1] == 0:
        raise ValueError("Body quaternions must have nonempty [B,L,4] shape")
    angles = quaternion_angle_error_wxyz(reference_quat_wxyz, robot_quat_wxyz)
    return torch.exp(-angles.square().mean(dim=-1) / std**2)
