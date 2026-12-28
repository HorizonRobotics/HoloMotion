# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Clean tensor-math and scalar-first (WXYZ) quaternion helpers.

Provides the shared quaternion, rotation-matrix, frame-transform, and finite-
difference operations consumed by kinematics, reference datasets, and MuJoCo
evaluation. Scalar-last (XYZW) legacy helpers are re-exported from
``quaternion_xyzw``.
"""

from __future__ import annotations

import torch

from holomotion.src.core.math.quaternion_wxyz import (
    quat_conjugate as _quat_conjugate_wxyz,
    quat_multiply as _quat_multiply_wxyz,
)
from holomotion.src.core.math.quaternion_xyzw import (
    angle_axis_to_exp_map,
    calc_heading,
    my_quat_rotate,
    normalize_angle,
    quat_from_euler_xyz,
    quat_to_angle_axis,
    quat_to_exp_map,
)
from holomotion.src.core.math.rotations import (
    matrix_to_quaternion as _matrix_to_quaternion,
    quaternion_to_matrix as _quaternion_to_matrix,
    standardize_quaternion,
)

quat_rotate = my_quat_rotate
matrix_from_quat = torch.jit.script(_quaternion_to_matrix)


def xyzw_to_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Convert XYZW quaternions to WXYZ layout."""
    return torch.cat((q[..., 3:4], q[..., :3]), dim=-1)


def wxyz_to_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Convert WXYZ quaternions to XYZW layout."""
    return torch.cat((q[..., 1:4], q[..., :1]), dim=-1)


@torch.jit.script
def quat_conjugate(a: torch.Tensor) -> torch.Tensor:
    """Compute conjugate of scalar-first (w, x, y, z) quaternions."""
    return _quat_conjugate_wxyz(a)


def quat_normalize_wxyz(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Normalize WXYZ quaternions with the established near-zero floor."""
    norm = torch.linalg.vector_norm(q_wxyz, dim=-1, keepdim=True)
    return q_wxyz / norm.clamp_min(1.0e-9)


@torch.jit.script
def quat_inv(q: torch.Tensor, eps: float = 1.0e-9) -> torch.Tensor:
    """Invert WXYZ quaternions; retain the historical squared-norm floor."""
    magnitude_squared = torch.sum(q.square(), dim=-1, keepdim=True)
    return _quat_conjugate_wxyz(q) / magnitude_squared.clamp_min(eps)


@torch.jit.script
def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply matching WXYZ quaternions without normalization."""
    if q1.shape != q2.shape:
        raise ValueError("Quaternion inputs must have matching shapes.")
    return _quat_multiply_wxyz(q1, q2)


@torch.jit.script
def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply the unit-assuming WXYZ rotation polynomial without normalizing.

    Flattened quaternion/vector rows follow the established broadcasting
    contract; the returned shape is always the input vector's shape.
    """
    flat_quat = quat.reshape(-1, 4)
    flat_vec = vec.reshape(-1, 3)
    imaginary = flat_quat[:, 1:]
    perpendicular = torch.cross(imaginary, flat_vec, dim=-1)
    correction = flat_quat[:, :1] * perpendicular
    correction = correction + torch.cross(imaginary, perpendicular, dim=-1)
    return (flat_vec + 2.0 * correction).reshape_as(vec)


@torch.jit.script
def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply the conjugate rotation with identical non-unit/batch semantics."""
    return quat_apply(_quat_conjugate_wxyz(quat), vec)


@torch.jit.script
def quat_from_matrix(mat: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3, 3) rotation matrices to WXYZ quaternions."""
    return _matrix_to_quaternion(mat)


def axis_angle_from_quat(
    quat: torch.Tensor, w_last: bool = True
) -> torch.Tensor:
    """Convert quaternions to axis-angle vectors (radians in [0, pi])."""
    quat_wxyz = xyzw_to_wxyz(quat) if w_last else quat
    quat_wxyz = standardize_quaternion(quat_wxyz)
    quat_wxyz = quat_normalize_wxyz(quat_wxyz)
    scalar = quat_wxyz[..., 0]
    vector = quat_wxyz[..., 1:4]
    vec_norm = torch.linalg.norm(vector, dim=-1)
    half_angle = torch.atan2(vec_norm, scalar)
    angle = 2.0 * half_angle
    small = angle.abs() <= 1.0e-6
    safe_angle = torch.where(small, torch.ones_like(angle), angle)
    ratio = torch.where(
        small,
        0.5 - (angle * angle) / 48.0,
        torch.sin(half_angle) / safe_angle,
    )
    return vector / ratio.unsqueeze(-1)


def axis_angle_to_matrix(
    angles: torch.Tensor, axes: torch.Tensor
) -> torch.Tensor:
    """Compute Rodrigues rotation matrices for per-joint angles and axes."""
    if axes.shape[-1] != 3:
        raise ValueError("Axes must have shape (N, 3).")
    axis_norm = torch.linalg.norm(axes, dim=-1)
    if torch.any(axis_norm <= 0):
        raise ValueError("Axis vector has zero norm.")
    unit_axes = axes / axis_norm.unsqueeze(-1)
    outer = torch.einsum("ni,nj->nij", unit_axes, unit_axes)
    skew = torch.zeros(
        (unit_axes.shape[0], 3, 3),
        device=unit_axes.device,
        dtype=unit_axes.dtype,
    )
    ax, ay, az = unit_axes[:, 0], unit_axes[:, 1], unit_axes[:, 2]
    skew[:, 0, 1] = -az
    skew[:, 0, 2] = ay
    skew[:, 1, 0] = az
    skew[:, 1, 2] = -ax
    skew[:, 2, 0] = -ay
    skew[:, 2, 1] = ax
    cos_a = torch.cos(angles).unsqueeze(-1).unsqueeze(-1)
    sin_a = torch.sin(angles).unsqueeze(-1).unsqueeze(-1)
    eye = torch.eye(3, device=axes.device, dtype=axes.dtype)
    view_shape = (1,) * (angles.ndim - 1) + (unit_axes.shape[0], 3, 3)
    result = (
        cos_a * eye
        + (1.0 - cos_a) * outer.reshape(view_shape)
        + sin_a * skew.reshape(view_shape)
    )
    # Existing reference-FK callers use batch, time and joint axes. Preserve
    # those leading singleton axes for lower-rank legacy inputs as well.
    while result.ndim < 5:
        result = result.unsqueeze(0)
    return result


def subtract_frame_transforms(
    t01: torch.Tensor,
    q01: torch.Tensor,
    t02: torch.Tensor | None = None,
    q02: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute T_12 = inverse(T_01) * T_02, retaining public keyword names."""
    inverse_rotation = quat_inv(q01)
    rotation = (
        inverse_rotation if q02 is None else quat_mul(inverse_rotation, q02)
    )
    translation = -t01 if t02 is None else t02 - t01
    return quat_apply(inverse_rotation, translation), rotation


def grad_t(x: torch.Tensor, dt: float) -> torch.Tensor:
    """Compute temporal finite differences along axis 1."""
    if dt <= 0.0:
        raise ValueError(f"Invalid dt: {dt}")
    if x.shape[1] < 2:
        return torch.zeros_like(x)
    result = torch.empty_like(x)
    inv_dt = 1.0 / dt
    result[:, 0] = (x[:, 1] - x[:, 0]) * inv_dt
    result[:, -1] = (x[:, -1] - x[:, -2]) * inv_dt
    if x.shape[1] > 2:
        result[:, 1:-1] = (x[:, 2:] - x[:, :-2]) * (0.5 * inv_dt)
    return result


__all__ = [
    "angle_axis_to_exp_map",
    "axis_angle_from_quat",
    "axis_angle_to_matrix",
    "calc_heading",
    "grad_t",
    "matrix_from_quat",
    "my_quat_rotate",
    "normalize_angle",
    "quat_apply",
    "quat_apply_inverse",
    "quat_conjugate",
    "quat_from_euler_xyz",
    "quat_from_matrix",
    "quat_to_angle_axis",
    "quat_to_exp_map",
    "quat_inv",
    "quat_mul",
    "quat_normalize_wxyz",
    "quat_rotate",
    "standardize_quaternion",
    "subtract_frame_transforms",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
]
