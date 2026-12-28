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


"""Tracking evaluation metrics."""

import numpy as np
from .constants import DEFAULT_ROOT_HEIGHT_THRESHOLD_M


def compute_position_error(
    robot_positions, reference_positions, *, root_index=None
):
    """Per-point Euclidean error in meters for matching [..., links, 3] arrays.

    With root_index, remove each pose's root translation but retain orientation
    error. Legacy root-rotation alignment remains the caller's responsibility.
    """
    delta = np.asarray(robot_positions) - np.asarray(reference_positions)
    if root_index is not None:
        delta = delta - delta[..., [root_index], :]
    return np.linalg.norm(delta, axis=-1)


def compute_root_height_error(robot_height, reference_height):
    """Return same-frame absolute root-height error in meters."""
    return np.abs(np.asarray(robot_height) - np.asarray(reference_height))


def root_height_success(
    max_height_error_m: float,
    failure_pos_err_thresh_m: float = DEFAULT_ROOT_HEIGHT_THRESHOLD_M,
) -> bool:
    """Use the v1.4.1 clip-success criterion with a configurable threshold."""
    threshold = float(failure_pos_err_thresh_m)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(
            "Root-height threshold must be finite and nonnegative"
        )
    return bool(max_height_error_m <= threshold)


def quat_inv(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1)


def quat_apply(q, v):
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    xyz = q[:, None, :3]
    w = q[:, None, 3:4]

    t = 2.0 * np.cross(xyz, v, axis=-1)
    return v + w * t + np.cross(xyz, t, axis=-1)


def p_mpjpe(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Compute Procrustes-aligned MPJPE between predicted and ground truth.

    Reference:
        This function is inspired by and partially adapted from the SMPLSim:
        https://github.com/ZhengyiLuo/SMPLSim/blob/0d672790a7672f28361d59dadd98ae2fc1b9685e/smpl_sim/smpllib/smpl_eval.py.

    """
    assert predicted.shape == target.shape

    mu_x = np.mean(target, axis=1, keepdims=True)
    mu_y = np.mean(predicted, axis=1, keepdims=True)

    x0 = target - mu_x
    y0 = predicted - mu_y

    norm_x = np.sqrt(np.sum(x0**2, axis=(1, 2), keepdims=True))
    norm_y = np.sqrt(np.sum(y0**2, axis=(1, 2), keepdims=True))

    x0 /= norm_x
    y0 /= norm_y

    h = np.matmul(x0.transpose(0, 2, 1), y0)
    # Per-frame SVD with graceful handling for non-convergence: mark those frames as NaN
    batch_size = int(h.shape[0])
    jdim = int(h.shape[1])
    u = np.empty((batch_size, jdim, jdim), dtype=h.dtype)
    s = np.empty((batch_size, jdim), dtype=h.dtype)
    vt = np.empty((batch_size, jdim, jdim), dtype=h.dtype)
    for i in range(batch_size):
        try:
            ui, si, vti = np.linalg.svd(h[i])
            u[i] = ui
            s[i] = si
            vt[i] = vti
        except np.linalg.LinAlgError:
            u[i].fill(np.nan)
            s[i].fill(np.nan)
            vt[i].fill(np.nan)
    v = vt.transpose(0, 2, 1)
    r = np.matmul(v, u.transpose(0, 2, 1))

    # Avoid improper rotations (reflections), i.e. rotations with det(R) = -1
    sign_det_r = np.sign(np.expand_dims(np.linalg.det(r), axis=1))
    v[:, :, -1] *= sign_det_r
    s[:, -1] *= sign_det_r.flatten()
    r = np.matmul(v, u.transpose(0, 2, 1))  # Corrected rotation

    tr = np.expand_dims(np.sum(s, axis=1, keepdims=True), axis=2)

    a = tr * norm_x / norm_y  # Scale
    t = mu_x - a * np.matmul(mu_y, r)  # Translation

    predicted_aligned = a * np.matmul(predicted, r) + t

    return np.linalg.norm(
        predicted_aligned - target, axis=len(target.shape) - 1
    )
