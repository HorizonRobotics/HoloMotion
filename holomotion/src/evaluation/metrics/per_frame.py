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


"""Per frame evaluation metrics."""

from typing import Dict
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as sRot
from .constants import DEFAULT_ROBOT_CONTROL_DT
from .tracking import (
    compute_position_error,
    compute_root_height_error,
    p_mpjpe,
    quat_apply,
    quat_inv,
)
from .metadata import _aggregate_sample_metric_to_frames
from .smoothness import _compute_torque_jump_series


def _per_frame_metrics_from_npz(
    motion_key: str,
    data: Dict[str, np.ndarray],
    dof_mode: str = "29",
    robot_control_dt: float = DEFAULT_ROBOT_CONTROL_DT,
) -> pd.DataFrame:
    """Compute per-frame metrics for a single motion clip from loaded npz arrays.

    Expects the following keys in `data` (URDF order):
    - dof_pos, robot_dof_pos
    - global_translation, robot_global_translation
    - global_rotation_quat, robot_global_rotation_quat (xyzw)
    """
    # Required arrays
    jpos_gt = np.asarray(data["ref_global_translation"])  # (T, J, 3)
    jpos_pred = np.asarray(data["robot_global_translation"])  # (T, J, 3)
    rot_gt = np.asarray(data["ref_global_rotation_quat"])  # (T, J, 4) xyzw
    rot_pred = np.asarray(data["robot_global_rotation_quat"])  # (T, J, 4)
    ang_vel_gt = np.asarray(data["ref_global_angular_velocity"])
    ang_vel_pred = np.asarray(data["robot_global_angular_velocity"])
    dof_gt = np.asarray(data["ref_dof_pos"])  # (T, D)
    dof_pred = np.asarray(data["robot_dof_pos"])  # (T, D)
    robot_dof_vel = (
        np.asarray(data["robot_dof_vel"]) if "robot_dof_vel" in data else None
    )
    robot_dof_acc = (
        np.asarray(data["robot_dof_acc"]) if "robot_dof_acc" in data else None
    )
    robot_dof_torque = (
        np.asarray(data["robot_dof_torque"])
        if "robot_dof_torque" in data
        else None
    )
    robot_low_level_dof_torque = (
        np.asarray(data["robot_low_level_dof_torque"])
        if "robot_low_level_dof_torque" in data
        else None
    )
    robot_action_rate = (
        np.asarray(data["robot_action_rate"])
        if "robot_action_rate" in data
        else None
    )

    total_dofs_in_file = int(dof_gt.shape[1])
    IDX_23_IN_29_DOF = list(range(19)) + list(range(22, 26))
    IDX_23_IN_29_BODY = [0] + [i + 1 for i in IDX_23_IN_29_DOF]

    if dof_mode == "23":
        if total_dofs_in_file == 29:
            dof_gt = dof_gt[:, IDX_23_IN_29_DOF]
            dof_pred = dof_pred[:, IDX_23_IN_29_DOF]
            if (
                robot_dof_vel is not None
                and int(robot_dof_vel.shape[1]) == total_dofs_in_file
            ):
                robot_dof_vel = robot_dof_vel[:, IDX_23_IN_29_DOF]
            if (
                robot_dof_acc is not None
                and int(robot_dof_acc.shape[1]) == total_dofs_in_file
            ):
                robot_dof_acc = robot_dof_acc[:, IDX_23_IN_29_DOF]
            if (
                robot_dof_torque is not None
                and int(robot_dof_torque.shape[1]) == total_dofs_in_file
            ):
                robot_dof_torque = robot_dof_torque[:, IDX_23_IN_29_DOF]
            if (
                robot_low_level_dof_torque is not None
                and int(robot_low_level_dof_torque.shape[1])
                == total_dofs_in_file
            ):
                robot_low_level_dof_torque = robot_low_level_dof_torque[
                    :, IDX_23_IN_29_DOF
                ]

            jpos_gt = jpos_gt[:, IDX_23_IN_29_BODY, :]
            jpos_pred = jpos_pred[:, IDX_23_IN_29_BODY, :]

            rot_gt = rot_gt[:, IDX_23_IN_29_BODY, :]
            rot_pred = rot_pred[:, IDX_23_IN_29_BODY, :]

    assert jpos_gt.shape == jpos_pred.shape
    assert rot_gt.shape == rot_pred.shape
    assert dof_gt.shape == dof_pred.shape

    num_frames = int(jpos_gt.shape[0])

    # Global MPJPE [mm]
    mpjpe_g = compute_position_error(jpos_pred, jpos_gt).mean(axis=1) * 1000.0

    # Legacy output name; the actual SR criterion is root-height error [m].
    frame_max_body_pos_err = compute_root_height_error(
        jpos_pred[:, 0, 2], jpos_gt[:, 0, 2]
    )

    # Localize by root (index 0)
    jpos_gt_local = jpos_gt - jpos_gt[:, [0]]
    jpos_pred_local = jpos_pred - jpos_pred[:, [0]]
    ref_body_pos_root_rel = quat_apply(
        quat_inv(rot_gt[:, 0, :]),
        jpos_gt - jpos_gt[:, [0]],
    )
    robot_body_pos_root_rel = quat_apply(
        quat_inv(rot_pred[:, 0, :]),
        jpos_pred - jpos_pred[:, [0]],
    )

    mpjpe_l = (
        compute_position_error(
            robot_body_pos_root_rel, ref_body_pos_root_rel
        ).mean(axis=1)
        * 1000.0
    )

    # Procrustes-aligned MPJPE [mm]
    pa_per_joint = p_mpjpe(jpos_pred_local, jpos_gt_local)
    mpjpe_pa = np.mean(pa_per_joint, axis=1) * 1000.0

    # Velocity/acceleration errors from positions (discrete frame diffs) [mm/frame],[mm/frame^2]
    vel_gt = jpos_gt[1:] - jpos_gt[:-1]
    vel_pred = jpos_pred[1:] - jpos_pred[:-1]
    vel_dist = (
        np.mean(np.linalg.norm(vel_pred - vel_gt, axis=2), axis=1) * 1000.0
    )

    acc_gt = jpos_gt[:-2] - 2 * jpos_gt[1:-1] + jpos_gt[2:]
    acc_pred = jpos_pred[:-2] - 2 * jpos_pred[1:-1] + jpos_pred[2:]
    accel_dist = (
        np.mean(np.linalg.norm(acc_pred - acc_gt, axis=2), axis=1) * 1000.0
    )

    # DOF angle errors [radians] — whole body average
    dof_err = np.abs(dof_pred - dof_gt)
    whole_body_joints_dist = np.mean(dof_err, axis=1)

    # Root orientation errors [radians] — handle zero-norm/invalid quaternions by NaN
    q_gt_root = rot_gt[:, 0, :]
    q_pred_root = rot_pred[:, 0, :]
    norms_gt = np.linalg.norm(q_gt_root, axis=1)
    norms_pred = np.linalg.norm(q_pred_root, axis=1)
    valid_mask = (
        (norms_gt > 0.0)
        & (norms_pred > 0.0)
        & np.isfinite(norms_gt)
        & np.isfinite(norms_pred)
    )

    root_r_error = np.full((num_frames,), np.nan, dtype=float)
    root_p_error = np.full((num_frames,), np.nan, dtype=float)
    root_y_error = np.full((num_frames,), np.nan, dtype=float)
    root_quat_error = np.full((num_frames,), np.nan, dtype=float)

    if np.any(valid_mask):
        q_gt_valid = q_gt_root[valid_mask] / norms_gt[valid_mask, None]
        q_pred_valid = q_pred_root[valid_mask] / norms_pred[valid_mask, None]
        rel_valid = sRot.from_quat(q_gt_valid).inv() * sRot.from_quat(
            q_pred_valid
        )
        euler_xyz = rel_valid.as_euler("xyz", degrees=False)
        root_r_error[valid_mask] = np.abs(euler_xyz[:, 0])
        root_p_error[valid_mask] = np.abs(euler_xyz[:, 1])
        root_y_error[valid_mask] = np.abs(euler_xyz[:, 2])
        root_quat_error[valid_mask] = rel_valid.magnitude()

    # Root velocity error [m/frame]
    root_pos_gt = jpos_gt[:, 0, :]
    root_pos_pred = jpos_pred[:, 0, :]
    root_vel_err = np.linalg.norm(
        (root_pos_pred[1:] - root_pos_pred[:-1])
        - (root_pos_gt[1:] - root_pos_gt[:-1]),
        axis=1,
    )
    root_ang_vel_error = np.linalg.norm(
        ang_vel_pred[:, 0, :] - ang_vel_gt[:, 0, :],
        axis=1,
    )

    # Root height error [m]
    root_height_error = frame_max_body_pos_err

    # Robot low-level magnitudes (optional)
    mean_dof_vel = np.full((num_frames,), np.nan, dtype=float)
    if robot_dof_vel is not None:
        if int(robot_dof_vel.shape[0]) != num_frames:
            raise ValueError(
                "robot_dof_vel frame length mismatch: "
                f"{robot_dof_vel.shape[0]} vs {num_frames}"
            )
        mean_dof_vel = np.linalg.norm(robot_dof_vel, axis=1)

    mean_dof_acc = np.full((num_frames,), np.nan, dtype=float)
    if robot_dof_acc is not None:
        if int(robot_dof_acc.shape[0]) != num_frames:
            raise ValueError(
                "robot_dof_acc frame length mismatch: "
                f"{robot_dof_acc.shape[0]} vs {num_frames}"
            )
        mean_dof_acc = np.linalg.norm(robot_dof_acc, axis=1)

    mean_dof_torque = np.full((num_frames,), np.nan, dtype=float)
    mean_torque_jump_norm = np.full((num_frames,), np.nan, dtype=float)
    mean_torque_jump_ratio = np.full((num_frames,), np.nan, dtype=float)
    if robot_dof_torque is not None:
        if int(robot_dof_torque.shape[0]) != num_frames:
            raise ValueError(
                "robot_dof_torque frame length mismatch: "
                f"{robot_dof_torque.shape[0]} vs {num_frames}"
            )
        mean_dof_torque = np.linalg.norm(robot_dof_torque, axis=1)
    chatter_torque = robot_low_level_dof_torque
    if chatter_torque is None:
        chatter_torque = robot_dof_torque
    if chatter_torque is not None and int(chatter_torque.shape[0]) > 1:
        torque_jump_norm, torque_jump_ratio = _compute_torque_jump_series(
            chatter_torque, robot_control_dt
        )
        mean_torque_jump_norm = _aggregate_sample_metric_to_frames(
            torque_jump_norm, num_frames
        )
        mean_torque_jump_ratio = _aggregate_sample_metric_to_frames(
            torque_jump_ratio, num_frames
        )

    mean_action_rate = np.full((num_frames,), np.nan, dtype=float)
    if robot_action_rate is not None:
        flat_action_rate = robot_action_rate.reshape(-1)
        if int(flat_action_rate.shape[0]) != num_frames:
            raise ValueError(
                "robot_action_rate frame length mismatch: "
                f"{flat_action_rate.shape[0]} vs {num_frames}"
            )
        mean_action_rate = flat_action_rate

    # Frame DataFrame (align lengths by padding NaN at the start where needed)
    def pad_front(x: np.ndarray, pad: int) -> np.ndarray:
        if pad <= 0:
            return x
        return np.concatenate(
            [np.full((pad,), np.nan, dtype=float), x], axis=0
        )

    df = pd.DataFrame(
        {
            "motion_key": [motion_key] * num_frames,
            "frame_idx": np.arange(num_frames, dtype=int),
            "mpjpe_g": mpjpe_g,
            "mpjpe_l": mpjpe_l,
            "mpjpe_pa": mpjpe_pa,
            "vel_dist": pad_front(vel_dist, 1),
            "accel_dist": pad_front(accel_dist, 2),
            "frame_max_body_pos_err": frame_max_body_pos_err,
            "whole_body_joints_dist": whole_body_joints_dist,
            "root_r_error": root_r_error,
            "root_p_error": root_p_error,
            "root_y_error": root_y_error,
            "root_quat_error": root_quat_error,
            "root_vel_error": pad_front(root_vel_err, 1),
            "root_ang_vel_error": root_ang_vel_error,
            "root_height_error": root_height_error,
            "mean_dof_vel": mean_dof_vel,
            "mean_dof_acc": mean_dof_acc,
            "mean_dof_torque": mean_dof_torque,
            "mean_torque_jump_norm": mean_torque_jump_norm,
            "mean_torque_jump_ratio": mean_torque_jump_ratio,
            "mean_action_rate": mean_action_rate,
        }
    )
    return df
