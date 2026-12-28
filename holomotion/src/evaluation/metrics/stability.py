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


"""Stability evaluation metrics."""

from typing import Dict
import numpy as np
from .constants import (
    PROBABILITY_EPS,
    ROOT_BODY_INDEX,
    STABILITY_BURST_WINDOW_SECONDS,
    TURNING_YAW_RANGE_THRESHOLD_RAD,
)
from .smoothness import (
    _compute_psd_high_frequency_ratio,
    _compute_rolling_nanmean_max,
    _compute_torque_chatter_hf_ratio,
    _compute_torque_jump_series,
    _safe_nanmean,
    _safe_nanpercentile,
)
from .contact import _compute_contact_stability_metrics


def _yaw_from_quat_xyzw(q_xyzw: np.ndarray) -> np.ndarray:
    q_xyzw = np.asarray(q_xyzw, dtype=float)
    x = q_xyzw[..., 0]
    y = q_xyzw[..., 1]
    z = q_xyzw[..., 2]
    w = q_xyzw[..., 3]
    return np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _compute_clip_yaw_summary(data: Dict[str, np.ndarray]) -> Dict[str, float]:
    q_ref = np.asarray(data["ref_global_rotation_quat"])[:, 0, :]
    q_robot = np.asarray(data["robot_global_rotation_quat"])[:, 0, :]
    norms_ref = np.linalg.norm(q_ref, axis=1)
    norms_robot = np.linalg.norm(q_robot, axis=1)
    valid_mask = (
        (norms_ref > 0.0)
        & (norms_robot > 0.0)
        & np.isfinite(norms_ref)
        & np.isfinite(norms_robot)
    )
    if np.count_nonzero(valid_mask) < 2:
        return {
            "root_yaw_drift_error": float("nan"),
            "ref_root_yaw_range": float("nan"),
            "turning_motion_rate": float("nan"),
        }

    q_ref_valid = q_ref[valid_mask] / norms_ref[valid_mask, None]
    q_robot_valid = q_robot[valid_mask] / norms_robot[valid_mask, None]
    ref_yaw = np.unwrap(_yaw_from_quat_xyzw(q_ref_valid))
    robot_yaw = np.unwrap(_yaw_from_quat_xyzw(q_robot_valid))

    ref_yaw_delta = ref_yaw[-1] - ref_yaw[0]
    robot_yaw_delta = robot_yaw[-1] - robot_yaw[0]
    ref_yaw_range = float(np.nanmax(ref_yaw) - np.nanmin(ref_yaw))
    return {
        "root_yaw_drift_error": float(abs(robot_yaw_delta - ref_yaw_delta)),
        "ref_root_yaw_range": ref_yaw_range,
        "turning_motion_rate": float(
            ref_yaw_range >= TURNING_YAW_RANGE_THRESHOLD_RAD
        ),
    }


def _compute_torso_roll_pitch_stability_metrics(
    robot_global_angular_velocity: np.ndarray,
    robot_control_dt: float,
) -> Dict[str, float]:
    angular_velocity = np.asarray(robot_global_angular_velocity, dtype=float)
    if angular_velocity.ndim != 3 or angular_velocity.shape[0] == 0:
        return {
            "torso_rp_hf_ratio": float("nan"),
            "torso_rp_angacc_p95": float("nan"),
        }

    torso_roll_pitch_vel = angular_velocity[:, ROOT_BODY_INDEX, :2]
    torso_roll_pitch_speed = np.linalg.norm(torso_roll_pitch_vel, axis=1)
    hf_ratio = _compute_psd_high_frequency_ratio(
        torso_roll_pitch_speed,
        robot_control_dt,
        high_band_low_hz=5.0,
        band_high_hz=20.0,
    )

    if torso_roll_pitch_vel.shape[0] <= 1:
        angacc_p95 = float("nan")
    else:
        roll_pitch_angacc = np.diff(torso_roll_pitch_vel, axis=0) / float(
            robot_control_dt
        )
        roll_pitch_angacc_mag = np.linalg.norm(roll_pitch_angacc, axis=1)
        angacc_p95 = _safe_nanpercentile(roll_pitch_angacc_mag, 95.0)

    return {
        "torso_rp_hf_ratio": hf_ratio,
        "torso_rp_angacc_p95": angacc_p95,
    }


def _compute_expert_switching_js_div(
    robot_moe_expert_logits: np.ndarray | None,
) -> float:
    if robot_moe_expert_logits is None:
        return float("nan")

    logits = np.asarray(robot_moe_expert_logits, dtype=float)
    if logits.ndim != 3 or logits.shape[0] <= 1 or logits.shape[-1] <= 1:
        return float("nan")

    if not np.all(np.isfinite(logits)):
        return float("nan")

    shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted_logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    prev_probs = np.clip(probs[:-1], PROBABILITY_EPS, 1.0)
    next_probs = np.clip(probs[1:], PROBABILITY_EPS, 1.0)
    mixture = 0.5 * (prev_probs + next_probs)

    kl_prev = np.sum(
        prev_probs * (np.log(prev_probs) - np.log(mixture)), axis=-1
    )
    kl_next = np.sum(
        next_probs * (np.log(next_probs) - np.log(mixture)), axis=-1
    )
    js_divergence = 0.5 * (kl_prev + kl_next) / np.log(2.0)
    return _safe_nanmean(js_divergence)


def _compute_clip_stability_summary(
    data: Dict[str, np.ndarray],
    robot_control_dt: float,
    low_level_contact_dt: float,
) -> Dict[str, float]:
    robot_low_level_dof_torque = (
        np.asarray(data["robot_low_level_dof_torque"])
        if "robot_low_level_dof_torque" in data
        else None
    )
    if robot_low_level_dof_torque is None and "robot_dof_torque" in data:
        robot_low_level_dof_torque = np.asarray(data["robot_dof_torque"])

    if robot_low_level_dof_torque is None:
        torque_chatter_hf_ratio = float("nan")
        torque_jump_burst_max = float("nan")
    else:
        torque_chatter_hf_ratio = _compute_torque_chatter_hf_ratio(
            robot_low_level_dof_torque, low_level_contact_dt
        )
        _, torque_jump_ratio = _compute_torque_jump_series(
            robot_low_level_dof_torque, low_level_contact_dt
        )
        torque_jump_window = max(
            1,
            int(
                round(
                    STABILITY_BURST_WINDOW_SECONDS
                    / float(low_level_contact_dt)
                )
            ),
        )
        torque_jump_burst_max = _compute_rolling_nanmean_max(
            torque_jump_ratio[1:], torque_jump_window
        )

    torso_metrics = _compute_torso_roll_pitch_stability_metrics(
        np.asarray(data["robot_global_angular_velocity"]),
        robot_control_dt,
    )
    contact_metrics = _compute_contact_stability_metrics(
        np.asarray(data["robot_low_level_foot_contact"])
        if "robot_low_level_foot_contact" in data
        else None,
        np.asarray(data["robot_low_level_foot_normal_force"])
        if "robot_low_level_foot_normal_force" in data
        else None,
        np.asarray(data["robot_low_level_foot_tangent_speed"])
        if "robot_low_level_foot_tangent_speed" in data
        else None,
        low_level_contact_dt,
    )
    expert_switching_js_div = _compute_expert_switching_js_div(
        np.asarray(data["robot_moe_expert_logits"])
        if "robot_moe_expert_logits" in data
        else None
    )
    return {
        "torque_chatter_hf_ratio": torque_chatter_hf_ratio,
        "torque_jump_burst_max": torque_jump_burst_max,
        "expert_switching_js_div": expert_switching_js_div,
        **torso_metrics,
        **contact_metrics,
    }
