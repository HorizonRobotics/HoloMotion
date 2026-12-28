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


"""Smoothness evaluation metrics."""

from typing import Dict
import numpy as np
from scipy.signal import welch
from .constants import MIN_WELCH_SAMPLES, TORQUE_JUMP_RATIO_EPS


def _compute_torque_jump_series(
    torque_samples: np.ndarray, torque_dt: float
) -> tuple[np.ndarray, np.ndarray]:
    num_samples = int(torque_samples.shape[0])
    torque_jump_norm = np.full((num_samples,), np.nan, dtype=float)
    torque_jump_ratio = np.full((num_samples,), np.nan, dtype=float)
    if num_samples <= 1:
        return torque_jump_norm, torque_jump_ratio

    torque_mag = np.linalg.norm(torque_samples, axis=1)
    torque_delta_norm = np.linalg.norm(
        torque_samples[1:] - torque_samples[:-1], axis=1
    )
    torque_jump_norm[1:] = torque_delta_norm / torque_dt
    torque_scale = np.maximum(
        np.maximum(torque_mag[1:], torque_mag[:-1]), TORQUE_JUMP_RATIO_EPS
    )
    torque_jump_ratio[1:] = torque_delta_norm / torque_scale
    return torque_jump_norm, torque_jump_ratio


def _safe_nanpercentile(values: np.ndarray, q: float) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.nanpercentile(arr, q))


def _safe_nanmean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr))


def _safe_nanmedian(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def _compute_rolling_nanmean_max(
    values: np.ndarray, window_size: int
) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return float("nan")
    if window_size <= 1:
        return float(np.nanmax(arr))

    best = float("nan")
    max_start = int(arr.size) - int(window_size) + 1
    if max_start <= 0:
        if np.all(np.isnan(arr)):
            return float("nan")
        return float(np.nanmean(arr))

    for start in range(max_start):
        window = arr[start : start + window_size]
        if np.all(np.isnan(window)):
            continue
        mean_value = float(np.nanmean(window))
        if np.isnan(best) or mean_value > best:
            best = mean_value
    return best


def _integrate_psd_band(
    frequencies: np.ndarray,
    power_density: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    if (
        not np.isfinite(low_hz)
        or not np.isfinite(high_hz)
        or high_hz <= low_hz
    ):
        return float("nan")
    band_mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(band_mask):
        return float("nan")
    band_freq = frequencies[band_mask]
    band_power = power_density[band_mask]
    if band_freq.size == 1:
        return float(band_power[0])
    return float(np.trapz(band_power, band_freq))


def _compute_psd_high_frequency_ratio(
    signal_values: np.ndarray,
    sample_dt: float,
    *,
    high_band_low_hz: float,
    band_high_hz: float,
    band_low_hz: float = 0.5,
) -> float:
    samples = np.asarray(signal_values, dtype=float).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if samples.size < MIN_WELCH_SAMPLES:
        return float("nan")

    sample_rate_hz = 1.0 / float(sample_dt)
    max_band_hz = min(float(band_high_hz), 0.45 * sample_rate_hz)
    if max_band_hz <= max(float(band_low_hz), float(high_band_low_hz)):
        return float("nan")

    nperseg = min(int(samples.size), 256)
    frequencies, power_density = welch(
        samples,
        fs=sample_rate_hz,
        nperseg=nperseg,
        detrend="constant",
        average="mean",
    )
    total_power = _integrate_psd_band(
        frequencies, power_density, float(band_low_hz), max_band_hz
    )
    high_power = _integrate_psd_band(
        frequencies, power_density, float(high_band_low_hz), max_band_hz
    )
    if (
        not np.isfinite(total_power)
        or total_power <= 0.0
        or not np.isfinite(high_power)
    ):
        return float("nan")
    return float(high_power / total_power)


def _compute_torque_chatter_hf_ratio(
    low_level_torque: np.ndarray, low_level_dt: float
) -> float:
    torque_samples = np.asarray(low_level_torque, dtype=float)
    if torque_samples.ndim != 2 or torque_samples.shape[0] < MIN_WELCH_SAMPLES:
        return float("nan")

    ratios = []
    for joint_idx in range(int(torque_samples.shape[1])):
        ratio = _compute_psd_high_frequency_ratio(
            torque_samples[:, joint_idx],
            low_level_dt,
            high_band_low_hz=10.0,
            band_high_hz=40.0,
        )
        if np.isfinite(ratio):
            ratios.append(ratio)
    if len(ratios) == 0:
        return float("nan")
    return float(np.mean(ratios))


def _compute_clip_torque_jump_summary(
    data: Dict[str, np.ndarray],
    dof_mode: str,
    torque_dt: float,
) -> Dict[str, float]:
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

    if dof_mode == "23" and robot_dof_torque is not None:
        total_dofs_in_file = int(robot_dof_torque.shape[1])
        if total_dofs_in_file == 29:
            idx_23_in_29_dof = list(range(19)) + list(range(22, 26))
            robot_dof_torque = robot_dof_torque[:, idx_23_in_29_dof]
            if (
                robot_low_level_dof_torque is not None
                and int(robot_low_level_dof_torque.shape[1])
                == total_dofs_in_file
            ):
                robot_low_level_dof_torque = robot_low_level_dof_torque[
                    :, idx_23_in_29_dof
                ]

    chatter_torque = robot_low_level_dof_torque
    if chatter_torque is None:
        chatter_torque = robot_dof_torque

    if chatter_torque is None or int(chatter_torque.shape[0]) <= 1:
        return {
            "mean_torque_jump_norm": float("nan"),
            "p95_torque_jump_norm": float("nan"),
            "mean_torque_jump_ratio": float("nan"),
            "p95_torque_jump_ratio": float("nan"),
        }

    torque_jump_norm, torque_jump_ratio = _compute_torque_jump_series(
        chatter_torque, torque_dt
    )
    return {
        "mean_torque_jump_norm": float(np.nanmean(torque_jump_norm)),
        "p95_torque_jump_norm": float(
            np.nanpercentile(torque_jump_norm[1:], 95)
        ),
        "mean_torque_jump_ratio": float(np.nanmean(torque_jump_ratio)),
        "p95_torque_jump_ratio": float(
            np.nanpercentile(torque_jump_ratio[1:], 95)
        ),
    }
