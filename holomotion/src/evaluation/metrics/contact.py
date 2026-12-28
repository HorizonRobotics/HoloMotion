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


"""Contact evaluation metrics."""

from typing import Dict
import numpy as np
from .constants import TOUCHDOWN_WINDOW_SECONDS
from .smoothness import _safe_nanpercentile


def _compute_contact_stability_metrics(
    foot_contact_samples: np.ndarray | None,
    foot_normal_force_samples: np.ndarray | None,
    foot_tangent_speed_samples: np.ndarray | None,
    contact_dt: float,
) -> Dict[str, float]:
    metrics = {
        "foot_contact_toggle_rate": float("nan"),
        "foot_impact_force_p95": float("nan"),
        "stance_slip_speed_p95": float("nan"),
    }
    if (
        foot_contact_samples is None
        or foot_normal_force_samples is None
        or foot_tangent_speed_samples is None
    ):
        return metrics

    contact = np.asarray(foot_contact_samples, dtype=float)
    normal_force = np.asarray(foot_normal_force_samples, dtype=float)
    tangent_speed = np.asarray(foot_tangent_speed_samples, dtype=float)
    if (
        contact.shape != normal_force.shape
        or contact.shape != tangent_speed.shape
        or contact.ndim != 2
        or contact.shape[1] != 2
    ):
        return metrics

    finite_contact = np.isfinite(contact)
    if not np.any(finite_contact):
        return metrics

    contact_binary = np.where(contact >= 0.5, 1.0, 0.0)
    valid_pair_mask = finite_contact[1:] & finite_contact[:-1]
    toggle_count = int(
        np.sum(
            np.abs(contact_binary[1:] - contact_binary[:-1]) * valid_pair_mask
        )
    )
    clip_duration_seconds = float(contact.shape[0]) * float(contact_dt)
    if clip_duration_seconds > 0.0:
        metrics["foot_contact_toggle_rate"] = (
            float(toggle_count) / clip_duration_seconds
        )

    touchdown_window = max(
        1, int(round(TOUCHDOWN_WINDOW_SECONDS / float(contact_dt)))
    )
    touchdown_peaks = []
    for foot_idx in range(2):
        foot_contact = contact_binary[:, foot_idx]
        foot_force = normal_force[:, foot_idx]
        onset_mask = np.zeros_like(foot_contact, dtype=bool)
        onset_mask[0] = foot_contact[0] >= 0.5
        onset_mask[1:] = (foot_contact[1:] >= 0.5) & (foot_contact[:-1] < 0.5)
        for onset_idx in np.flatnonzero(onset_mask):
            window = foot_force[onset_idx : onset_idx + touchdown_window]
            if window.size == 0 or np.all(~np.isfinite(window)):
                continue
            touchdown_peaks.append(float(np.nanmax(window)))
    metrics["foot_impact_force_p95"] = _safe_nanpercentile(
        np.asarray(touchdown_peaks, dtype=float), 95.0
    )

    stance_slip_mask = (contact_binary >= 0.5) & np.isfinite(tangent_speed)
    if np.any(stance_slip_mask):
        metrics["stance_slip_speed_p95"] = _safe_nanpercentile(
            tangent_speed[stance_slip_mask], 95.0
        )
    return metrics
