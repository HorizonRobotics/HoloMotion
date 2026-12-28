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


"""Metadata evaluation metrics."""

from typing import Dict
from typing import Optional
import json
import numpy as np
import os
import re
from .constants import DEFAULT_ROBOT_CONTROL_DT


def _parse_clip_len_from_name(filename: str) -> Optional[int]:
    """Extract clip length from filename suffix '__start_XXX_len_N'."""
    m = re.search(r"__start_\d+_len_(\d+)", os.path.basename(filename))
    return int(m.group(1)) if m else None


def _parse_metadata_entry(raw_metadata) -> Dict[str, object]:
    if raw_metadata is None:
        return {}

    parsed = raw_metadata
    if isinstance(parsed, np.ndarray):
        if parsed.shape != ():
            return {}
        parsed = parsed.item()

    if isinstance(parsed, dict):
        return parsed

    if isinstance(parsed, bytes):
        parsed = parsed.decode("utf-8")

    if isinstance(parsed, str):
        try:
            obj = json.loads(parsed)
        except json.JSONDecodeError:
            return {}
        return obj if isinstance(obj, dict) else {}

    return {}


def _extract_robot_control_dt(
    metadata: Dict[str, object], raw_data: Dict[str, np.ndarray]
) -> float:
    if "robot_low_level_torque_dt" in raw_data:
        raw_dt = np.asarray(raw_data["robot_low_level_torque_dt"]).item()
    else:
        raw_dt = metadata.get(
            "robot_low_level_torque_dt",
            metadata.get("robot_control_dt", DEFAULT_ROBOT_CONTROL_DT),
        )
    try:
        robot_control_dt = float(raw_dt)
    except (TypeError, ValueError):
        return DEFAULT_ROBOT_CONTROL_DT

    if not np.isfinite(robot_control_dt) or robot_control_dt <= 0.0:
        return DEFAULT_ROBOT_CONTROL_DT
    return robot_control_dt


def _extract_low_level_contact_dt(
    metadata: Dict[str, object],
    raw_data: Dict[str, np.ndarray],
    robot_control_dt: float,
) -> float:
    if "robot_low_level_contact_dt" in raw_data:
        raw_dt = np.asarray(raw_data["robot_low_level_contact_dt"]).item()
    else:
        raw_dt = metadata.get(
            "robot_low_level_contact_dt",
            metadata.get(
                "robot_low_level_torque_dt",
                metadata.get("robot_control_dt", robot_control_dt),
            ),
        )
    try:
        contact_dt = float(raw_dt)
    except (TypeError, ValueError):
        return robot_control_dt

    if not np.isfinite(contact_dt) or contact_dt <= 0.0:
        return robot_control_dt
    return contact_dt


def _aggregate_sample_metric_to_frames(
    sample_metric: np.ndarray, num_frames: int
) -> np.ndarray:
    if int(sample_metric.shape[0]) == num_frames:
        return sample_metric.astype(float, copy=False)
    if num_frames <= 0:
        return np.empty((0,), dtype=float)

    aggregated = np.full((num_frames,), np.nan, dtype=float)
    for frame_idx, chunk in enumerate(
        np.array_split(sample_metric, num_frames)
    ):
        if chunk.size == 0:
            continue
        if np.all(np.isnan(chunk)):
            continue
        aggregated[frame_idx] = float(np.nanmean(chunk))
    return aggregated


def parse_ckpt_and_dataset_from_eval_dirname(
    eval_dir_name: str, dataset_suffix: str
):
    VALID_PREFIXES = ["isaaclab_eval_output_", "mujoco_eval_output_"]

    matched_prefix = None
    for prefix in VALID_PREFIXES:
        if eval_dir_name.startswith(prefix):
            matched_prefix = prefix
            break

    if matched_prefix is None:
        return None, None

    rest = eval_dir_name[len(matched_prefix) :]
    if not rest.endswith(dataset_suffix):
        return None, None

    model_part = rest[: -len(dataset_suffix)]
    if model_part.endswith("_"):
        model_part = model_part[:-1]

    m = re.search(r"model_(\d+)$", model_part)
    if not m:
        return None, dataset_suffix

    return m.group(1), dataset_suffix
