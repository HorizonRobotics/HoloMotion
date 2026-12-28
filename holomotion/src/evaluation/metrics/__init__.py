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


"""Stable metric API; implementations are grouped by purpose."""

from .constants import (
    DEFAULT_ROOT_HEIGHT_THRESHOLD_M,
    DEFAULT_ROBOT_CONTROL_DT,
    TORQUE_JUMP_RATIO_EPS,
    MIN_WELCH_SAMPLES,
    STABILITY_BURST_WINDOW_SECONDS,
    TOUCHDOWN_WINDOW_SECONDS,
    ROOT_BODY_INDEX,
    PROBABILITY_EPS,
    TURNING_YAW_RANGE_THRESHOLD_RAD,
)
from .tracking import (
    compute_position_error,
    compute_root_height_error,
    root_height_success,
    quat_inv,
    quat_apply,
    p_mpjpe,
)
from .metadata import (
    _parse_clip_len_from_name,
    _parse_metadata_entry,
    _extract_robot_control_dt,
    _extract_low_level_contact_dt,
    _aggregate_sample_metric_to_frames,
    parse_ckpt_and_dataset_from_eval_dirname,
)
from .smoothness import (
    _compute_torque_jump_series,
    _safe_nanpercentile,
    _safe_nanmean,
    _safe_nanmedian,
    _compute_rolling_nanmean_max,
    _integrate_psd_band,
    _compute_psd_high_frequency_ratio,
    _compute_torque_chatter_hf_ratio,
    _compute_clip_torque_jump_summary,
)
from .contact import (
    _compute_contact_stability_metrics,
)
from .stability import (
    _yaw_from_quat_xyzw,
    _compute_clip_yaw_summary,
    _compute_torso_roll_pitch_stability_metrics,
    _compute_expert_switching_js_div,
    _compute_clip_stability_summary,
)
from .per_frame import (
    _per_frame_metrics_from_npz,
)
from .offline import (
    offline_evaluate_dumped_npzs,
    run_evaluation,
)
