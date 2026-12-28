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


"""Stable public API. Implementations are grouped by responsibility."""

import hydra
from omegaconf import OmegaConf

from holomotion.src.evaluation.mujoco.evaluator import (
    DEFAULT_FEET_BODY_NAMES,
)
from holomotion.src.evaluation.mujoco.reporting import (
    ONNX_IO_DUMP_DIRNAME,
)
from holomotion.src.evaluation.mujoco.rendering import (
    OffscreenRenderer,
    VelocityKeyboardHandler,
)
from holomotion.src.evaluation.mujoco.evaluator import (
    _coerce_config_bool,
    MujocoEvaluator,
)
from holomotion.src.evaluation.mujoco.configuration import (
    _get_config_value,
    _normalize_ckpt_name_list,
    _resolve_multi_ckpt_paths,
    _resolve_eval_ckpt_paths,
    process_config,
    require_supported_model_type,
)
from holomotion.src.evaluation.mujoco.reporting import (
    _checkpoint_tag_from_path,
    _build_eval_output_dir,
    _build_onnx_io_dump_dir,
    _build_onnx_io_dump_path,
    _build_onnx_io_dump_readme_text,
    write_onnx_io_dump_readme,
    _infer_step_from_ckpt_name,
    _read_total_macro_row,
    _write_total_macro_summary_table,
)
from holomotion.src.evaluation.mujoco.batch import (
    _allocate_actor_counts,
    _ray_actors_per_gpu_backoff_candidates,
    _is_ray_eval_startup_oom_error,
    _create_ray_evaluator,
    run_mujoco_sim2sim_eval,
)


@hydra.main(
    config_path="../../config",
    config_name="evaluation/standalone/mujoco",
    version_base=None,
)
def main(override_config: OmegaConf):
    run_mujoco_sim2sim_eval(override_config)


if __name__ == "__main__":
    main()
