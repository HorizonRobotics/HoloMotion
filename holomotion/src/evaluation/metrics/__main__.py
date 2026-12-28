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


import argparse
from .constants import DEFAULT_ROOT_HEIGHT_THRESHOLD_M
from .offline import run_evaluation

if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--npz_dir", type=str, required=True)
    argument_parser.add_argument(
        "--dataset_suffix",
        type=str,
        required=True,
    )
    argument_parser.add_argument(
        "--failure_pos_err_thresh_m",
        type=float,
        default=DEFAULT_ROOT_HEIGHT_THRESHOLD_M,
    )
    argument_parser.add_argument(
        "--metric_calculation",
        type=str,
        choices=["per_clip", "per_frame"],
        default="per_clip",
        help="Calculation mode for dataset metrics. 'per_clip' averages clip means (Macro). 'per_frame' averages all frames (Micro).",
    )
    argument_parser.add_argument(
        "--dof_mode",
        type=str,
        choices=["29", "23"],
        default="29",
        help="Compute metrics for full 29 DoF or reduced 23 DoF (excluding hands).",
    )
    argument_parser.add_argument(
        "--threadpool_max_workers",
        type=int,
        default=None,
        help="Max workers for per-NPZ ThreadPoolExecutor. "
        "Default: None (auto = min(num_files, 24)).",
    )
    args = argument_parser.parse_args()

    run_evaluation(
        npz_dir=args.npz_dir,
        dataset_suffix=args.dataset_suffix,
        failure_pos_err_thresh_m=args.failure_pos_err_thresh_m,
        metric_calculation=args.metric_calculation,
        dof_mode=args.dof_mode,
        threadpool_max_workers=args.threadpool_max_workers,
    )
