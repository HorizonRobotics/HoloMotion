#!/bin/bash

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

set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd "$repo_root"
source "$repo_root/train.env"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
HEADLESS="${HEADLESS:-true}"
CKPT_PATH="${1:-${CKPT_PATH:-}}"
if [[ -z "$CKPT_PATH" ]]; then
    echo "Usage: $0 CHECKPOINT [CONFIG] [HDF5_DATASET] [NUM_ENVS]" >&2
    echo "Alternatively set CKPT_PATH, CONFIG_NAME, EVAL_H5_DATASET_PATH and NUM_ENVS." >&2
    exit 2
fi

CONFIG_NAME="${2:-${CONFIG_NAME:-isaaclab}}"
case "$CONFIG_NAME" in
    isaaclab|eval_isaaclab)
        CONFIG_NAME="evaluation/standalone/isaaclab" ;;
    velocity_tracking|eval_velocity_tracking)
        CONFIG_NAME="evaluation/standalone/velocity_tracking" ;;
    evaluation/*)
        ;;
    *)
        CONFIG_NAME="evaluation/$CONFIG_NAME" ;;
esac

eval_h5_dataset_path="${3:-${EVAL_H5_DATASET_PATH:-['data/h5v2_datasets/lafan1']}}"
num_envs="${4:-${NUM_ENVS:-4}}"

exec "${Train_CONDA_PREFIX:?train.env must set Train_CONDA_PREFIX}/bin/accelerate" launch \
    "$repo_root/holomotion/src/evaluation/eval_motion_tracking_checkpoint.py" \
    --config-name="$CONFIG_NAME" \
    headless="$HEADLESS" \
    num_envs="$num_envs" \
    export_policy=true \
    dump_npzs=true \
    calc_per_clip_metrics=true \
    generate_report=true \
    motion_h5_path="$eval_h5_dataset_path" \
    +use_kv_cache=true \
    export_only=false \
    checkpoint="$CKPT_PATH" \
    project_name="HoloMotionMoTrack"
