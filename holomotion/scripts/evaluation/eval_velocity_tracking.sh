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

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"
source train.env
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
checkpoint="${1:-${CKPT_PATH:-}}"
if [[ -z "$checkpoint" ]]; then
    echo "Usage: $0 CHECKPOINT [Hydra overrides...] (or set CKPT_PATH)" >&2
    exit 2
fi
if [[ $# -gt 0 ]]; then shift; fi
config_name="${CONFIG_NAME:-evaluation/standalone/velocity_tracking}"
case "$config_name" in
    evaluation/*) ;;
    velocity_tracking|eval_velocity_tracking) config_name="evaluation/standalone/velocity_tracking" ;;
    *) config_name="evaluation/$config_name" ;;
esac
exec "${Train_CONDA_PREFIX}/bin/python"     holomotion/src/evaluation/eval_velocity_tracking.py     "--config-name=$config_name"     "project_name=HoloMotionVelocityTracking"     "num_envs=${NUM_ENVS:-1}"     "headless=${HEADLESS:-false}"     "experiment_name=velocity_tracking"     "checkpoint=$checkpoint"     '+env.config.commands.base_velocity.params.resampling_time_range=[3,5]'     "$@"
