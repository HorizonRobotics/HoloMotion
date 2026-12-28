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


"""Evaluation constants shared by metric implementations."""

DEFAULT_ROOT_HEIGHT_THRESHOLD_M = 0.25
DEFAULT_ROBOT_CONTROL_DT = 1.0 / 50.0
TORQUE_JUMP_RATIO_EPS = 1e-6
MIN_WELCH_SAMPLES = 8
STABILITY_BURST_WINDOW_SECONDS = 0.5
TOUCHDOWN_WINDOW_SECONDS = 0.05
ROOT_BODY_INDEX = 0
PROBABILITY_EPS = 1e-12
TURNING_YAW_RANGE_THRESHOLD_RAD = 0.3
