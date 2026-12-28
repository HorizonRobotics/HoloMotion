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


"""Protocol for the unchanged official HumanTracker evaluator."""

from __future__ import annotations

PROTOCOL = "humantracker_whole_body"


def validate_protocol(spec):
    if spec.get("evaluation_protocol") != PROTOCOL:
        raise ValueError("Explicit HumanTracker protocol is required")
    if spec.get("actor_observation_mode", "full") not in (
        "full",
        "actor_only",
    ):
        raise ValueError("Unknown Actor observation execution mode")
    protocol = spec["humantracker"]
    expected = dict(
        physics_profile="humantracker",
        physics_initialization="zero_velocity",
        termination_metric="whole_body",
        control_hz=50,
        physics_hz=200,
        complete_rollout_after_first_violation=True,
    )
    for key, value in expected.items():
        if (
            type(protocol.get(key)) is not type(value)
            or protocol[key] != value
        ):
            raise ValueError("HumanTracker protocol mismatch: " + key)
    if spec.get("source_warmup_steps", 0) != 0:
        raise ValueError(
            "Canonical zero-velocity evaluation has no teacher/source warmup"
        )
    if spec.get("physics_profile", "humantracker") != "humantracker":
        raise ValueError(
            "Native fixed-plane physics cannot be labeled HumanTracker"
        )
    if spec.get("collection_action_noise_std", 0.0) != 0.0:
        raise ValueError(
            "Canonical clean evaluation has no extra execution noise"
        )
    if not spec.get("fixed_cases") or not spec.get("students"):
        raise ValueError(
            "Pinned AMASS cases and policy inventory are required"
        )
    validation = spec.get("validation_dataset")
    if validation is None:
        if tuple(spec.get("modes", ())) != ("VR-3", "VR-5", "WholeBody-14"):
            raise ValueError(
                "Preserve the existing three student command modes"
            )
    else:
        if (
            validation.get("frame_policy") != "full_clip"
            or validation.get("split")
            != ("test" if validation.get("kind") == "humantracker" else "val")
            or not validation.get("manifest")
            or not validation.get("manifest_sha256")
            or type(validation.get("expected_clips")) is not int
            or validation["expected_clips"] <= 0
            or len(spec.get("modes", ())) != 1
            or spec["modes"][0] not in ("VR-3", "VR-5", "WholeBody-14")
            or type(spec.get("visualization_replay", False)) is not bool
            or spec.get("save_trajectories")
            is not bool(spec.get("visualization_replay", False))
        ):
            raise ValueError(
                "Full validation requires pinned val membership, full clips, one supported command mode and an explicit metrics-only or full-trace replay output"
            )
    return protocol
