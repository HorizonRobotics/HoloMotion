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


"""Metrics for the unchanged official HumanTracker evaluator."""

from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def capture_official_metric(backend):
    """Observe the canonical runner's exact state list; never change its result."""
    import numpy as np
    from humantracker.eval.core import termination_metrics as core

    original = backend.calculate_trajectory_length
    captured = {}

    def observe(
        states, reference, model, metric="trunk", *, ref_start_index=0
    ):
        result = original(
            states, reference, model, metric, ref_start_index=ref_start_index
        )
        if metric != "whole_body":
            raise ValueError("The official runner changed termination metric")
        # The official loop has already executed EVERY reference frame here.
        count = len(reference["kpt2gv_pose"]) - ref_start_index
        if len(states) != count:
            raise ValueError(
                "Official rollout did not reach its exact reference endpoint"
            )
        alignment = core._error_poses(
            states[0], reference["kpt2gv_pose"][ref_start_index], model
        )
        inverse = np.linalg.inv(alignment)
        first = None
        for index, state in enumerate(states):
            error = (
                core._error_poses(
                    state,
                    reference["kpt2gv_pose"][index + ref_start_index],
                    model,
                )
                @ inverse
            )
            if core._whole_body_terminated(error, state):
                first = index + 1
                break
        expected_step = count if first is None else first
        if result != (expected_step / count, expected_step):
            raise ValueError(
                "Observed first violation disagrees with the unchanged official metric"
            )
        captured.update(
            states=states,
            reference=reference,
            first_violation_step=first,
            length_ratio=result[0],
            termination_step=result[1],
            success=bool(result[0] >= 1.0),
        )
        return result

    backend.calculate_trajectory_length = observe
    try:
        yield captured
    finally:
        backend.calculate_trajectory_length = original
