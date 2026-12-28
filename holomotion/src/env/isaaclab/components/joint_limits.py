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
# This file was originally copied from the [ASAP] repository:
# https://github.com/LeCAR-Lab/ASAP
# Modifications have been made to fit the needs of this project.

"""Joint selection and actuator-limit lookup shared by IsaacLab tasks."""
from __future__ import annotations
import torch
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from isaaclab.assets import Articulation

def _joint_ids_to_tensor(
    joint_ids: slice | list[int] | tuple[int, ...] | torch.Tensor | None,
    num_joints: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Convert joint indices to a dense tensor in articulation order."""
    if joint_ids is None:
        return torch.arange(num_joints, device=device, dtype=torch.long)
    if isinstance(joint_ids, slice):
        if joint_ids == slice(None):
            return torch.arange(num_joints, device=device, dtype=torch.long)
        return torch.arange(num_joints, device=device, dtype=torch.long)[
            joint_ids
        ]
    if isinstance(joint_ids, torch.Tensor):
        return joint_ids.to(device=device, dtype=torch.long).flatten()
    return torch.tensor(joint_ids, device=device, dtype=torch.long)


def _select_effort_limit_vector(
    asset: Articulation,
    selected_joint_ids: torch.Tensor,
) -> torch.Tensor:
    """Build a per-joint effort-limit vector from instantiated actuators."""
    num_joints = asset.data.applied_torque.shape[1]
    device = asset.data.applied_torque.device
    dtype = asset.data.applied_torque.dtype

    effort_limit_vec = torch.zeros(num_joints, device=device, dtype=dtype)
    is_filled = torch.zeros(num_joints, device=device, dtype=torch.bool)

    for actuator in asset.actuators.values():
        actuator_joint_ids = _joint_ids_to_tensor(
            actuator.joint_indices, num_joints=num_joints, device=device
        )
        actuator_effort_limit = torch.as_tensor(
            actuator.effort_limit, device=device, dtype=dtype
        )
        if actuator_effort_limit.ndim == 0:
            actuator_effort_limit = actuator_effort_limit.expand(
                actuator_joint_ids.numel()
            )
        elif actuator_effort_limit.ndim == 2:
            if actuator_effort_limit.shape[0] > 1:
                reference = actuator_effort_limit[0].unsqueeze(0)
                if not torch.allclose(
                    actuator_effort_limit,
                    reference.expand_as(actuator_effort_limit),
                ):
                    raise ValueError(
                        "normed_torque_rate requires actuator effort limits to be static across envs."
                    )
            actuator_effort_limit = actuator_effort_limit[0]
        elif actuator_effort_limit.ndim != 1:
            raise ValueError(
                "normed_torque_rate expects actuator effort limits to be scalar, 1-D, or 2-D tensors."
            )

        if actuator_effort_limit.numel() != actuator_joint_ids.numel():
            raise ValueError(
                "normed_torque_rate found mismatched actuator joint indices and effort limits."
            )

        effort_limit_vec[actuator_joint_ids] = actuator_effort_limit
        is_filled[actuator_joint_ids] = True

    if not torch.all(is_filled[selected_joint_ids]):
        missing_joint_ids = selected_joint_ids[~is_filled[selected_joint_ids]]
        raise ValueError(
            "normed_torque_rate could not resolve actuator effort limits for "
            f"joint ids {missing_joint_ids.tolist()}."
        )

    selected_effort_limits = effort_limit_vec[selected_joint_ids]
    if not torch.all(torch.isfinite(selected_effort_limits)):
        raise ValueError(
            "normed_torque_rate requires finite actuator effort limits for all selected joints."
        )
    if not torch.all(selected_effort_limits > 0.0):
        raise ValueError(
            "normed_torque_rate requires strictly positive actuator effort limits for all selected joints."
        )

    return selected_effort_limits
