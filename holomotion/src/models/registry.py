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

"""Explicit registry of PPO backbone network classes selectable by config."""

from __future__ import annotations

from holomotion.src.models.layers.mlp import (
    MLP,
    ConvMLP,
    DeepseekV3MLP,
)
from holomotion.src.models.policies.ppo.moe import (
    GroupedMoETransformerPolicy,
)
from holomotion.src.models.policies.ppo.reference_routing import (
    ReferenceRoutedGroupedMoETransformerPolicy,
    ReferenceRoutedGroupedMoETransformerPolicyV2,
    ReferenceRoutedGroupedMoETransformerPolicyV3,
)

NETWORK_REGISTRY: dict[str, type] = {
    "MLP": MLP,
    "ConvMLP": ConvMLP,
    "DeepseekV3MLP": DeepseekV3MLP,
    "GroupedMoETransformerPolicy": GroupedMoETransformerPolicy,
    "ReferenceRoutedGroupedMoETransformerPolicy": (
        ReferenceRoutedGroupedMoETransformerPolicy
    ),
    "ReferenceRoutedGroupedMoETransformerPolicyV2": (
        ReferenceRoutedGroupedMoETransformerPolicyV2
    ),
    "ReferenceRoutedGroupedMoETransformerPolicyV3": (
        ReferenceRoutedGroupedMoETransformerPolicyV3
    ),
}


def resolve_network_class(name: str) -> type:
    """Resolve a configured network type name from the explicit registry."""
    network_class = NETWORK_REGISTRY.get(name)
    if network_class is None:
        available = sorted(NETWORK_REGISTRY)
        raise NotImplementedError(
            f"Unknown network type: {name}. Available classes: {available}"
        )
    return network_class


__all__ = ["NETWORK_REGISTRY", "resolve_network_class"]
