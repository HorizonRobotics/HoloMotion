"""Dynamics prediction modules; training lives in algo.mbrl.world_model."""

from holomotion.src.models.world_model.config import WorldModelConfig
from holomotion.src.models.world_model.model import DifferentiableWorldModel

__all__ = ["WorldModelConfig", "DifferentiableWorldModel"]
