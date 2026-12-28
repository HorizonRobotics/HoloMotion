"""Value networks shared by training algorithms."""

from holomotion.src.models.critics.tracking import TrackingCritic
from holomotion.src.models.critics.native import NativeCriticAdapter

__all__ = ["TrackingCritic", "NativeCriticAdapter"]
