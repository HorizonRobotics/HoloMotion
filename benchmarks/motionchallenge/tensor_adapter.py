"""Expose HoloMotion's released inference implementation to MotionChallenge."""

from holomotion.scripts.evaluation.supermimic_benchmark_policy import (
    TensorSuperMimic as HoloMotionPolicy,
)

__all__ = ["HoloMotionPolicy"]
