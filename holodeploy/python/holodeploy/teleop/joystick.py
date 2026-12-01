"""Map stick axes to planner locomotion commands (SONIC semantics) or velocities."""

from __future__ import annotations

import math

import numpy as np

from holodeploy.core.types import LocomotionCommand


class LocomotionMapper:
    """Integrates yaw from the turn axis and emits planner commands.

    Movement/facing are expressed in the planner world (zero yaw when the
    controller was activated), exactly like SONIC's ``YawAccumulator``.
    """

    def __init__(self, dt: float = 0.02, max_speed: float = 1.5, yaw_rate: float = 1.2,
                 deadzone: float = 0.1, slow_walk_below: float = 0.8) -> None:
        self.dt = dt
        self.max_speed = max_speed
        self.yaw_rate = yaw_rate
        self.deadzone = deadzone
        self.slow_walk_below = slow_walk_below
        self.yaw = 0.0
        self.mode_override: int | None = None
        self.height = -1.0

    def reset(self) -> None:
        self.yaw = 0.0

    def _dz(self, v: float) -> float:
        return 0.0 if abs(v) < self.deadzone else (v - math.copysign(self.deadzone, v)) / (
            1 - self.deadzone
        )

    def update(self, forward: float, lateral: float, turn: float) -> LocomotionCommand:
        fwd, lat, trn = self._dz(forward), self._dz(lateral), self._dz(turn)
        self.yaw -= trn * self.yaw_rate * self.dt  # stick right = turn right
        facing = (math.cos(self.yaw), math.sin(self.yaw), 0.0)
        mag = min(1.0, math.hypot(fwd, lat))
        if mag < 1e-3:
            mode = 0 if self.mode_override is None else self.mode_override
            return LocomotionCommand(mode=mode, facing=facing, speed=0.0 if mode == 0 else -1.0,
                                     height=self.height)
        local = np.array([fwd, -lat]) / max(mag, 1e-6)  # stick right = move right (-y)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        move = (c * local[0] - s * local[1], s * local[0] + c * local[1], 0.0)
        speed = mag * self.max_speed
        mode = self.mode_override
        if mode is None:
            mode = 1 if speed < self.slow_walk_below else 2
        return LocomotionCommand(mode=mode, movement=move, facing=facing, speed=speed,
                                 height=self.height)

    def velocity(self, forward: float, lateral: float, turn: float) -> np.ndarray:
        return np.array(
            [self._dz(forward) * self.max_speed, -self._dz(lateral) * 0.5,
             -self._dz(turn) * self.yaw_rate], dtype=np.float32)  # fmt: skip
