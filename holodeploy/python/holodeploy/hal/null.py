"""State-less HAL for dry runs of the full stack without a robot or simulator:
reports the robot standing still at the stand pose and swallows commands."""

from __future__ import annotations

import time

import numpy as np

from holodeploy.core.types import JointCommand, RobotState
from holodeploy.hal.base import HAL_REGISTRY, RobotInterface


@HAL_REGISTRY.register("null")
class NullHAL(RobotInterface):
    def __init__(self, spec, **_: object) -> None:
        super().__init__(spec)
        self.last: JointCommand | None = None

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def read_state(self) -> RobotState:
        n = self.spec.num_joints
        q = self.spec.stand_q if self.last is None or not np.any(self.last.kp) else self.last.q
        return RobotState(
            stamp_ns=time.monotonic_ns(), q=q.astype(np.float32), dq=np.zeros(n, np.float32),
            tau=np.zeros(n, np.float32), base_quat_wxyz=np.array([1, 0, 0, 0], np.float32),
            base_gyro=np.zeros(3, np.float32), base_acc=np.array([0, 0, 9.81], np.float32))

    def write_command(self, cmd: JointCommand) -> None:
        self.last = cmd
