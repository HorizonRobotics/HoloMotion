"""Model-free controller: PD hold of a fixed pose (or of an incoming joint reference).

Useful as a smoke-test controller, a harness for new robots and a fallback. It
does *not* balance a floating-base robot; use it suspended or in simulation with
``sim.fix_base: true``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from holodeploy.controllers.base import CONTROLLER_REGISTRY, Controller, ControllerInfo
from holodeploy.core.types import CommandFrame, JointCommand, RobotState
from holodeploy.robots.spec import RobotSpec


@CONTROLLER_REGISTRY.register("hold")
class HoldController(Controller):
    kind = "hold"

    def __init__(self, robot: RobotSpec, cfg: dict[str, Any]) -> None:
        super().__init__(robot, cfg)
        n = robot.num_joints
        self.q_hold = np.asarray(cfg.get("q", robot.stand_q), np.float32).reshape(n)
        self.kp = np.asarray(cfg.get("kp", robot.stand_kp), np.float32).reshape(n)
        self.kd = np.asarray(cfg.get("kd", robot.stand_kd), np.float32).reshape(n)
        self.follow_reference = bool(cfg.get("follow_reference", True))

    @property
    def info(self) -> ControllerInfo:
        return ControllerInfo(
            name=self.name,
            kind=self.kind,
            control_hz=float(self.cfg.get("control_hz", 50.0)),
            accepted_channels=[{"joint_reference"}, set()],
            default_q=self.q_hold,
            kp=self.kp,
            kd=self.kd,
        )

    def reset(self, state: RobotState) -> None:
        pass

    def step(self, state: RobotState, frame: CommandFrame) -> JointCommand:
        q = self.q_hold
        if self.follow_reference and frame.joint_reference is not None:
            q = np.asarray(frame.joint_reference, np.float32).reshape(-1, self.robot.num_joints)[0]
        return JointCommand(q=q.copy(), kp=self.kp, kd=self.kd)
