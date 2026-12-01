"""Low-level whole-body controller interface.

A controller is the swappable "cerebellum": it maps proprioception plus a
high-level ``CommandFrame`` to joint PD targets at ``control_hz``. Concrete
controllers (SONIC, HoloMotion-style trackers, velocity policies, ...) register
under a name and are selected by ``controller.kind`` in the profile.

Lifecycle, driven by the runtime FSM::

    ctrl = create_controller(kind, robot_spec, cfg)
    ctrl.load()                       # load weights, warm up (no robot access)
    ctrl.reset(state)                 # on entry to ACTIVE
    cmd = ctrl.step(state, frame)     # every control tick while ACTIVE
    ctrl.close()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from holodeploy.core.registry import Registry
from holodeploy.core.types import CommandFrame, JointCommand, RobotState
from holodeploy.robots.spec import RobotSpec


@dataclass
class ControllerInfo:
    """Static description reported to the runtime, recorder and DAgger clients."""

    name: str
    kind: str
    control_hz: float
    #: channels this controller can consume; the first satisfied group is used
    accepted_channels: list[set[str]] = field(default_factory=list)
    #: robot joint order default pose the controller expects to start from
    default_q: np.ndarray | None = None
    kp: np.ndarray | None = None
    kd: np.ndarray | None = None
    model_files: dict[str, str] = field(default_factory=dict)
    model_sha256: dict[str, str] = field(default_factory=dict)
    compatible_robots: list[str] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)


class Controller(ABC):
    kind: str = "base"

    def __init__(self, robot: RobotSpec, cfg: dict[str, Any]) -> None:
        self.robot = robot
        self.cfg = cfg
        self.name = str(cfg.get("name", self.kind))
        compat = cfg.get("compatible_robots")
        if compat and robot.name not in compat and robot.family not in compat:
            raise ValueError(
                f"controller '{self.name}' is not declared compatible with robot "
                f"'{robot.name}' (compatible: {compat})"
            )

    @property
    @abstractmethod
    def info(self) -> ControllerInfo: ...

    def load(self) -> None:  # noqa: B027
        """Load weights and warm up. Must not talk to the robot."""

    @abstractmethod
    def reset(self, state: RobotState) -> None:
        """Called once when the controller takes over the robot."""

    @abstractmethod
    def step(self, state: RobotState, frame: CommandFrame) -> JointCommand:
        """Compute the joint command for this tick."""

    def prepare(self, state: RobotState) -> None:  # noqa: B027
        """Called every tick while the robot waits in HOLD. Must not block: use it to
        precompute expensive activation work so ``reset()`` fits in one period."""

    def telemetry(self) -> dict[str, np.ndarray | float | int | str]:
        """Per-tick internals worth recording (tokens, encoder mode, ...)."""
        return {}

    def feedback(self) -> dict[str, Any]:
        """State published back to teleop front-ends (e.g. SONIC g1_debug)."""
        return {}

    def close(self) -> None:  # noqa: B027
        pass


CONTROLLER_REGISTRY: Registry[Controller] = Registry("controller")
CONTROLLER_REGISTRY.register_lazy("onnx_tracker", "holodeploy.controllers.onnx_tracker")
CONTROLLER_REGISTRY.register_lazy("hold", "holodeploy.controllers.hold")


def create_controller(robot: RobotSpec, cfg: dict[str, Any]) -> Controller:
    return CONTROLLER_REGISTRY.create(cfg["kind"], robot, cfg)
