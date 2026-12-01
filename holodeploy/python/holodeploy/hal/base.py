"""Hardware abstraction layer (HAL).

A HAL turns a transport (DDS, simulator, replay log) into ``RobotState`` samples and
accepts ``JointCommand`` targets. Everything above the HAL is transport agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from holodeploy.core.registry import Registry
from holodeploy.core.types import JointCommand, RobotState
from holodeploy.robots.spec import RobotSpec


class RobotInterface(ABC):
    #: True when ``step()`` advances time (simulation lockstep). Real robots run freely.
    lockstep: bool = False

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec

    @abstractmethod
    def start(self) -> None:
        """Open the transport. Must not actuate the robot."""

    @abstractmethod
    def stop(self) -> None:
        """Close the transport; real robots should be left in damping/zero torque."""

    @abstractmethod
    def read_state(self) -> RobotState | None:
        """Latest state, or None before the first sample arrived."""

    @abstractmethod
    def write_command(self, cmd: JointCommand) -> None:
        """Latch a new PD target. Real HALs re-send it at ``transport.command_hz``."""

    def notify_mode(self, mode: str) -> None:  # noqa: B027 - optional hook
        """FSM mode changed (sim uses it to release its virtual gantry on ACTIVE)."""

    def step(self, dt: float) -> None:  # noqa: B027 - optional hook
        """Advance simulated time by ``dt`` (lockstep HALs only)."""

    def wait_for_state(self, timeout_s: float = 5.0) -> RobotState:
        import time

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = self.read_state()
            if st is not None:
                return st
            if self.lockstep:
                self.step(0.0)
            time.sleep(0.005)
        raise TimeoutError(f"no robot state within {timeout_s}s")


HAL_REGISTRY: Registry[RobotInterface] = Registry("hal")
HAL_REGISTRY.register_lazy("mujoco", "holodeploy.hal.mujoco_sim")
HAL_REGISTRY.register_lazy("unitree_hg", "holodeploy.hal.unitree_hg")
HAL_REGISTRY.register_lazy("null", "holodeploy.hal.null")


def create_hal(kind: str, spec: RobotSpec, **kwargs) -> RobotInterface:
    return HAL_REGISTRY.create(kind, spec, **kwargs)
