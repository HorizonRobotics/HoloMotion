"""Command sources: anything that produces ``CommandFrame``s and operator events.

Sources are polled once per control tick from the control thread and must never
block; network I/O lives in their own threads.

Operator events (strings) understood by the runtime:

* FSM:      ``standup`` ``activate`` ``hold`` ``damp`` ``estop`` ``zero_torque``
* episodes: ``episode_toggle`` ``episode_start`` ``episode_stop`` ``episode_success``
            ``episode_failure`` ``episode_discard``
* collection (holodeploy-collect via the robot stream only; the runtime's recorder ignores them):
            ``collect_toggle_success`` ``collect_discard``
* DAgger:   ``takeover`` ``handback`` ``takeover_toggle``
* misc:     ``reinit_heading``
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from holodeploy.core.registry import Registry
from holodeploy.core.types import CommandFrame, RobotState


@dataclass
class SourceOutput:
    frame: CommandFrame | None = None
    events: list[str] = field(default_factory=list)
    #: True when the source is producing fresh data (e.g. operator is streaming)
    active: bool = False
    #: True when the operator explicitly engages (e.g. VR 3-point streaming on)
    engaged: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class CommandSource(ABC):
    kind = "base"
    #: "human" sources are teleoperation; "policy" sources are learned/autonomous
    role = "human"

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        self.name = name
        self.cfg = cfg

    def start(self) -> None:  # noqa: B027
        pass

    def stop(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    def poll(self, state: RobotState | None, now_ns: int) -> SourceOutput: ...

    def publish_feedback(self, feedback: dict[str, Any]) -> None:  # noqa: B027
        """Receive controller/runtime feedback (e.g. to align VR calibration)."""

    def notify_fsm(self, mode: str) -> None:  # noqa: B027
        """Robot FSM entered ``mode`` (PASSIVE/DAMPING/STANDUP/HOLD/ACTIVE/ESTOP)."""

    def observe(self, obs: dict[str, Any]) -> None:  # noqa: B027
        """Receive the per-tick observation packet (policy sources)."""


SOURCE_REGISTRY: Registry[CommandSource] = Registry("command source")
SOURCE_REGISTRY.register_lazy("keyboard", "holodeploy.teleop.keyboard")
SOURCE_REGISTRY.register_lazy("remote", "holodeploy.teleop.remote")
SOURCE_REGISTRY.register_lazy("replay", "holodeploy.commands.replay")
SOURCE_REGISTRY.register_lazy("scripted", "holodeploy.commands.scripted")


def create_source(name: str, cfg: dict[str, Any]) -> CommandSource:
    return SOURCE_REGISTRY.create(cfg["kind"], name, cfg)
