"""Deterministic timeline of events/commands (tests, CI sim checks, demos).

    sources:
      script:
        kind: scripted
        role: human          # or policy
        steps:
          - {t: 0.0, events: [standup]}
          - {t: 3.5, events: [activate]}
          - {t: 5.0, locomotion: {mode: 2, movement: [1, 0, 0]}}
          - {t: 9.0, locomotion: {mode: 0}}
"""

from __future__ import annotations

from typing import Any

import numpy as np

from holodeploy.commands.source import SOURCE_REGISTRY, CommandSource, SourceOutput
from holodeploy.core.types import CommandFrame, LocomotionCommand, RobotState
from holodeploy.teleop.vr import vr_from_arrays


@SOURCE_REGISTRY.register("scripted")
class ScriptedSource(CommandSource):
    kind = "scripted"

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        super().__init__(name, cfg)
        self.role = cfg.get("role", "human")
        self.steps = sorted(cfg.get("steps", []), key=lambda s: float(s["t"]))
        self.t0: int | None = None
        self.i = 0
        self.frame = CommandFrame(source=name, mode=cfg.get("mode", "g1"),
                                  locomotion=LocomotionCommand())
        self.active = False
        self.engaged = False

    def poll(self, state: RobotState | None, now_ns: int) -> SourceOutput:
        if self.t0 is None:
            self.t0 = now_ns
        t = (now_ns - self.t0) * 1e-9
        events: list[str] = []
        while self.i < len(self.steps) and float(self.steps[self.i]["t"]) <= t + 1e-9:
            s = self.steps[self.i]
            self.i += 1
            events += list(s.get("events", []))
            if "locomotion" in s:
                lo = s["locomotion"]
                self.frame.locomotion = LocomotionCommand(
                    mode=int(lo.get("mode", 0)),
                    movement=tuple(lo.get("movement", (0.0, 0.0, 0.0))),
                    facing=tuple(lo.get("facing", (1.0, 0.0, 0.0))),
                    speed=float(lo.get("speed", -1.0)),
                    height=float(lo.get("height", -1.0)),
                )
                self.active = True
            if "velocity" in s:
                self.frame.velocity = np.asarray(s["velocity"], np.float32)
            if "vr_3point" in s:
                v = s["vr_3point"]
                self.frame.vr_3point = None if v is None else vr_from_arrays(v[:9], v[9:])
                self.frame.mode = "teleop" if v is not None else "g1"
                self.engaged = v is not None
            if "joint_reference" in s:
                jr = s["joint_reference"]
                self.frame.joint_reference = None if jr is None else np.asarray(jr, np.float32)
            if "mode" in s:
                self.frame.mode = s["mode"]
            if "active" in s:
                self.active = bool(s["active"])
        f = CommandFrame(**{**self.frame.__dict__, "events": {}, "extras": dict(self.frame.extras)})
        f.stamp_ns = now_ns
        return SourceOutput(frame=f, events=events, active=self.active, engaged=self.engaged)
