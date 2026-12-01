"""Replay the command stream of a recorded episode as a command source.

Useful to (a) re-run a demonstration on another controller model (A/B model
comparison with identical operator input), (b) regression-test a controller
upgrade in sim against real teleop logs.

    sources:
      replay:
        kind: replay
        episode: ~/holodeploy_data/episodes/20260928_101500_pick_123
        channel: human        # human | command | policy
        start_on: activate    # begin playback when the FSM is activated
        loop: false
"""

from __future__ import annotations

from typing import Any

import numpy as np

from holodeploy.commands.source import SOURCE_REGISTRY, CommandSource, SourceOutput
from holodeploy.core.codec import arrays_to_frame
from holodeploy.core.types import RobotState


@SOURCE_REGISTRY.register("replay")
class ReplaySource(CommandSource):
    kind = "replay"

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        super().__init__(name, cfg)
        from holodeploy.collection.recorder import load_episode

        self.role = cfg.get("role", "human")
        _, data = load_episode(cfg["episode"])
        prefix = str(cfg.get("channel", "human")) + "/"
        if not any(k.startswith(prefix) for k in data):
            prefix = "command/"
        fsm = data.get("fsm")
        keep = np.ones(len(data["t_ns"]), bool) if fsm is None else fsm.reshape(-1) == 4
        self.channels = {k[len(prefix):]: v[keep] for k, v in data.items() if k.startswith(prefix)}
        self.n = int(keep.sum())
        if self.n == 0:
            raise ValueError(f"{cfg['episode']}: no ACTIVE ticks to replay")
        self.loop = bool(cfg.get("loop", False))
        self.i = 0
        self.playing = cfg.get("start_on") is None

    def poll(self, state: RobotState | None, now_ns: int) -> SourceOutput:
        if not self.playing:
            return SourceOutput()
        if self.i >= self.n:
            if not self.loop:
                return SourceOutput(info={"replay": "done"})
            self.i = 0
        f = arrays_to_frame({k: v[self.i] for k, v in self.channels.items()}, source=self.name)
        f.stamp_ns = now_ns
        self.i += 1
        return SourceOutput(frame=f, active=True, engaged=f.vr_3point is not None,
                            info={"replay": f"{self.i}/{self.n}"})

    def notify_fsm(self, mode: str) -> None:
        if mode == "ACTIVE" and self.cfg.get("start_on") == "activate":
            self.playing = True
            self.i = 0
