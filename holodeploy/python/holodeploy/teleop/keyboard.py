"""Terminal keyboard source (sim / bench use). Terminals give no key-up events,
so motion keys are *latched* increments; space clears them.

    1 standup   2 activate   h hold   0 damp   x estop
    w/s fwd/back   a/d left/right   q/e turn   space stop   m cycle loco mode
    r episode toggle   g success   f failure   k discard
    t takeover toggle (DAgger)   i reinit heading
"""

from __future__ import annotations

import os
import select
import sys
import threading
from typing import Any

from holodeploy.commands.source import SOURCE_REGISTRY, CommandSource, SourceOutput
from holodeploy.core.types import CommandFrame, RobotState
from holodeploy.teleop.joystick import LocomotionMapper

EVENT_KEYS = {
    "1": "standup", "2": "activate", "h": "hold", "0": "damp", "x": "estop",
    "r": "episode_toggle", "g": "episode_success", "f": "episode_failure",
    "k": "episode_discard", "t": "takeover_toggle", "i": "reinit_heading",
}  # fmt: skip


@SOURCE_REGISTRY.register("keyboard")
class KeyboardSource(CommandSource):
    kind = "keyboard"
    role = "human"

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        super().__init__(name, cfg)
        self.mapper = LocomotionMapper(deadzone=0.0, **(cfg.get("mapper") or {}))
        self.step = float(cfg.get("step", 0.25))
        self.fwd = self.lat = self.turn = 0.0
        self.modes = [None, 0, 1, 2, 3]
        self.mode_i = 0
        self._events: list[str] = []
        self._lock = threading.Lock()
        self._running = False
        self._old = None

    def start(self) -> None:
        if not sys.stdin.isatty():
            return
        import termios
        import tty

        fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        self._running = True
        threading.Thread(target=self._loop, name="keyboard", daemon=True).start()

    def stop(self) -> None:
        self._running = False
        if self._old is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
            self._old = None

    def press(self, ch: str) -> None:
        with self._lock:
            if ch in EVENT_KEYS:
                self._events.append(EVENT_KEYS[ch])
            elif ch in "ws":
                self.fwd = max(-1.0, min(1.0, self.fwd + (self.step if ch == "w" else -self.step)))
            elif ch in "ad":
                self.lat = max(-1.0, min(1.0, self.lat + (self.step if ch == "d" else -self.step)))
            elif ch in "qe":
                self.turn = max(-1.0, min(1.0, self.turn + (self.step if ch == "e" else -self.step)))
            elif ch == " ":
                self.fwd = self.lat = self.turn = 0.0
            elif ch == "m":
                self.mode_i = (self.mode_i + 1) % len(self.modes)
                self.mapper.mode_override = self.modes[self.mode_i]

    def _loop(self) -> None:
        fd = sys.stdin.fileno()
        while self._running:
            r, _, _ = select.select([fd], [], [], 0.1)
            if r:
                ch = os.read(fd, 1).decode(errors="ignore")
                if ch:
                    self.press(ch)

    def poll(self, state: RobotState | None, now_ns: int) -> SourceOutput:
        with self._lock:
            events, self._events = self._events, []
            fwd, lat, turn = self.fwd, self.lat, self.turn
        if "activate" in events:
            self.mapper.reset()
        frame = CommandFrame(stamp_ns=now_ns, source=self.name, mode="g1")
        frame.locomotion = self.mapper.update(fwd, lat, turn)
        frame.velocity = self.mapper.velocity(fwd, lat, turn)
        return SourceOutput(frame=frame, events=events, active=bool(fwd or lat or turn))
