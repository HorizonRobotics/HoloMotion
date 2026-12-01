"""Unitree wireless remote (from LowState) -> operator events and locomotion.

The HAL decodes the 40-byte ``wireless_remote`` blob into ``RemoteState``; this
source maps *rising edges* of button combos to events. Default mapping follows
the HoloMotion deployment muscle memory::

    start        -> standup        A       -> activate
    L1           -> damp           select  -> estop
    L2+R2        -> estop          R1      -> takeover_toggle (DAgger)
    F1           -> episode_toggle Y       -> reinit_heading
"""

from __future__ import annotations

from typing import Any

from holodeploy.commands.source import SOURCE_REGISTRY, CommandSource, SourceOutput
from holodeploy.core.types import CommandFrame, RemoteState, RobotState
from holodeploy.teleop.joystick import LocomotionMapper

BUTTONS = ("R1", "L1", "start", "select", "R2", "L2", "F1", "F2",
           "A", "B", "X", "Y", "up", "right", "down", "left")  # fmt: skip

DEFAULT_BINDINGS = {
    "start": "standup",
    "A": "activate",
    "L1": "damp",
    "select": "estop",
    "L2+R2": "estop",
    "R1": "takeover_toggle",
    "F1": "episode_toggle",
    "Y": "reinit_heading",
}


def decode_wireless_remote(raw: bytes | list[int]) -> RemoteState:
    """Decode Unitree ``wireless_remote`` (uint8[40])."""
    import struct

    b = bytes(bytearray(raw))
    if len(b) < 24:
        return RemoteState()
    keys = struct.unpack_from("<H", b, 2)[0]
    lx, rx, ry, _l2, ly = struct.unpack_from("<5f", b, 4)
    pressed = frozenset(n for i, n in enumerate(BUTTONS) if keys & (1 << i))
    return RemoteState(buttons=pressed, lx=lx, ly=ly, rx=rx, ry=ry)


class ComboEdges:
    def __init__(self, bindings: dict[str, str]) -> None:
        # longer combos first so "L2+R2" wins over a single-button binding
        self.bindings = sorted(
            ((tuple(k.split("+")), v) for k, v in bindings.items()), key=lambda kv: -len(kv[0])
        )
        self.prev: set[tuple[str, ...]] = set()

    def update(self, buttons: frozenset[str]) -> list[str]:
        now = {combo for combo, _ in self.bindings if all(b in buttons for b in combo)}
        events = []
        consumed: set[str] = set()
        for combo, ev in self.bindings:
            if combo in now and combo not in self.prev and not (set(combo) & consumed):
                events.append(ev)
                consumed |= set(combo)
        self.prev = now
        return events


@SOURCE_REGISTRY.register("remote")
class RemoteSource(CommandSource):
    kind = "remote"
    role = "human"

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        super().__init__(name, cfg)
        self.edges = ComboEdges(dict(cfg.get("bindings") or DEFAULT_BINDINGS))
        self.locomotion = bool(cfg.get("locomotion", True))
        self.mapper = LocomotionMapper(**(cfg.get("mapper") or {}))

    def poll(self, state: RobotState | None, now_ns: int) -> SourceOutput:
        if state is None:
            return SourceOutput()
        r = state.remote
        events = self.edges.update(r.buttons)
        if "activate" in events:
            self.mapper.reset()
        frame = None
        if self.locomotion:
            frame = CommandFrame(stamp_ns=now_ns, source=self.name, mode="g1")
            frame.locomotion = self.mapper.update(r.ly, r.lx, r.rx)
            frame.velocity = self.mapper.velocity(r.ly, r.lx, r.rx)
        moving = abs(r.ly) + abs(r.lx) + abs(r.rx) > 0.1
        return SourceOutput(frame=frame, events=events, active=moving)
