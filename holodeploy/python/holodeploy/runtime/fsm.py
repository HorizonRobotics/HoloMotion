"""Robot-level state machine (independent of the controller model).

::

    PASSIVE --standup--> STANDUP --(done)--> HOLD --activate--> ACTIVE
       ^                    |                  ^                   |
       |                  damp                 +-- hold (restand) -+
       |                    v                                      |
       +--(after estop_damping_s)-- ESTOP <--estop / safety fault--+
                                    DAMPING <--damp (from any state)

* PASSIVE: nothing is commanded (real robot: no LowCmd is published at all).
* DAMPING: kp=0, kd=damping_kd. Safe to catch/hang the robot.
* STANDUP: interpolate from the measured pose to the controller's default pose
  with the robot's stand gains over ``stand_duration_s``.
* HOLD:    PD on the controller default pose, waiting for ``activate``.
* ACTIVE:  the controller drives. Entry requires the pose to be close to the
  controller default (``activate_max_error_rad``) so the policy starts in
  distribution.
* ESTOP:   damping for ``estop_damping_s``, then PASSIVE. Latched: requires
  ``damp`` or ``standup`` after the timer to leave.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


class Mode(enum.IntEnum):
    PASSIVE = 0
    DAMPING = 1
    STANDUP = 2
    HOLD = 3
    ACTIVE = 4
    ESTOP = 5


@dataclass
class Transition:
    src: Mode
    dst: Mode
    reason: str


class RobotFSM:
    def __init__(self, *, stand_duration_s: float, estop_damping_s: float) -> None:
        self.mode = Mode.PASSIVE
        self.t_enter = 0.0
        self.stand_duration_s = stand_duration_s
        self.estop_damping_s = estop_damping_s
        self.history: list[Transition] = []

    def _go(self, dst: Mode, now: float, reason: str) -> Transition | None:
        if dst == self.mode:
            return None
        tr = Transition(self.mode, dst, reason)
        self.mode = dst
        self.t_enter = now
        self.history.append(tr)
        return tr

    def elapsed(self, now: float) -> float:
        return now - self.t_enter

    def fault(self, now: float, reason: str) -> Transition | None:
        if self.mode in (Mode.ESTOP, Mode.PASSIVE):
            return None
        return self._go(Mode.ESTOP, now, f"fault: {reason}")

    def handle(self, event: str, now: float, *, can_activate: bool = True,
               activate_block_reason: str = "") -> Transition | None:
        m = self.mode
        if event == "estop":
            return self._go(Mode.ESTOP, now, "estop") if m != Mode.PASSIVE else None
        if event == "damp":
            if m == Mode.ESTOP and self.elapsed(now) < self.estop_damping_s:
                return None
            return self._go(Mode.DAMPING, now, "damp")
        if event == "zero_torque":
            return self._go(Mode.PASSIVE, now, "zero_torque")
        if event == "standup" and m in (Mode.PASSIVE, Mode.DAMPING):
            return self._go(Mode.STANDUP, now, "standup")
        if event == "activate" and m == Mode.HOLD:
            if not can_activate:
                self.history.append(Transition(m, m, f"activate refused: {activate_block_reason}"))
                return None
            return self._go(Mode.ACTIVE, now, "activate")
        if event == "hold" and m == Mode.ACTIVE:
            # re-stand: interpolate back to the default pose instead of a PD jump
            return self._go(Mode.STANDUP, now, "hold")
        return None

    def tick(self, now: float) -> Transition | None:
        if self.mode == Mode.STANDUP and self.elapsed(now) >= self.stand_duration_s:
            return self._go(Mode.HOLD, now, "standup complete")
        if self.mode == Mode.ESTOP and self.elapsed(now) >= self.estop_damping_s:
            return self._go(Mode.PASSIVE, now, "estop damping complete")
        return None
