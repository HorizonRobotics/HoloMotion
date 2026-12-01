"""Command arbitration between human teleoperation and a learned policy (DAgger).

Operating modes
---------------
``teleop``  the operator drives; the recorder produces demonstrations.
``policy``  the learned policy drives; the operator only supervises (FSM/e-stop).
``dagger``  the policy drives until the operator *takes over*; while intervening,
            the human command drives the robot and is recorded as the label,
            the policy keeps running in shadow so its proposal is recorded too.
            Handing back returns control to the policy (HG-DAgger style).

Takeover triggers (``takeover``): ``engaged`` (operator starts streaming VR
3-point / full-body -- in SONIC's manager a left-stick click toggles this),
``event`` (``takeover`` / ``handback`` / ``takeover_toggle`` events, e.g. the R1
button on the Unitree remote) or ``both``.

Switches are cross-faded over ``blend_s`` seconds for continuous channels
(VR 3-point poses, joint references, velocities); discrete channels switch
immediately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from holodeploy.commands.source import CommandSource, SourceOutput
from holodeploy.core.math3d import slerp
from holodeploy.core.types import CommandFrame, LocomotionCommand, Pose

ACTOR_NONE, ACTOR_HUMAN, ACTOR_POLICY = "none", "human", "policy"


@dataclass
class Decision:
    frame: CommandFrame
    actor: str
    intervention: bool
    human: CommandFrame | None
    policy: CommandFrame | None
    events: list[str] = field(default_factory=list)
    blend_alpha: float = 1.0
    policy_available: bool = False
    info: dict[str, Any] = field(default_factory=dict)


def _lerp_pose(a: Pose, b: Pose, w: float) -> Pose:
    pos = (1 - w) * np.asarray(a.pos, np.float64) + w * np.asarray(b.pos, np.float64)
    return Pose(pos.astype(np.float32), slerp(a.quat_wxyz, b.quat_wxyz, w).astype(np.float32))


def blend_frames(a: CommandFrame, b: CommandFrame, w: float) -> CommandFrame:
    """Blend continuous channels of ``a`` (w=0) into ``b`` (w=1); discrete from ``b``."""
    if w >= 1.0:
        return b
    out = CommandFrame(**{**b.__dict__, "events": dict(b.events), "extras": dict(b.extras)})
    if a.vr_3point is not None and b.vr_3point is not None:
        out.vr_3point = {k: _lerp_pose(a.vr_3point[k], b.vr_3point[k], w) for k in b.vr_3point}
    if a.velocity is not None and b.velocity is not None:
        out.velocity = ((1 - w) * a.velocity + w * b.velocity).astype(np.float32)
    for name in ("joint_reference", "upper_body_position"):
        va = getattr(a, name, None) if name == "joint_reference" else a.extras.get(name)
        vb = getattr(b, name, None) if name == "joint_reference" else b.extras.get(name)
        if va is not None and vb is not None and np.shape(va) == np.shape(vb):
            v = (1 - w) * np.asarray(va) + w * np.asarray(vb)
            if name == "joint_reference":
                out.joint_reference = v.astype(np.float32)
            else:
                out.extras[name] = v
    return out


class CommandArbiter:
    def __init__(self, cfg: dict[str, Any], sources: dict[str, CommandSource]) -> None:
        self.mode = str(cfg.get("mode", "teleop"))
        if self.mode not in ("teleop", "policy", "dagger"):
            raise ValueError(f"arbiter.mode must be teleop|policy|dagger, got {self.mode}")
        self.sources = sources
        self.human_names = [n for n, s in sources.items() if s.role == "human"]
        order = cfg.get("human_priority")
        if order:
            self.human_names = [n for n in order if n in sources] + [
                n for n in self.human_names if n not in order
            ]
        policy = [n for n, s in sources.items() if s.role == "policy"]
        self.policy_name = cfg.get("policy_source") or (policy[0] if policy else None)
        if self.mode != "teleop" and self.policy_name is None:
            raise ValueError(f"arbiter.mode={self.mode} needs a policy source")
        self.takeover = str(cfg.get("takeover", "both"))
        self.blend_s = float(cfg.get("blend_s", 0.5))
        self.intervening = False
        self.actor = ACTOR_NONE
        self._prev_engaged = False
        self._last_out: CommandFrame | None = None
        self._blend_from: CommandFrame | None = None
        self._blend_t0 = 0
        self._last_human: CommandFrame | None = None

    def reset(self) -> None:
        self.intervening = False
        self.actor = ACTOR_NONE
        self._blend_from = None
        self._last_out = None

    def _human(self, outs: dict[str, SourceOutput]) -> tuple[CommandFrame | None, bool]:
        engaged = False
        chosen = None
        for n in self.human_names:
            o = outs.get(n)
            if o is None or o.frame is None:
                continue
            engaged |= o.engaged
            if chosen is None and (o.active or o.engaged):
                chosen = o.frame
        if chosen is None:
            for n in self.human_names:
                o = outs.get(n)
                if o is not None and o.frame is not None:
                    chosen = o.frame
                    break
        return chosen, engaged

    def decide(self, outs: dict[str, SourceOutput], now_ns: int) -> Decision:
        events = [e for o in outs.values() for e in o.events]
        human, engaged = self._human(outs)
        pol_out = outs.get(self.policy_name) if self.policy_name else None
        policy = pol_out.frame if pol_out is not None and pol_out.active else None
        policy_ok = policy is not None

        # --- intervention state machine (dagger)
        if self.mode == "dagger":
            use_eng = self.takeover in ("engaged", "both")
            use_ev = self.takeover in ("event", "both")
            if use_eng and engaged and not self._prev_engaged:
                self.intervening = True
            if use_eng and not engaged and self._prev_engaged:
                self.intervening = False
            if use_ev:
                for e in events:
                    if e == "takeover":
                        self.intervening = True
                    elif e == "handback":
                        self.intervening = False
                    elif e == "takeover_toggle":
                        self.intervening = not self.intervening
        self._prev_engaged = engaged

        if self.mode == "teleop":
            actor = ACTOR_HUMAN
        elif self.mode == "policy":
            actor = ACTOR_POLICY if policy_ok else ACTOR_NONE
        else:
            actor = ACTOR_HUMAN if (self.intervening or not policy_ok) else ACTOR_POLICY

        if actor == ACTOR_HUMAN:
            target = human
        elif actor == ACTOR_POLICY:
            target = policy
        else:
            target = None
        if target is None:  # safe idle: stand still, keep last upper-body targets
            target = CommandFrame(source="arbiter", mode="g1", locomotion=LocomotionCommand())
            if self._last_out is not None and self._last_out.vr_3point is not None:
                target.vr_3point = self._last_out.vr_3point
                target.mode = "teleop"

        if actor != self.actor and self._last_out is not None and self.blend_s > 0:
            self._blend_from = self._last_out
            self._blend_t0 = now_ns
        self.actor = actor
        alpha = 1.0
        out = target
        if self._blend_from is not None:
            alpha = (now_ns - self._blend_t0) * 1e-9 / self.blend_s
            if alpha >= 1.0:
                self._blend_from = None
                alpha = 1.0
            else:
                out = blend_frames(self._blend_from, target, alpha)
        self._last_out = out
        return Decision(
            frame=out,
            actor=actor,
            intervention=self.mode == "dagger" and actor == ACTOR_HUMAN and policy_ok,
            human=human,
            policy=policy,
            events=events,
            blend_alpha=alpha,
            policy_available=policy_ok,
            info={n: o.info for n, o in outs.items() if o.info},
        )
