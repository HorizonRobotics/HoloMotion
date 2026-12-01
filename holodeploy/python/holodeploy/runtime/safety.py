"""Controller-independent safety supervisor.

State checks (-> ESTOP): stale proprioception, non-finite values, excessive tilt,
joint velocity above ``dq_max``. Command filter (always applied before the HAL):
finite check, joint-limit clamp, per-tick target step clamp, gain sanity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from holodeploy.core.types import JointCommand, RobotState
from holodeploy.robots.spec import RobotSpec


@dataclass
class SafetyReport:
    fault: str | None = None
    warnings: list[str] = field(default_factory=list)
    clamped_joints: int = 0


class SafetySupervisor:
    def __init__(self, robot: RobotSpec, overrides: dict | None = None) -> None:
        cfg = {**robot.safety, **(overrides or {})}
        self.robot = robot
        self.max_tilt = float(cfg.get("max_tilt_rad", 1.0))
        self.state_timeout = float(cfg.get("lowstate_timeout_s", 0.1))
        # step clamp off by default (same as the Rust runtime); number = on for all joints
        step = cfg.get("max_target_step_rad")
        self.max_step = float(step) if isinstance(step, (int, float)) and step > 0 else float("inf")
        margin = float(cfg.get("position_limit_margin", 0.0))
        self.q_lo = robot.q_min + margin
        self.q_hi = robot.q_max - margin
        self.dq_limit = robot.dq_max * float(cfg.get("dq_limit_scale", 1.5))
        self.max_kp = float(cfg.get("max_kp", 500.0))
        self.max_kd = float(cfg.get("max_kd", 50.0))
        self.check_tilt = bool(cfg.get("check_tilt", True))
        self._last_q: np.ndarray | None = None

    def reset(self) -> None:
        self._last_q = None

    def check_state(self, st: RobotState | None, now_ns: int, *, active: bool) -> SafetyReport:
        rep = SafetyReport()
        if st is None:
            rep.fault = "no robot state"
            return rep
        age = (now_ns - st.stamp_ns) * 1e-9
        if age > self.state_timeout:
            rep.fault = f"robot state stale ({age * 1e3:.0f} ms)"
            return rep
        for name in ("q", "dq", "base_quat_wxyz", "base_gyro"):
            if not np.all(np.isfinite(getattr(st, name))):
                rep.fault = f"non-finite {name}"
                return rep
        if active and self.check_tilt:
            from holodeploy.core.math3d import gravity_in_body

            g = gravity_in_body(st.base_quat_wxyz)
            tilt = float(np.arccos(np.clip(-g[2], -1.0, 1.0)))
            if tilt > self.max_tilt:
                rep.fault = f"tilt {np.degrees(tilt):.0f} deg > {np.degrees(self.max_tilt):.0f}"
                return rep
        if active:
            over = np.abs(st.dq) > self.dq_limit
            if np.any(over):
                j = int(np.argmax(np.abs(st.dq) / self.dq_limit))
                rep.fault = f"joint velocity {self.robot.joint_names[j]}={st.dq[j]:.1f} rad/s"
        return rep

    def filter_command(self, cmd: JointCommand, st: RobotState) -> tuple[JointCommand, SafetyReport]:
        rep = SafetyReport()
        if not (np.all(np.isfinite(cmd.q)) and np.all(np.isfinite(cmd.kp))
                and np.all(np.isfinite(cmd.kd))):  # fmt: skip
            rep.fault = "non-finite joint command"
            return JointCommand.damping(cmd.num_joints, self.robot.damping_kd), rep
        out = cmd.copy()
        ref = self._last_q if self._last_q is not None else st.q
        lo = np.maximum(self.q_lo, ref - self.max_step)
        hi = np.minimum(self.q_hi, ref + self.max_step)
        active = cmd.kp > 0
        q = np.where(active, np.clip(out.q, lo, hi), out.q)
        rep.clamped_joints = int(np.count_nonzero(np.abs(q - out.q) > 1e-6))
        out.q = q.astype(np.float32)
        out.kp = np.clip(out.kp, 0.0, self.max_kp)
        out.kd = np.clip(out.kd, 0.0, self.max_kd)
        self._last_q = np.where(active, out.q, st.q).astype(np.float32)
        return out, rep
