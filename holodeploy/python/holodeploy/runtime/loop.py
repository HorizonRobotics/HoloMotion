"""The control loop: HAL <-> safety <-> FSM <-> controller, with command sources,
DAgger arbitration and recording. One tick = one controller step."""

from __future__ import annotations

import queue
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from holodeploy.collection.recorder import EpisodeRecorder
from holodeploy.commands.arbiter import ACTOR_HUMAN, ACTOR_POLICY, CommandArbiter, Decision
from holodeploy.commands.source import CommandSource, SourceOutput
from holodeploy.controllers.base import Controller
from holodeploy.core.codec import frame_to_arrays, state_to_arrays
from holodeploy.core.types import JointCommand, RobotState
from holodeploy.hal.base import RobotInterface
from holodeploy.robots.spec import RobotSpec
from holodeploy.runtime.fsm import Mode, RobotFSM, Transition
from holodeploy.runtime.safety import SafetySupervisor

FSM_EVENTS = {"standup", "activate", "hold", "damp", "estop", "zero_torque"}
EPISODE_EVENTS = {"episode_toggle", "episode_start", "episode_stop", "episode_success",
                  "episode_failure", "episode_discard"}  # fmt: skip
ACTOR_CODE = {"none": 0, ACTOR_HUMAN: 1, ACTOR_POLICY: 2}


@dataclass
class LoopStats:
    ticks: int = 0
    overruns: int = 0
    max_step_ms: float = 0.0
    mean_step_ms: float = 0.0
    last_fault: str | None = None
    transitions: list[str] = field(default_factory=list)


class ControlLoop:
    def __init__(
        self,
        robot: RobotSpec,
        hal: RobotInterface,
        controller: Controller,
        sources: dict[str, CommandSource],
        arbiter: CommandArbiter,
        *,
        recorder: EpisodeRecorder | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        cfg = cfg or {}
        self.robot = robot
        self.hal = hal
        self.controller = controller
        self.sources = sources
        self.arbiter = arbiter
        self.recorder = recorder
        self.control_hz = float(cfg.get("control_hz", controller.info.control_hz))
        self.dt = 1.0 / self.control_hz
        self.activate_max_error = float(cfg.get("activate_max_error_rad", 0.5))
        self.record_outside_active = bool(cfg.get("record_outside_active", True))
        self.auto_record = bool(cfg.get("auto_record_on_activate", False))
        self._auto_episode = False  # running episode was started by auto_record
        self.verbose = bool(cfg.get("verbose", True))
        self.fsm = RobotFSM(
            stand_duration_s=float(robot.safety.get("stand_duration_s", 3.0)),
            estop_damping_s=float(robot.safety.get("estop_damping_s", 2.0)),
        )
        self.safety = SafetySupervisor(robot, cfg.get("safety"))
        info = controller.info
        self.target_q = (info.default_q if info.default_q is not None else robot.stand_q).astype(
            np.float32
        )
        self.stand_kp = robot.stand_kp
        self.stand_kd = robot.stand_kd
        self._stand_from: np.ndarray | None = None
        self._events: queue.Queue[tuple[str, dict]] = queue.Queue()
        self.stats = LoopStats()
        self.last_decision: Decision | None = None
        self.last_state: RobotState | None = None
        self.last_cmd: JointCommand | None = None
        self._t_sim_ns = 0
        self._stop = False

    # ------------------------------------------------------------------ external API
    def post_event(self, name: str, **payload: Any) -> None:
        """Thread-safe event injection (HTTP server, CLI, tests)."""
        self._events.put((name, payload))

    def request_stop(self) -> None:
        self._stop = True

    def status(self) -> dict[str, Any]:
        d = self.last_decision
        rec = self.recorder
        return {
            "fsm": self.fsm.mode.name,
            "actor": d.actor if d else "none",
            "intervention": bool(d.intervention) if d else False,
            "arbiter_mode": self.arbiter.mode,
            "policy_available": bool(d.policy_available) if d else False,
            "recording": bool(rec and rec.recording),
            "episode": rec.episode.meta.episode_id if rec and rec.episode else None,
            "episode_ticks": rec.episode.meta.num_ticks if rec and rec.episode else 0,
            "last_episode": rec.last_finished.episode_id if rec and rec.last_finished else None,
            "controller": self.controller.name,
            "ticks": self.stats.ticks,
            "overruns": self.stats.overruns,
            "max_step_ms": round(self.stats.max_step_ms, 2),
            "last_fault": self.stats.last_fault,
            "sources": d.info if d else {},
        }

    # ------------------------------------------------------------------ helpers
    def _now_ns(self) -> int:
        if self.hal.lockstep:
            return self._t_sim_ns
        return time.monotonic_ns()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[holodeploy] {msg}", flush=True)

    def _on_transition(self, tr: Transition | None, st: RobotState | None) -> None:
        if tr is None:
            return
        msg = f"{tr.src.name} -> {tr.dst.name} ({tr.reason})"
        self.stats.transitions.append(msg)
        self._log(msg)
        self.hal.notify_mode(tr.dst.name)
        for src in self.sources.values():
            src.notify_fsm(tr.dst.name)
        if self.recorder is not None:
            self.recorder.log_event("fsm", src=tr.src.name, dst=tr.dst.name, reason=tr.reason)
        if tr.dst == Mode.STANDUP and st is not None:
            self._stand_from = st.q.astype(np.float32).copy()
        if tr.dst == Mode.ACTIVE and st is not None:
            self.controller.reset(st)
            self.arbiter.reset()
            for src in self.sources.values():
                if hasattr(src, "request_reset"):
                    src.request_reset()
            self.safety.reset()
            if self.auto_record and self.recorder is not None and not self.recorder.recording:
                self._episode_event("episode_start", {})
                self._auto_episode = self.recorder.recording
        # auto-started episodes also end on ACTIVE -> STANDUP/HOLD (one per activation)
        idle = tr.dst in (Mode.ESTOP, Mode.DAMPING, Mode.PASSIVE)
        if tr.src == Mode.ACTIVE and tr.dst != Mode.ACTIVE and (idle or self._auto_episode):
            if self.recorder is not None and self.recorder.recording:
                self.recorder.stop(outcome="failure" if tr.dst == Mode.ESTOP else None)
                self._auto_episode = False
                self._log("episode stopped (left ACTIVE)")

    def _can_activate(self, st: RobotState) -> tuple[bool, str]:
        err = np.abs(st.q - self.target_q)
        legs = err[: min(12, err.size)]
        if float(legs.max()) > self.activate_max_error:
            j = int(np.argmax(legs))
            return False, f"{self.robot.joint_names[j]} off default by {legs[j]:.2f} rad"
        return True, ""

    def _episode_event(self, ev: str, payload: dict) -> None:
        rec = self.recorder
        if rec is None:
            return
        if ev == "episode_toggle":
            ev = "episode_stop" if rec.recording else "episode_start"
        if ev == "episode_start" and not rec.recording:
            eid = rec.start(mode=self.arbiter.mode, **payload)
            self._log(f"episode started: {eid}")
        elif ev in ("episode_stop", "episode_success", "episode_failure", "episode_discard"):
            outcome = {"episode_success": "success", "episode_failure": "failure",
                       "episode_discard": "discarded"}.get(ev, payload.get("outcome"))  # fmt: skip
            if rec.recording:
                meta = rec.stop(outcome=outcome)
                self._auto_episode = False
                self._log(f"episode stopped: {meta.episode_id} outcome={outcome}")
            elif outcome is not None:
                rec.label_last(outcome)
                self._log(f"labelled last episode: {outcome}")

    # ------------------------------------------------------------------ tick
    def tick(self) -> None:
        t_start = time.perf_counter()
        now_ns = self._now_ns()
        now = now_ns * 1e-9
        st = self.hal.read_state()
        self.last_state = st

        outs: dict[str, SourceOutput] = {}
        for name, src in self.sources.items():
            try:
                outs[name] = src.poll(st, now_ns)
            except Exception as exc:  # noqa: BLE001 - a broken source must not kill control
                outs[name] = SourceOutput()
                self._log(f"source {name} failed: {exc}")
        decision = self.arbiter.decide(outs, now_ns)
        self.last_decision = decision
        events = list(decision.events)
        while True:
            try:
                ev, payload = self._events.get_nowait()
            except queue.Empty:
                break
            events.append(ev)
            if ev in EPISODE_EVENTS:
                self._episode_event(ev, payload)
                events.pop()
        for ev in events:
            if ev in FSM_EVENTS:
                ok, why = self._can_activate(st) if (ev == "activate" and st is not None) else (True, "")
                tr = self.fsm.handle(ev, now, can_activate=ok, activate_block_reason=why)
                if ev == "activate" and not ok and self.fsm.mode == Mode.HOLD:
                    self._log(f"activate refused: {why}")
                self._on_transition(tr, st)
            elif ev in EPISODE_EVENTS:
                self._episode_event(ev, {})
            elif ev == "reinit_heading":
                decision.frame.events["reinit_heading"] = True
            if self.recorder is not None and ev not in ("reinit_heading",):
                self.recorder.log_event("operator", event=ev)

        rep = self.safety.check_state(st, now_ns, active=self.fsm.mode == Mode.ACTIVE)
        if rep.fault and self.fsm.mode not in (Mode.PASSIVE,):
            self.stats.last_fault = rep.fault
            self._on_transition(self.fsm.fault(now, rep.fault), st)
        self._on_transition(self.fsm.tick(now), st)

        cmd = self._command(st, decision, now)
        if cmd is not None and st is not None:
            cmd, frep = self.safety.filter_command(cmd, st)
            if frep.fault:
                self.stats.last_fault = frep.fault
                self._on_transition(self.fsm.fault(now, frep.fault), st)
            cmd.stamp_ns = now_ns
            self.hal.write_command(cmd)
        elif self.hal.lockstep:
            self.hal.write_command(JointCommand.zero_torque(self.robot.num_joints))
        self.last_cmd = cmd

        fb = self.controller.feedback() if self.fsm.mode == Mode.ACTIVE else self._idle_feedback(st)
        for src in self.sources.values():
            src.publish_feedback(fb)
        if st is not None:
            self._policy_observe(st, decision, now_ns)
            self._record(st, decision, cmd, rep.clamped_joints if cmd is not None else 0, now_ns)

        if self.hal.lockstep:
            self.hal.step(self.dt)
            self._t_sim_ns += int(round(self.dt * 1e9))
        ms = (time.perf_counter() - t_start) * 1e3
        s = self.stats
        s.ticks += 1
        s.max_step_ms = max(s.max_step_ms, ms)
        s.mean_step_ms += (ms - s.mean_step_ms) / min(s.ticks, 500)

    def _idle_feedback(self, st: RobotState | None) -> dict[str, Any]:
        if st is None:
            return {}
        return {"body_q_measured": st.q.astype(float).tolist()}

    def _command(self, st: RobotState | None, d: Decision, now: float) -> JointCommand | None:
        m = self.fsm.mode
        n = self.robot.num_joints
        if st is None or m == Mode.PASSIVE:
            return None
        if m in (Mode.DAMPING, Mode.ESTOP):
            return JointCommand.damping(n, self.robot.damping_kd, q=st.q)
        if m == Mode.STANDUP:
            q0 = self._stand_from if self._stand_from is not None else st.q
            a = min(1.0, self.fsm.elapsed(now) / max(self.fsm.stand_duration_s, 1e-3))
            a = a * a * (3 - 2 * a)  # smoothstep
            return JointCommand(q=(1 - a) * q0 + a * self.target_q, kp=self.stand_kp,
                                kd=self.stand_kd)
        if m == Mode.HOLD:
            try:  # background precompute of activation work (non-blocking)
                self.controller.prepare(st)
            except Exception as exc:  # noqa: BLE001 - never break the HOLD command
                self._log(f"controller prepare() failed (ignored): {exc}")
            return JointCommand(q=self.target_q.copy(), kp=self.stand_kp, kd=self.stand_kd)
        # ACTIVE
        try:
            return self.controller.step(st, d.frame)
        except Exception as exc:  # noqa: BLE001
            self.stats.last_fault = f"controller: {exc}"
            self._log(traceback.format_exc())
            self._on_transition(self.fsm.fault(now, f"controller exception: {exc}"), st)
            return JointCommand.damping(n, self.robot.damping_kd, q=st.q)

    def _policy_observe(self, st: RobotState, d: Decision, now_ns: int) -> None:
        pkt = None
        for src in self.sources.values():
            if src.role != "policy":
                continue
            if pkt is None:
                pkt = {
                    "stamp_ns": now_ns,
                    "state": state_to_arrays(st),
                    "command": frame_to_arrays(d.frame),
                    "actor": d.actor,
                    "fsm": self.fsm.mode.name,
                }
            src.observe(pkt)

    def _record(self, st: RobotState, d: Decision, cmd: JointCommand | None, clamped: int,
                now_ns: int) -> None:
        rec = self.recorder
        if rec is None or not rec.recording:
            return
        if not self.record_outside_active and self.fsm.mode != Mode.ACTIVE:
            return
        n = self.robot.num_joints
        tick: dict[str, Any] = {
            "t_ns": np.asarray(now_ns, np.int64),
            "wall_ns": np.asarray(time.time_ns(), np.int64),
            "fsm": np.asarray(int(self.fsm.mode), np.int8),
            "state": state_to_arrays(st),
            "command": frame_to_arrays(d.frame),
            "arbiter": {
                "actor": np.asarray(ACTOR_CODE[d.actor], np.int8),
                "intervention": np.asarray(d.intervention, np.bool_),
                "blend_alpha": np.asarray(d.blend_alpha, np.float32),
                "policy_available": np.asarray(d.policy_available, np.bool_),
            },
            "joint_cmd": {
                "q": (cmd.q if cmd is not None else np.zeros(n, np.float32)),
                "kp": (cmd.kp if cmd is not None else np.zeros(n, np.float32)),
                "kd": (cmd.kd if cmd is not None else np.zeros(n, np.float32)),
                "valid": np.asarray(cmd is not None, np.bool_),
                "clamped": np.asarray(clamped, np.int16),
            },
        }
        if d.human is not None:
            tick["human"] = frame_to_arrays(d.human)
        if d.policy is not None:
            tick["policy"] = frame_to_arrays(d.policy)
        if self.fsm.mode == Mode.ACTIVE:
            tick["controller"] = {k: np.asarray(v) for k, v in self.controller.telemetry().items()}
        rec.record(tick)

    # ------------------------------------------------------------------ run
    def run(self, duration_s: float | None = None) -> None:
        for s in self.sources.values():
            s.start()
        self.hal.start()
        try:
            self.hal.wait_for_state(5.0)
            nxt = time.perf_counter()
            t_end = None if duration_s is None else time.perf_counter() + duration_s
            n_end = None if duration_s is None else int(round(duration_s * self.control_hz))
            while not self._stop:
                self.tick()
                if self.hal.lockstep and not getattr(self, "pace_lockstep", False):
                    if n_end is not None and self.stats.ticks >= n_end:
                        break
                    continue
                nxt += self.dt
                sleep = nxt - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    self.stats.overruns += 1
                    if sleep < -5 * self.dt:
                        nxt = time.perf_counter()
                if t_end is not None and time.perf_counter() >= t_end:
                    break
        except KeyboardInterrupt:
            self._log("interrupted")
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        st = self.hal.read_state()
        if self.fsm.mode not in (Mode.PASSIVE,):
            # leave the robot damped for a moment before closing the transport
            cmd = JointCommand.damping(self.robot.num_joints, self.robot.damping_kd,
                                       q=None if st is None else st.q)
            self.hal.write_command(cmd)
            if not self.hal.lockstep:
                time.sleep(0.5)
        if self.recorder is not None:
            self.recorder.close()
        for s in self.sources.values():
            s.stop()
        self.controller.close()
        self.hal.stop()
