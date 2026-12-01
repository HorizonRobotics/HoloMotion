"""HoloRetarget sidecar: skeleton stream (ZMQ SUB) -> GPU IK at 50 Hz -> reference_qpos (ZMQ PUB).

Timing / state rules (docs/teleop/holoretarget_sidecar.md):

* fixed clock: tick ``k`` is scheduled at ``t0 + k / rate_hz``; ``frame_index = k``, so it
  advances by exactly 1 per tick, also on ticks that publish nothing (the consumer's
  window stays on the 50 Hz grid; an outage shows up as a gap and restarts its ring).
  An overrun of more than one period skips the missed slots (frame_index jumps with
  time, counted as ``skipped_slots``);
* each tick retargets the NEWEST valid skeleton (HoloMotion ``pico_local``: once per
  policy tick, newest pose). No new skeleton since the last tick: the IK is re-run on
  the same pose (``rerun_on_repeat: true``, default, like pico_local; it keeps the
  warm-started solver converging) or the last qpos is repeated (``false``);
* the skeleton is *stale* when its age (``now - mono_ns`` if the sender stamps the same
  CLOCK_MONOTONIC, else the receive time of the newest ``frame_seq``) exceeds
  ``stale_timeout_s``; stale, ``tracking_valid = 0`` or an unaccepted coordinate space
  -> stop publishing (the consumer freezes). The next usable skeleton resets the
  HoloRetarget sequence (ground calibration, joint-step limiter) before the first solve;
* a NaN/Inf qpos is never published: counted, and the sequence is reset; exceptions in
  decode / IK are counted and logged (rate limited), never fatal.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import SidecarConfig
from .wire import PacketError, SkeletonFrame, decode_skeleton, encode_reference

QUAT_NORM_TOL = 0.05


@dataclass
class Counters:
    ticks: int = 0
    published: int = 0
    rx: int = 0              # valid skeleton packets
    new_frames: int = 0      # packets with a new frame_seq
    bad: int = 0             # undecodable / invalid packets
    retarget_calls: int = 0
    repeats: int = 0         # ticks without a new skeleton (re-run or repeat)
    retarget_errors: int = 0
    nonfinite: int = 0       # NaN/Inf qpos (dropped)
    quat_bad: int = 0
    stale_ticks: int = 0
    invalid_ticks: int = 0   # tracking_valid = 0 / coordinate space not accepted
    idle_ticks: int = 0      # no skeleton yet
    resets: int = 0          # HoloRetarget reset_sequence() calls
    activations: int = 0
    skipped_slots: int = 0
    root_z_out: int = 0
    limit_out: int = 0


@dataclass
class TickResult:
    qpos: np.ndarray
    retarget_ms: float
    source_frame_seq: int
    source_age_ms: float
    rerun: bool


class _RateLog:
    def __init__(self) -> None:
        self.n: dict[str, int] = {}

    def __call__(self, log, key: str, msg: str) -> None:
        c = self.n.get(key, 0) + 1
        self.n[key] = c
        if c <= 3 or c % 100 == 0:
            log(f"[retarget] {msg} (x{c})")


@dataclass
class RetargetCore:
    """Clock-free sidecar logic (unit-testable with a fake retargeter)."""

    cfg: SidecarConfig
    retargeter: object
    q_lo: np.ndarray | None = None
    q_hi: np.ndarray | None = None
    log: object = print
    c: Counters = field(default_factory=Counters)
    latency_ms: deque = field(default_factory=lambda: deque(maxlen=200_000))

    def __post_init__(self) -> None:
        self.latest: SkeletonFrame | None = None
        self.latest_recv_ns = 0       # receive time of the newest frame_seq
        self.used_seq: int | None = None
        self.active = False
        self.state = "idle"
        self.last_qpos: np.ndarray | None = None
        self.space: int | None = None
        self._rl = _RateLog()

    # ---- input --------------------------------------------------------------------
    def on_packet(self, packet: bytes, now_ns: int) -> None:
        try:
            frame = decode_skeleton(packet, self.cfg.skeleton.topic.encode(),
                                    self.cfg.max_abs_position_m)
        except PacketError as exc:
            self.c.bad += 1
            self._rl(self.log, "bad", f"bad skeleton packet: {exc}")
            return
        self.on_frame(frame, now_ns)

    def on_frame(self, frame: SkeletonFrame, now_ns: int) -> None:
        self.c.rx += 1
        if self.latest is None or frame.frame_seq != self.latest.frame_seq:
            self.c.new_frames += 1
            self.latest_recv_ns = now_ns
        self.latest = frame

    # ---- state --------------------------------------------------------------------
    def source_age_ns(self, now_ns: int) -> int:
        f = self.latest
        if f is not None and f.mono_ns > 0:
            age = now_ns - f.mono_ns
            if 0 <= age <= 60_000_000_000:
                return age
        return now_ns - self.latest_recv_ns

    def _deactivate(self, state: str) -> None:
        if self.active:
            self.log(f"[retarget] output stopped: {state}")
        self.active = False
        self.state = state
        self.last_qpos = None

    def _reset(self) -> None:
        try:
            self.retargeter.reset()
        except Exception as exc:  # noqa: BLE001 - never crash the loop
            self.c.retarget_errors += 1
            self._rl(self.log, "reset", f"reset_sequence failed: {exc!r}")
        self.c.resets += 1
        self.used_seq = None
        self.last_qpos = None

    # ---- one 50 Hz tick -----------------------------------------------------------
    def tick(self, now_ns: int) -> TickResult | None:
        self.c.ticks += 1
        f = self.latest
        if f is None:
            self.c.idle_ticks += 1
            return None
        if not f.tracking_valid or f.coordinate_space not in self.cfg.accept_coordinate_spaces:
            self.c.invalid_ticks += 1
            self._deactivate("tracking_invalid" if not f.tracking_valid else "coordinate_space")
            return None
        age_ns = self.source_age_ns(now_ns)
        if age_ns > self.cfg.stale_timeout_s * 1e9:
            self.c.stale_ticks += 1
            self._deactivate("stale")
            return None
        if not self.active:
            self._reset()
            self.active = True
            self.state = "active"
            self.space = f.coordinate_space
            self.c.activations += 1
            self.log(f"[retarget] output active (frame_seq {f.frame_seq}, "
                     f"coordinate_space {f.coordinate_space}, age {age_ns / 1e6:.1f} ms)")
        elif f.coordinate_space != self.space:
            self.log(f"[retarget] coordinate space {self.space} -> {f.coordinate_space}")
            self.space = f.coordinate_space
            if self.cfg.reset_on_coordinate_space_change:
                self._reset()
        new = f.frame_seq != self.used_seq
        if not new:
            self.c.repeats += 1
        rerun = new or self.cfg.rerun_on_repeat or self.last_qpos is None
        t0 = time.perf_counter()
        if rerun:
            try:
                qpos = np.asarray(self.retargeter.retarget(f.body_poses), np.float64).reshape(-1)
                self.c.retarget_calls += 1
            except Exception as exc:  # noqa: BLE001
                self.c.retarget_errors += 1
                self._rl(self.log, "ik", f"retarget failed: {exc!r}")
                return None
        else:
            qpos = self.last_qpos.copy()
        ms = (time.perf_counter() - t0) * 1e3
        if rerun:
            self.latency_ms.append(ms)
        if qpos.shape != (36,) or not np.isfinite(qpos).all():
            self.c.nonfinite += 1
            self._rl(self.log, "nan", f"non-finite / malformed qpos {qpos.shape}: dropped, sequence reset")
            self._reset()
            return None
        norm = float(np.linalg.norm(qpos[3:7]))
        if abs(norm - 1.0) > QUAT_NORM_TOL:
            self.c.quat_bad += 1
            self._rl(self.log, "quat", f"root quaternion norm {norm:.3f}: dropped")
            return None
        qpos[3:7] /= norm
        s = self.cfg.sanity
        if not (s.root_z_min <= qpos[2] <= s.root_z_max):
            self.c.root_z_out += 1
            self._rl(self.log, "rootz", f"root height {qpos[2]:.3f} m outside "
                     f"[{s.root_z_min}, {s.root_z_max}]")
        if self.q_lo is not None:
            dof = qpos[7:]
            if ((dof < self.q_lo - s.joint_limit_tol) | (dof > self.q_hi + s.joint_limit_tol)).any():
                self.c.limit_out += 1
        self.used_seq = f.frame_seq
        self.last_qpos = qpos
        return TickResult(qpos, ms, f.frame_seq, age_ns / 1e6, rerun)

    # ---- reporting ----------------------------------------------------------------
    def latency_stats(self) -> dict:
        v = np.asarray(self.latency_ms, float)
        if v.size == 0:
            return {}
        return {"n": int(v.size), "mean": float(v.mean()), "p50": float(np.percentile(v, 50)),
                "p99": float(np.percentile(v, 99)), "max": float(v.max())}


class Sidecar:
    """ZMQ I/O + fixed-rate clock around :class:`RetargetCore`."""

    def __init__(self, cfg: SidecarConfig, retargeter, *, q_lo=None, q_hi=None, log=print,
                 on_publish=None, status=None, status_extra: dict | None = None) -> None:
        import zmq

        self.cfg = cfg
        self.status = status
        self.status_extra = status_extra or {}
        self.last_retarget_ms = None
        self.log = log
        self.core = RetargetCore(cfg, retargeter, q_lo, q_hi, log)
        self.on_publish = on_publish
        self.ctx = zmq.Context()
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.CONFLATE, 1)          # latest wins
        self.sub.setsockopt(zmq.RCVHWM, 1)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.SUBSCRIBE, cfg.skeleton.topic.encode())
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, int(cfg.sndhwm))
        self.pub.setsockopt(zmq.LINGER, 0)
        for sock, ep in ((self.sub, cfg.skeleton), (self.pub, cfg.reference)):
            (sock.bind if ep.mode == "bind" else sock.connect)(ep.endpoint)
        self.poller = zmq.Poller()
        self.poller.register(self.sub, zmq.POLLIN)
        self._zmq = zmq
        self._stop = False
        self.frame_index = -1
        self.cpu_start = None

    def stop(self, *_args) -> None:
        self._stop = True

    def public_state(self) -> str:
        st = self.core.state
        return {"idle": "ready", "active": "streaming"}.get(st, "stale")

    def write_status(self, state: str | None = None) -> None:
        if self.status is None:
            return
        c = self.core.c
        recent = list(self.core.latency_ms)[-250:]
        self.status.write(
            state or self.public_state(), detail=self.core.state, frame_index=self.frame_index,
            last_retarget_ms=self.last_retarget_ms,
            retarget_ms_p50_recent=float(np.percentile(recent, 50)) if recent else None,
            retarget_ms_max_recent=float(max(recent)) if recent else None,
            counters=c.__dict__.copy(),
            skeleton=f"{self.cfg.skeleton.mode} {self.cfg.skeleton.endpoint}",
            reference=f"{self.cfg.reference.mode} {self.cfg.reference.endpoint}",
            **self.status_extra)

    def _drain(self, timeout_ms: float) -> None:
        zmq = self._zmq
        events = dict(self.poller.poll(max(0, int(math.ceil(timeout_ms)))))
        if self.sub not in events:
            return
        while True:
            try:
                msg = self.sub.recv(zmq.NOBLOCK)
            except zmq.Again:
                return
            self.core.on_packet(msg, time.monotonic_ns())

    def run(self, duration_s: float | None = None) -> dict:
        cfg = self.cfg
        period_ns = int(round(1e9 / cfg.rate_hz))
        t0 = time.monotonic_ns() + period_ns
        end_ns = None if duration_s is None else t0 + int(duration_s * 1e9)
        k = 0
        cpu0, wall0 = time.process_time(), time.monotonic()
        next_log = time.monotonic() + cfg.log_every_s
        log_pub = log_ticks = log_calls = 0
        log_cpu, log_wall = cpu0, wall0
        self.write_status("ready")
        last_state, next_status = "ready", time.monotonic() + 1.0
        self.log(f"[retarget] running at {cfg.rate_hz:g} Hz: SUB {cfg.skeleton.mode} "
                 f"{cfg.skeleton.endpoint} '{cfg.skeleton.topic}' -> PUB {cfg.reference.mode} "
                 f"{cfg.reference.endpoint} '{cfg.reference.topic}'")
        while not self._stop:
            deadline = t0 + k * period_ns
            if end_ns is not None and deadline >= end_ns:
                break
            while True:
                now = time.monotonic_ns()
                if now >= deadline:
                    break
                self._drain((deadline - now) / 1e6)
            now = time.monotonic_ns()
            late = (now - deadline) // period_ns
            if late >= 1:           # overran by >= 1 period: jump to the current slot
                self.core.c.skipped_slots += int(late)
                k += int(late)
            self._drain(0)
            res = self.core.tick(time.monotonic_ns())
            self.frame_index = k
            if res is not None:
                self.last_retarget_ms = res.retarget_ms
                pkt = encode_reference(
                    res.qpos, k, timestamp_realtime=time.time(),
                    timestamp_monotonic=time.monotonic(), retarget_ms=res.retarget_ms,
                    source_frame_seq=res.source_frame_seq, source_age_ms=res.source_age_ms,
                    topic=cfg.reference.topic.encode())
                try:
                    self.pub.send(pkt, self._zmq.NOBLOCK)
                    self.core.c.published += 1
                    if self.on_publish is not None:
                        self.on_publish(k, res)
                except self._zmq.Again:
                    pass
            k += 1
            st = self.public_state()
            if st != last_state or time.monotonic() >= next_status:
                self.write_status(st)
                last_state, next_status = st, time.monotonic() + 1.0
            if time.monotonic() >= next_log:
                c = self.core.c
                cpu, wall = time.process_time(), time.monotonic()
                n_calls = c.retarget_calls - log_calls
                lat = np.asarray(list(self.core.latency_ms)[-n_calls:] if n_calls > 0 else [0.0])
                self.log(f"[retarget] {self.core.state} idx={k - 1} pub={c.published - log_pub}/"
                         f"{c.ticks - log_ticks} rx={c.rx} new={c.new_frames} bad={c.bad} "
                         f"err={c.retarget_errors} nan={c.nonfinite} resets={c.resets} "
                         f"skip={c.skipped_slots} ik p50={np.percentile(lat, 50):.2f} "
                         f"max={lat.max():.2f} ms cpu={100 * (cpu - log_cpu) / (wall - log_wall):.0f}%")
                log_pub, log_ticks, log_calls = c.published, c.ticks, c.retarget_calls
                log_cpu, log_wall = cpu, wall
                next_log = wall + cfg.log_every_s
        wall = time.monotonic() - wall0
        cpu = time.process_time() - cpu0
        return self.summary(wall, cpu)

    def summary(self, wall_s: float, cpu_s: float) -> dict:
        return {"counters": self.core.c.__dict__.copy(), "retarget_ms": self.core.latency_stats(),
                "wall_s": wall_s, "cpu_s": cpu_s,
                "cpu_percent": 100.0 * cpu_s / wall_s if wall_s > 0 else 0.0,
                "last_frame_index": self.frame_index}

    def close(self) -> None:
        self.sub.close(0)
        self.pub.close(0)
        self.ctx.term()


class FakeRetargeter:
    """GPU-free stand-in (tests, `--fake-backend`): qpos from the pelvis pose, a smooth
    function of the input, ``nan_on`` frame counts inject NaN outputs."""

    def __init__(self, nan_on: tuple[int, ...] = ()) -> None:
        self.calls = 0
        self.resets = 0
        self.nan_on = set(nan_on)

    def retarget(self, body_poses: np.ndarray) -> np.ndarray:
        self.calls += 1
        b = np.asarray(body_poses, np.float64)
        q = np.zeros(36)
        q[0], q[1], q[2] = b[0, 0], -b[0, 2], b[0, 1] * 0.85
        q[3] = 1.0
        q[7:] = np.tanh(b[1:, 3:6].reshape(-1)[:29])
        if self.calls in self.nan_on:
            q[10] = np.nan
        return q

    def reset(self) -> None:
        self.resets += 1


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=float)
