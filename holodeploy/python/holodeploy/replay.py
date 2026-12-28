"""``holodeploy replay``: play the HoloRetarget output recorded in a collection MCAP
(``/teleop/reference_qpos``) back into the live HoloMotion policy (docs/teleop/holomotion_replay.md).

The tool takes the sidecar's place: binds its PUB endpoint (``tcp://127.0.0.1:6002``, topic
``reference_qpos``, HoloMotion numpy-over-ZMQ) and publishes one recorded frame per 20 ms with a
fresh, increasing ``frame_index``. holodeploy-rs runs unchanged with a ``zmq_reference`` source
(``configs/profiles/orin_jp5_holomotion_replay.yaml``, the Orin session's ``replay`` mode): guard,
remote e-stop, activation gate, blend-in and stale freeze stay where they are. The tool never talks
to DDS or the guard.
It is the offline counterpart of ``holodeploy brain`` with the ``holomotion_zmq`` output (same
injection point); the brain gates on ``/engage``, the replay on the remote.

Playback is gated by the guard FSM on the robot stream (``tcp://127.0.0.1:6012``) and starts
only on an *observed* activation (a non-ACTIVE sample, then ACTIVE):

=============================================  =============================================
robot                                          replay
=============================================  =============================================
not ACTIVE (``start`` stands up, HOLD)         publishes frame 0
ACTIVE (remote ``A``)                          holds frame 0 ``lead_in_s``, plays once,
                                               holds the last frame
leaves ACTIVE (``B``, ``L1``, e-stop)          rewinds; the next ``A`` plays again
robot state unknown (no sample yet), or ACTIVE  publishes nothing: the policy stays frozen
without an observed activation                 until ``B``, ``A``
robot stream lost (any time)                   holds the current frame, never resumes by
                                               itself (``B``, ``A``)
=============================================  =============================================
"""

from __future__ import annotations

import json
import math
import signal
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

FPS = 50.0
QPOS_DIM = 36
NUM_JOINTS = 29
QUAT_NORM_TOL = 0.05
MAX_GAP_FRAMES = 25  # larger frame_index gaps in the segment are an error (0.5 s)
T_REFERENCE = "/teleop/reference_qpos"
T_ROBOT_STATE = "/robot/state"
FSM_ACTIVE, FSM_HOLD = 4, 3
EVENT_HEADSET_TOGGLE = 7  # robot stream episode_event: headset right A (operator_xr collect_toggle)
EVENT_HEADSET_CYCLE = 10  # headset left click while ACTIVE (operator_xr buttons: headset_cycle)
# rewind (headset left click while ACTIVE): smoothstep from the current frame to the first one;
# duration from the largest joint / root distance, the robot stays ACTIVE on its policy
REWIND_RAD_S, REWIND_ROOT_M_S, REWIND_MIN_S, REWIND_MAX_S = 0.5, 0.2, 1.0, 5.0
FSM_NAMES = {0: "PASSIVE", 1: "DAMPING", 2: "STANDUP", 3: "HOLD", 4: "ACTIVE", 5: "ESTOP"}
DEFAULT_ENDPOINT = "tcp://127.0.0.1:6002"
DEFAULT_ROBOT_STREAM = "tcp://127.0.0.1:6012"
STREAM_TIMEOUT_S = 0.3

G1_JOINTS = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch",
    "left_ankle_roll", "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_pitch", "right_ankle_roll", "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw", "right_shoulder_pitch",
    "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
    "right_wrist_pitch", "right_wrist_yaw",
)  # fmt: skip


# ----------------------------------------------------------------------------- clip
@dataclass
class Clip:
    """Selected reference segment on the 50 Hz sidecar grid, ``frames`` [T, 36]."""

    frames: np.ndarray
    from_s: float
    to_s: float
    gap_filled: int = 0

    @property
    def duration_s(self) -> float:
        return (len(self.frames) - 1) / FPS

    def max_joint_speed(self) -> tuple[float, int]:
        v = np.abs(np.diff(self.frames[:, 7:], axis=0)) * FPS
        if v.size == 0:
            return 0.0, 0
        j = int(np.argmax(v.max(axis=0)))
        return float(v[:, j].max()), j

    def root_travel_xy(self) -> float:
        return float(np.hypot(*(self.frames[-1, :2] - self.frames[0, :2])))

    def sample(self, pos: float) -> np.ndarray:
        """Pose at fractional frame ``pos`` (clamped): joints / root position linear, root
        quaternion normalized lerp on the shorter arc."""
        last = len(self.frames) - 1
        pos = min(max(pos, 0.0), float(last))
        i = int(math.floor(pos))
        f = pos - i
        a = self.frames[i]
        if i >= last or f < 1e-9:
            return a.copy()
        return lerp_frame(a, self.frames[i + 1], f)


def lerp_frame(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    """``a`` -> ``b`` at ``f`` in [0, 1]: joints / root position linear, root quaternion
    normalized lerp on the shorter arc."""
    out = a + f * (b - a)
    qb = b[3:7] if float(np.dot(a[3:7], b[3:7])) >= 0.0 else -b[3:7]
    q = (1.0 - f) * a[3:7] + f * qb
    out[3:7] = q / np.linalg.norm(q)
    return out


@dataclass
class EpisodeInfo:
    duration_s: float = 0.0
    reference_frames: int = 0
    active: list[tuple[float, float]] = field(default_factory=list)  # ACTIVE spans of /robot/state


def _qpos(d: dict) -> np.ndarray:
    a = d.get("reference_qpos")
    if not isinstance(a, list) or len(a) != QPOS_DIM or any(v is None for v in a):
        raise ValueError(f"reference_qpos must be {QPOS_DIM} numbers")
    q = np.asarray(a, np.float64)
    if not np.all(np.isfinite(q)):
        raise ValueError("reference_qpos is not finite")
    n = float(np.linalg.norm(q[3:7]))
    if abs(n - 1.0) > QUAT_NORM_TOL:
        raise ValueError(f"root quaternion norm {n:.4f}")
    return q


def load(path: str | Path, from_s: float | None = None,
         to_s: float | None = None) -> tuple[Clip, EpisodeInfo]:
    """Load the reference segment of an episode MCAP. Default segment: the ACTIVE span of
    ``/robot/state`` (else everything); times are s since the first message."""
    try:
        from holodeploy.collection.mcap_io import read_mcap
    except ModuleNotFoundError as exc:
        if exc.name != "holodeploy.collection.mcap_io":
            raise
        raise RuntimeError("MCAP replay requires holodeploy.collection.mcap_io, unavailable in this build.") from exc

    path = Path(path).expanduser()
    mc = read_mcap(path)
    if mc.truncated:
        raise ValueError(f"{path}: unfinished MCAP (run `holodeploy-collect recover` first)")
    topics = {cid: ch.topic for cid, ch in mc.channels.items()}
    msgs = sorted((m for m in mc.messages if topics.get(m.channel_id) in (T_REFERENCE, T_ROBOT_STATE)),
                  key=lambda m: m.log_time)
    t_all = [m.log_time for m in mc.messages]
    if not t_all:
        raise ValueError(f"{path}: no messages")
    t0 = min(t_all)
    info = EpisodeInfo(duration_s=(max(t_all) - t0) * 1e-9)
    refs: list[tuple[float, int | None, np.ndarray]] = []
    span: tuple[float, float] | None = None
    for m in msgs:
        t = (m.log_time - t0) * 1e-9
        topic = topics[m.channel_id]
        d = json.loads(m.data)
        if topic == T_ROBOT_STATE:
            if d.get("fsm") == FSM_ACTIVE:
                span = (t, t) if span is None else (span[0], t)
            elif span is not None:
                info.active.append(span)
                span = None
            continue
        try:
            refs.append((t, d.get("frame_index"), _qpos(d)))
        except ValueError as e:
            raise ValueError(f"{T_REFERENCE} at {t:.3f} s: {e}") from None
    if span is not None:
        info.active.append(span)
    info.reference_frames = len(refs)
    if not refs:
        raise ValueError(f"{path}: no {T_REFERENCE} messages (not a HoloMotion VR teleop episode?)")

    lo = from_s if from_s is not None else (info.active[0][0] if info.active else 0.0)
    hi = to_s if to_s is not None else (info.active[-1][1] if info.active else math.inf)
    if not hi > lo:
        raise ValueError(f"empty segment {lo:.2f} .. {hi:.2f} s")
    frames: list[np.ndarray] = []
    gap_filled, prev, first_t, last_t = 0, None, math.nan, math.nan
    for t, idx, q in refs:
        if not lo <= t <= hi:
            continue
        if prev is not None and idx is not None:
            d = idx - prev
            if d == 0:
                continue  # duplicate
            if d < 0:
                raise ValueError(f"frame_index goes back {prev} -> {idx} at {t:.2f} s (sidecar restart); "
                                 "pick a segment with --from/--to")
            if d - 1 > MAX_GAP_FRAMES:
                raise ValueError(f"gap of {d - 1} frames at {t:.2f} s; pick a segment with --from/--to")
            frames.extend([frames[-1]] * (d - 1))
            gap_filled += d - 1
        if not frames:
            first_t = t
        last_t = t
        prev = idx if idx is not None else (prev + 1 if prev is not None else None)
        frames.append(q)
    if len(frames) < 2:
        raise ValueError(f"segment {lo:.2f} .. {hi:.2f} s has {len(frames)} reference frames")
    return Clip(np.asarray(frames), first_t, last_t, gap_filled), info


# ----------------------------------------------------------------------------- player
class Phase(Enum):
    WAIT = "wait"  # robot not ACTIVE: frame 0
    LEAD_IN = "lead-in"  # ACTIVE, holding frame 0 while the runtime blends in
    PLAY = "play"
    PAUSED = "paused"  # headset A in LEAD_IN / PLAY: the current frame held until the next A
    DONE = "done"  # last frame held
    REWIND = "rewind"  # headset left click while ACTIVE: blending back to the first frame
    READY = "ready"  # ACTIVE at the first frame after a rewind; the next click plays
    HALTED = "halted"  # current frame held (or nothing published) until the robot leaves ACTIVE


class Player:
    """Phase machine + clock, one :meth:`tick` per 20 ms.

    Playback starts only on an observed activation (a fresh non-ACTIVE sample followed by
    ACTIVE; :meth:`arm` for tests without a robot stream). Any robot stream gap disarms and
    halts: no resume from the middle, the operator replays with ``B``, ``A``."""

    def __init__(self, clip: Clip, speed: float = 1.0, lead_in_s: float = 1.5):
        if not 0.0 < speed <= 1.0:
            raise ValueError(f"speed must be in (0, 1], got {speed}")
        if not 0.0 <= lead_in_s <= 30.0:
            raise ValueError(f"lead-in must be 0..30 s, got {lead_in_s}")
        if len(clip.frames) < 2:
            raise ValueError("clip has fewer than 2 frames")
        self.clip, self.speed = clip, speed
        self.lead_in_ticks = round(lead_in_s * FPS)
        self.phase = Phase.WAIT
        self.pos = 0.0
        self._lead_left = self.lead_in_ticks
        self._armed = False
        self._resume = Phase.PLAY
        self._last = clip.frames[0].copy()  # the frame returned by the last tick
        self._rewind: tuple[np.ndarray, int] | None = None  # (from frame, ticks)
        self._rewind_k = 0
        # Publish nothing unless the robot is known not to be ACTIVE (WAIT after a fresh
        # sample) or is in an activation this player saw: frame 0 sent to an ACTIVE, frozen
        # policy (tool started while ACTIVE, robot stream not connected yet / lost while
        # waiting) would un-freeze it and move the robot without an operator action.
        self.silent = True

    def arm(self) -> None:
        """Treat the next ACTIVE tick as an activation (tests without a robot stream)."""
        self._armed, self.silent = True, False

    def toggle_pause(self) -> bool:
        """Headset A: pause (LEAD_IN / PLAY) or resume (PAUSED). False = nothing to pause."""
        if self.phase in (Phase.LEAD_IN, Phase.PLAY):
            self._resume, self.phase = self.phase, Phase.PAUSED
        elif self.phase == Phase.PAUSED:
            self.phase = self._resume
        else:
            return False
        return True

    def cycle(self) -> Phase | None:
        """Headset left click while ACTIVE: rewind (PLAY / PAUSED / DONE) or play (READY).
        The robot stays ACTIVE. Returns the new phase, None = ignored (lead-in / rewinding)."""
        if self.phase in (Phase.PLAY, Phase.PAUSED, Phase.DONE):
            a, b = self._last, self.clip.frames[0]
            dq = float(np.max(np.abs(a[7:] - b[7:])))
            dr = float(np.hypot(*(a[:2] - b[:2])))
            dur = min(max(dq / REWIND_RAD_S, dr / REWIND_ROOT_M_S, REWIND_MIN_S), REWIND_MAX_S)
            self._rewind, self._rewind_k = (a.copy(), max(round(dur * FPS), 1)), 0
            self.phase = Phase.REWIND
        elif self.phase == Phase.READY:
            self.pos, self.phase = 0.0, Phase.PLAY
        else:
            return None
        return self.phase

    @property
    def rewind_s(self) -> float:
        return self._rewind[1] / FPS if self._rewind else 0.0

    @property
    def t_s(self) -> float:
        return self.pos / FPS

    def tick(self, active: bool | None) -> np.ndarray:
        """``active``: robot FSM is ACTIVE (None = robot stream lost). Returns the frame due now."""
        last = float(len(self.clip.frames) - 1)
        if active is False:
            self.phase, self.pos, self._armed, self.silent = Phase.WAIT, 0.0, True, False
            self._rewind = None
        elif active is None:
            self._armed = False
            if self.phase in (Phase.LEAD_IN, Phase.PLAY, Phase.PAUSED, Phase.DONE, Phase.REWIND,
                              Phase.READY):
                self.phase = Phase.HALTED  # keeps publishing the frame the policy tracks
            elif self.phase == Phase.WAIT:
                self.silent = True
        elif self.phase == Phase.WAIT:
            if self._armed:
                self._armed = False
                self._lead_left = self.lead_in_ticks
                self.phase = Phase.PLAY if self._lead_left == 0 else Phase.LEAD_IN
            else:
                self.phase, self.silent = Phase.HALTED, True
        elif self.phase == Phase.LEAD_IN:
            self._lead_left = max(self._lead_left - 1, 0)
            if self._lead_left == 0:
                self.phase = Phase.PLAY
        elif self.phase == Phase.PLAY:
            self.pos = min(self.pos + self.speed, last)
            if self.pos >= last:
                self.phase = Phase.DONE
        elif self.phase == Phase.REWIND:
            src, n = self._rewind
            self._rewind_k += 1
            u = min(self._rewind_k / n, 1.0)
            self._last = lerp_frame(src, self.clip.frames[0], u * u * (3.0 - 2.0 * u))
            if self._rewind_k >= n:
                self.phase, self.pos, self._rewind = Phase.READY, 0.0, None
            return self._last.copy()
        if self.phase != Phase.HALTED:
            self._last = self.clip.sample(self.pos)
        return self._last.copy()


def max_pose_error(q: np.ndarray, frame: np.ndarray) -> tuple[float, int]:
    """Largest |robot q - frame dof| (rad, joint index); NaN joints skipped."""
    e = np.abs(np.asarray(q[:NUM_JOINTS], np.float64) - frame[7:])
    e = np.where(np.isfinite(e), e, -1.0)
    j = int(np.argmax(e))
    return max(float(e[j]), 0.0), j


# ----------------------------------------------------------------------------- robot stream
@dataclass
class RobotSample:
    fsm: int
    has_state: bool
    reference_stale: bool
    q: np.ndarray
    frame_index: int | None
    episode_event: int = 0
    event_seq: int = 0


def decode_robot_sample(b: bytes) -> RobotSample:
    """The fields the replay needs from an ``holodeploy.robot_stream`` message
    (``rust/crates/hd-io/src/robot_stream.rs``; frame_index from wire version 6)."""
    if len(b) < 64 or b[:4] != b"HDRS":
        raise ValueError("not an holodeploy robot stream message")
    version, n = struct.unpack_from("<HH", b, 4)
    fsm, flags, event, c = struct.unpack_from("<bBBB", b, 10)
    event_seq = struct.unpack_from("<Q", b, 48)[0]
    if len(b) < 64 + 4 * n:
        raise ValueError("robot stream message too short")
    q = np.frombuffer(b, "<f4", n, 64).astype(np.float64)
    frame_index = None
    if version >= 6:
        identity_len = struct.unpack_from("<H", b, 62)[0]
        id_start = len(b) - c - identity_len - 24
        present, idx = struct.unpack_from("<Qq", b, id_start)
        if present & 1:
            frame_index = idx
    return RobotSample(fsm, bool(flags & 1), bool(flags & 8), q, frame_index, event, event_seq)


# ----------------------------------------------------------------------------- CLI
def usage(clip: Clip, speed: float, lead_in: float) -> str:
    return f"""
================================ holodeploy replay ================================
 clip: {clip.duration_s:.1f} s at speed {speed:g} ({clip.duration_s / speed:.1f} s), lead-in {lead_in:.1f} s
 Remote control (Unitree remote):
   start          stand up (PASSIVE / DAMPING -> STANDUP -> HOLD)
   A              in HOLD: activate and PLAY the clip once
                  (blend into the first frame, hold it {lead_in:.1f} s, play, hold the last frame)
   B              back to HOLD; wait for the `ready` line, then A replays from the start
   L1             damp
   select, L2+R2  E-STOP
 Headset controllers (Orin replay session, optional; the remote always works):
   left stick click  stand up / in HOLD: PLAY / while ACTIVE: REWIND smoothly to the first
                     frame (stays ACTIVE), the next click PLAYS again
   right A           PAUSE / RESUME the playback (holds the current frame)
   both sticks >0.3s E-STOP
 Terminal:
   Ctrl-C         stop publishing: the policy freezes in place (no damping); then B / L1
 Safety:
   * plays only after an activation it saw (HOLD -> ACTIVE); started while ACTIVE it
     publishes nothing until B, A
   * robot stream lost: holds the current frame, never resumes by itself (B, A)
================================================================================
"""


def _say(msg: str) -> None:
    print(f"[replay] {time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def run(args, stop: threading.Event | None = None) -> int:
    """``holodeploy replay``. ``stop``: set to end the loop (SIGINT / SIGTERM also do in the main thread)."""
    clip, info = load(args.mcap, args.from_s, args.to_s)
    vmax, vj = clip.max_joint_speed()
    spans = ", ".join(f"{a:.2f}..{b:.2f}" for a, b in info.active)
    _say(f"{args.mcap}: {info.duration_s:.1f} s, {info.reference_frames} reference frames, "
         f"ACTIVE spans [{spans}] s")
    _say(f"segment {clip.from_s:.2f}..{clip.to_s:.2f} s: {len(clip.frames)} frames = "
         f"{clip.duration_s:.2f} s, {clip.gap_filled} gap slots filled")
    _say(f"max joint speed {vmax:.2f} rad/s ({G1_JOINTS[vj]}), root travel xy {clip.root_travel_xy():.2f} m")
    if args.info:
        return 0
    player = Player(clip, args.speed, args.lead_in)

    import zmq

    from holodeploy.retarget.wire import encode_reference

    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 50)
    pub.setsockopt(zmq.LINGER, 0)
    try:
        pub.bind(args.endpoint)
    except zmq.ZMQError as e:
        _say(f"bind {args.endpoint}: {e} (is the HoloRetarget sidecar running? stop it first)")
        return 2
    sub = None
    if args.no_robot_stream:
        _say("--no-robot-stream: FSM ignored, playing right away (tests only)")
        player.arm()
    else:
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.RCVHWM, 200)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.SUBSCRIBE, b"HDRS")
        sub.connect(args.robot_stream)
    _say(f"publishing reference_qpos on {args.endpoint}; robot stream {args.robot_stream if sub else 'off'}")
    print(usage(clip, args.speed, args.lead_in), file=sys.stderr, flush=True)
    if sub is not None:
        _say("waiting for the robot stream; nothing is published until the robot is seen outside ACTIVE")

    stop = stop or threading.Event()
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
    period = 1.0 / FPS
    nxt = time.monotonic()
    seq, overruns, bad = 1, 0, 0
    last: tuple[float, RobotSample] | None = None
    last_fsm, stream_ok, pose_reported, played_once = None, False, False, False
    event_seq: int | None = None  # last robot-stream event handled (None: take the first sample's)
    last_status = time.monotonic()
    while not stop.is_set():
        if sub is not None:
            while True:
                try:
                    b = sub.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                try:
                    last = (time.monotonic(), decode_robot_sample(b))
                except (ValueError, struct.error):
                    bad += 1
        sample = last[1] if last and time.monotonic() - last[0] < STREAM_TIMEOUT_S else None
        if sub is not None and (sample is not None) != stream_ok:
            stream_ok = sample is not None
            _say("robot stream up" if stream_ok else
                 "robot stream LOST (is holodeploy-rs running with robot_stream.enabled?)")
        if sample is not None and sample.fsm != last_fsm:
            last_fsm = sample.fsm
            _say(f"robot {FSM_NAMES.get(sample.fsm, '?')}")
        if sample is not None:
            # each event repeats in a few samples; act once per new event_seq. The first sample
            # only sets the baseline: an A pressed before this tool started is not replayed.
            new = event_seq is not None and sample.event_seq > event_seq and sample.fsm == FSM_ACTIVE
            if new and sample.episode_event == EVENT_HEADSET_CYCLE:
                ph = player.cycle()
                if ph == Phase.REWIND:
                    _say(f"REWIND to the first frame ({player.rewind_s:.1f} s, staying ACTIVE); "
                         "left click plays again")
                elif ph == Phase.PLAY:
                    _say(f"PLAY {clip.duration_s / args.speed:.1f} s (headset)")
                else:
                    _say(f"headset left click ignored in {player.phase.value}")
            if new and sample.episode_event == EVENT_HEADSET_TOGGLE:
                was = player.phase
                if player.toggle_pause():
                    _say(f"PAUSED at {player.t_s:.2f} s (headset A resumes)" if player.phase == Phase.PAUSED
                         else f"RESUMED at {player.t_s:.2f} s ({was.value} -> {player.phase.value})")
                else:
                    _say(f"headset A ignored in {player.phase.value} (pauses only while playing)")
            event_seq = sample.event_seq if event_seq is None else max(event_seq, sample.event_seq)
        active = True if sub is None else (None if sample is None else sample.fsm == FSM_ACTIVE)
        before = player.phase
        q = player.tick(active)
        if not player.silent:
            now = time.time()
            pub.send(encode_reference(q, seq, timestamp_realtime=now, timestamp_monotonic=time.monotonic(),
                                      retarget_ms=0.0, source_frame_seq=seq, source_age_ms=0.0), zmq.NOBLOCK)
            seq += 1
        ph = player.phase
        if ph != before:
            if ph == Phase.WAIT:
                pose_reported = False
                _say("rewound to the first frame; A plays again")
            elif ph == Phase.LEAD_IN:
                _say(f"ACTIVE: holding the first frame {args.lead_in:.1f} s")
            elif ph == Phase.PLAY:
                _say(f"PLAY {clip.duration_s / args.speed:.1f} s")
            elif ph == Phase.DONE:
                played_once = True
                _say("done: holding the last frame; headset left click = rewind, B = hold, L1 = damp")
            elif ph == Phase.READY:
                _say("at the first frame (ACTIVE): headset left click plays")
            elif before == Phase.WAIT:
                _say("robot is ACTIVE but no activation was seen (tool started while ACTIVE or the stream "
                     "was down): NOT publishing (the policy stays frozen); B (hold), then A plays")
            else:
                _say(f"HALTED at {player.t_s:.2f} s (robot stream lost): holding this frame; no resume, "
                     "B (hold) then A replays")
        if ph == Phase.WAIT and not pose_reported and sample is not None and sample.has_state \
                and sample.fsm == FSM_HOLD:
            e, j = max_pose_error(sample.q, clip.frames[0])
            _say(f"ready: first frame vs robot max joint error {e:.2f} rad ({G1_JOINTS[j]}); A to play")
            pose_reported = True
        moving = (Phase.PLAY, Phase.LEAD_IN, Phase.PAUSED, Phase.REWIND)
        if ph in moving and time.monotonic() - last_status >= 1.0:
            last_status = time.monotonic()
            lag = "-" if sample is None or sample.frame_index is None else str(seq - 1 - sample.frame_index)
            stale = "  REFERENCE STALE" if sample is not None and sample.reference_stale else ""
            _say(f"{ph.value} {player.t_s:5.2f}/{clip.duration_s:.2f} s  window lag {lag} ticks{stale}")
        if args.once and played_once and (sub is None or ph == Phase.WAIT):
            break
        nxt += period
        delay = nxt - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        elif delay < -0.1:
            overruns += 1
            nxt = time.monotonic()
    _say(f"stopped ({seq - 1} frames published, {overruns} overruns, {bad} bad robot stream messages)")
    pub.close()
    if sub is not None:
        sub.close()
    return 0


def add_parser(sub) -> None:
    sp = sub.add_parser("replay", help="replay a recorded HoloRetarget reference into HoloMotion "
                                       "(docs/teleop/holomotion_replay.md)")
    sp.add_argument("mcap", help="episode MCAP written by holodeploy-collect")
    sp.add_argument("--from", dest="from_s", type=float, help="segment start, s since the first message "
                                                              "(default: start of the ACTIVE span)")
    sp.add_argument("--to", dest="to_s", type=float, help="segment end (default: end of the ACTIVE span)")
    sp.add_argument("--speed", type=float, default=1.0, help="0 < speed <= 1 (< 1 = slow motion)")
    sp.add_argument("--lead-in", type=float, default=1.5,
                    help="hold the first frame this long after activation (s); keep above blend_in_s")
    sp.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="reference PUB endpoint (bind)")
    sp.add_argument("--robot-stream", default=DEFAULT_ROBOT_STREAM, help="holodeploy-rs robot stream (FSM gate)")
    sp.add_argument("--no-robot-stream", action="store_true",
                    help="TESTS ONLY: ignore the FSM, play right away")
    sp.add_argument("--once", action="store_true", help="exit after one playback once the robot left ACTIVE")
    sp.add_argument("--info", action="store_true", help="print the episode / segment summary and exit")
    sp.set_defaults(fn=run)
