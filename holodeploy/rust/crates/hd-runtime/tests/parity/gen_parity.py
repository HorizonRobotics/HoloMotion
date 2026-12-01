"""Generate Python reference decisions for the hd-runtime parity test.

    .venv/bin/python rust/crates/hd-runtime/tests/parity/gen_parity.py

Writes ``parity.json`` next to this file: randomised FSM / safety / arbiter
inputs together with the outputs of the Python implementation, plus a lockstep
``ControlLoop`` run (NullHAL in lockstep, mock controller, scripted source, fake
recorder). ``tests/parity.rs`` replays the same inputs through the Rust port.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from holodeploy.commands.arbiter import CommandArbiter
from holodeploy.commands.scripted import ScriptedSource
from holodeploy.commands.source import CommandSource, SourceOutput
from holodeploy.controllers.base import Controller, ControllerInfo
from holodeploy.core.types import CommandFrame, JointCommand, LocomotionCommand, Pose, RobotState
from holodeploy.hal.null import NullHAL
from holodeploy.robots.spec import load_robot
from holodeploy.runtime.fsm import RobotFSM
from holodeploy.runtime.loop import ControlLoop
from holodeploy.runtime.safety import SafetySupervisor

OUT = Path(__file__).with_name("parity.json")
rng = np.random.default_rng(1234)
f32 = lambda x: [float(v) for v in np.asarray(x, np.float32).ravel()]  # noqa: E731
g1 = load_robot("robots/unitree_g1_backpack.yaml")
N = g1.num_joints


def tr_json(tr):
    return None if tr is None else [tr.src.name, tr.dst.name, tr.reason]


# ------------------------------------------------------------------ FSM
def gen_fsm():
    f = RobotFSM(stand_duration_s=1.0, estop_damping_s=2.0)
    ops, now = [], 0.0
    evs = ["standup", "activate", "hold", "damp", "estop", "zero_torque", "bogus"]
    for _ in range(600):
        now += float(rng.choice([0.0, 0.1, 0.4, 0.9, 1.3]))
        k = rng.random()
        if k < 0.6:
            ev = str(rng.choice(evs))
            ok = bool(rng.random() < 0.7)
            tr = f.handle(ev, now, can_activate=ok, activate_block_reason="why")
            op = {"op": "handle", "event": ev, "now": now, "ok": ok}
        elif k < 0.9:
            tr = f.tick(now)
            op = {"op": "tick", "now": now}
        else:
            tr = f.fault(now, "boom")
            op = {"op": "fault", "now": now}
        op["mode"] = f.mode.name
        op["tr"] = tr_json(tr)
        ops.append(op)
    return {"ops": ops, "history": [tr_json(t) for t in f.history]}


# ------------------------------------------------------------------ safety
def rand_quat(scale):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = rng.random() * scale
    return np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis])


def gen_safety():
    s = SafetySupervisor(g1, {"max_target_step_rad": 0.3, "position_limit_margin": 0.05})
    checks = []
    for _ in range(300):
        q = g1.stand_q + rng.normal(size=N) * 0.2
        dq = rng.normal(size=N) * rng.choice([1.0, 20.0, 40.0])
        quat = rand_quat(rng.choice([0.3, 1.5, 3.0]))
        gyro = rng.normal(size=3)
        if rng.random() < 0.05:
            q[rng.integers(N)] = np.nan
        if rng.random() < 0.03:
            gyro[0] = np.inf
        stamp = 0
        now = int(rng.choice([0, 50_000_000, 99_000_000, 150_000_000, 1_234_567_890]))
        active = bool(rng.random() < 0.6)
        st = RobotState(stamp_ns=stamp, q=np.asarray(f32(q), np.float32), dq=np.asarray(f32(dq), np.float32),
                        tau=np.zeros(N, np.float32), base_quat_wxyz=np.asarray(f32(quat), np.float32),
                        base_gyro=np.asarray(f32(gyro), np.float32), base_acc=np.zeros(3, np.float32))
        rep = s.check_state(st, now, active=active)
        checks.append({"q": [None if np.isnan(v) else v for v in f32(q)], "dq": f32(dq), "quat": f32(quat),
                       "gyro": [None if np.isinf(v) else v for v in f32(gyro)], "now": now,
                       "active": active, "fault": rep.fault})
    filt = []
    s.reset()
    for i in range(200):
        sq = g1.stand_q + rng.normal(size=N) * 0.05
        q = sq + rng.normal(size=N) * rng.choice([0.05, 0.3, 1.0])
        kp = rng.choice([0.0, 50.0, 600.0], size=N)
        kd = rng.choice([0.0, 2.0, 80.0, -1.0], size=N)
        if rng.random() < 0.05:
            q[3] = np.nan
        if i == 100:
            s.reset()
            filt.append({"reset": True})
        st = RobotState(stamp_ns=0, q=np.asarray(f32(sq), np.float32), dq=np.zeros(N, np.float32),
                        tau=np.zeros(N, np.float32), base_quat_wxyz=np.array([1, 0, 0, 0], np.float32),
                        base_gyro=np.zeros(3, np.float32), base_acc=np.zeros(3, np.float32))
        cmd = JointCommand(q=np.asarray(q, np.float64), kp=kp.astype(np.float64), kd=kd.astype(np.float64))
        out, rep = s.filter_command(cmd, st)
        filt.append({"state_q": f32(sq), "q": [None if np.isnan(v) else float(v) for v in q],
                     "kp": [float(v) for v in kp], "kd": [float(v) for v in kd],
                     "out_q": [float(v) for v in out.q], "out_kp": [float(v) for v in out.kp],
                     "out_kd": [float(v) for v in out.kd], "clamped": rep.clamped_joints,
                     "fault": rep.fault})
    return {"overrides": {"max_target_step_rad": 0.3, "position_limit_margin": 0.05},
            "checks": checks, "filter": filt}


# ------------------------------------------------------------------ arbiter
def rand_frame(name):
    fr = {"source": name, "mode": str(rng.choice(["g1", "teleop"])), "vr": None, "velocity": None,
          "loco_mode": None, "joint_reference": None, "upper_body_position": None}
    if rng.random() < 0.7:
        pos = rng.normal(size=9) * 0.3
        quats = np.concatenate([rand_quat(2.5) for _ in range(3)])
        fr["vr"] = f32(np.concatenate([pos, quats]))
    if rng.random() < 0.6:
        fr["velocity"] = f32(rng.normal(size=3))
    if rng.random() < 0.8:
        fr["loco_mode"] = int(rng.integers(0, 4))
    if rng.random() < 0.5:
        fr["joint_reference"] = np.asarray(f32(rng.normal(size=6)), np.float64).reshape(
            (2, 3) if rng.random() < 0.8 else (3, 2)).tolist()
    if rng.random() < 0.5:
        fr["upper_body_position"] = f32(rng.normal(size=17))
    return fr


def to_frame(fr):
    if fr is None:
        return None
    f = CommandFrame(source=fr["source"], mode=fr["mode"])
    if fr["vr"] is not None:
        a = np.asarray(fr["vr"], np.float32)
        p, q = a[:9].reshape(3, 3), a[9:].reshape(3, 4)
        f.vr_3point = {k: Pose(p[i], q[i]) for i, k in enumerate(("left_wrist", "right_wrist", "head"))}
    if fr["velocity"] is not None:
        f.velocity = np.asarray(fr["velocity"], np.float32)
    if fr["loco_mode"] is not None:
        f.locomotion = LocomotionCommand(mode=fr["loco_mode"])
    if fr["joint_reference"] is not None:
        f.joint_reference = np.asarray(fr["joint_reference"], np.float32)
    if fr["upper_body_position"] is not None:
        f.extras["upper_body_position"] = np.asarray(fr["upper_body_position"], np.float64)
    return f


def from_frame(f):
    vr = None
    if f.vr_3point is not None:
        ks = ("left_wrist", "right_wrist", "head")
        vr = [float(x) for k in ks for x in f.vr_3point[k].pos] + [
            float(x) for k in ks for x in f.vr_3point[k].quat_wxyz]
    return {
        "source": f.source, "mode": f.mode, "vr": vr,
        "velocity": None if f.velocity is None else [float(x) for x in f.velocity],
        "loco_mode": None if f.locomotion is None else int(f.locomotion.mode),
        "joint_reference": None if f.joint_reference is None else np.asarray(f.joint_reference, np.float64).tolist(),
        "upper_body_position": None if f.extras.get("upper_body_position") is None
        else [float(x) for x in f.extras["upper_body_position"]],
    }


class Fake(CommandSource):
    def __init__(self, name, role):
        super().__init__(name, {})
        self.role = role

    def poll(self, state, now_ns):
        return SourceOutput()


def gen_arbiter():
    srcs = [("h1", "human"), ("h2", "human"), ("p", "policy")]
    cfgs = [
        {"mode": "dagger", "takeover": "both", "blend_s": 0.3},
        {"mode": "dagger", "takeover": "event", "blend_s": 0.5},
        {"mode": "dagger", "takeover": "engaged", "blend_s": 0.0},
        {"mode": "policy", "blend_s": 0.2},
        {"mode": "teleop", "human_priority": ["h2"], "blend_s": 0.25},
    ]
    cases = []
    for cfg in cfgs:
        arb = CommandArbiter(cfg, {n: Fake(n, r) for n, r in srcs})
        steps, now = [], 0
        for _ in range(250):
            now += int(rng.choice([20_000_000, 50_000_000, 100_000_000]))
            outs_j = []
            outs = {}
            for n, _ in srcs:
                fr = rand_frame(n) if rng.random() < 0.8 else None
                ev = [str(e) for e in rng.choice(["takeover", "handback", "takeover_toggle", "standup"],
                                                 size=int(rng.random() < 0.15))]
                o = {"frame": fr, "active": bool(rng.random() < 0.6), "engaged": bool(rng.random() < 0.3),
                     "events": ev, "info": {"k": n} if rng.random() < 0.2 else {}}
                outs_j.append(o)
                outs[n] = SourceOutput(frame=to_frame(fr), events=list(ev), active=o["active"],
                                       engaged=o["engaged"], info=dict(o["info"]))
            if rng.random() < 0.1:  # a source missing from the dict entirely
                del outs["h1"]
                outs_j[0] = None
            d = arb.decide(outs, now)
            steps.append({"now": now, "outs": outs_j, "decision": {
                "frame": from_frame(d.frame), "actor": d.actor, "intervention": bool(d.intervention),
                "blend_alpha": float(d.blend_alpha), "policy_available": bool(d.policy_available),
                "events": d.events, "human_source": None if d.human is None else d.human.source,
                "policy_source": None if d.policy is None else d.policy.source,
                "info": {k: v for k, v in d.info.items()},
            }})
        cases.append({"cfg": cfg, "sources": srcs, "steps": steps})
    return cases


# ------------------------------------------------------------------ loop
class LockstepNull(NullHAL):
    lockstep = True

    def __init__(self, spec):
        super().__init__(spec)
        self.t = 0
        self.modes = []

    def read_state(self):
        st = super().read_state()
        st.stamp_ns = self.t
        return st

    def step(self, dt):
        self.t += int(round(dt * 1e9))

    def notify_mode(self, mode):
        self.modes.append(mode)


class Mock(Controller):
    kind = "mock"

    def __init__(self, robot, default_q):
        super().__init__(robot, {"name": "mock"})
        self._info = ControllerInfo(name="mock", kind="mock", control_hz=50.0, default_q=default_q,
                                    kp=robot.stand_kp, kd=robot.stand_kd)
        self.fail = False
        self.resets = 0

    @property
    def info(self):
        return self._info

    def reset(self, state):
        self.resets += 1

    def step(self, state, frame):
        if self.fail:
            raise RuntimeError("injected controller failure")
        return JointCommand(q=self._info.default_q.copy(), kp=self._info.kp, kd=self._info.kd)


class FakeRec:
    def __init__(self):
        self.recording = False
        self.episodes = []  # [task, outcome, ticks]
        self.last = None
        self.events = []

    def start(self, mode=None, **meta):
        if not self.recording:
            self.recording = True
            self.episodes.append({"task": meta.get("task"), "mode": mode, "outcome": None, "ticks": 0,
                                  "actors": [], "interventions": 0, "fsm": []})
        return f"ep{len(self.episodes) - 1:04d}"

    def stop(self, outcome=None):
        if not self.recording:
            return None
        self.recording = False
        self.episodes[-1]["outcome"] = outcome
        self.last = self.episodes[-1]
        return SimpleNamespace(episode_id=f"ep{len(self.episodes) - 1:04d}")

    def label_last(self, outcome):
        if self.last is not None:
            self.last["outcome"] = outcome

    def record(self, tick):
        e = self.episodes[-1]
        e["ticks"] += 1
        e["actors"].append(int(tick["arbiter"]["actor"]))
        e["interventions"] += int(tick["arbiter"]["intervention"])
        e["fsm"].append(int(tick["fsm"]))

    def log_event(self, kind, **data):
        self.events.append([kind, {k: str(v) for k, v in data.items()}])

    def close(self):
        pass


LOOP_STEPS = [
    {"t": 0.1, "events": ["standup"]},
    {"t": 3.5, "events": ["activate", "episode_start"]},
    {"t": 4.0, "locomotion": {"mode": 2, "movement": [1, 0, 0]}},
    {"t": 5.0, "events": ["hold"]},
    {"t": 8.6, "events": ["activate", "reinit_heading"]},
    {"t": 9.0, "events": ["takeover"], "active": True},
    {"t": 9.5, "events": ["handback"]},
    {"t": 11.0, "events": ["episode_start"]},
    {"t": 14.0, "events": ["damp"]},
    {"t": 14.5, "events": ["standup"]},
    {"t": 18.0, "events": ["activate", "episode_toggle"]},
]
POLICY_STEPS = [{"t": 0.0, "locomotion": {"mode": 1}, "active": True}]
FAIL_TICKS = (600, 603)  # controller raises for ticks [600, 603) (t = 12.0 s)
LOOP_TICKS = 1100
KNEE_OFFSET = 0.3


def gen_loop():
    default_q = g1.stand_q.astype(np.float32).copy()
    default_q[3] += KNEE_OFFSET
    hal = LockstepNull(g1)
    ctrl = Mock(g1, default_q)
    sources = {"script": ScriptedSource("script", {"role": "human", "steps": LOOP_STEPS}),
               "learner": ScriptedSource("learner", {"role": "policy", "steps": POLICY_STEPS})}
    arb = CommandArbiter({"mode": "dagger", "takeover": "event", "blend_s": 0.2}, sources)
    rec = FakeRec()
    loop = ControlLoop(g1, hal, ctrl, sources, arb, recorder=rec,
                       cfg={"verbose": False, "activate_max_error_rad": 0.5})
    ticks = []
    for i in range(LOOP_TICKS):
        ctrl.fail = FAIL_TICKS[0] <= i < FAIL_TICKS[1]
        if i == 700:
            loop.post_event("episode_start", task="posted")
        if i == 760:
            loop.post_event("episode_stop", outcome="success")
        if i == 770:
            loop.post_event("episode_discard")
        loop.tick()
        c = loop.last_cmd
        d = loop.last_decision
        ticks.append({"fsm": int(loop.fsm.mode), "q": None if c is None else [float(x) for x in c.q],
                      "kp0": None if c is None else float(c.kp[0]), "actor": d.actor,
                      "alpha": float(d.blend_alpha), "intervention": bool(d.intervention)})
    return {"steps": LOOP_STEPS, "policy_steps": POLICY_STEPS, "fail_ticks": list(FAIL_TICKS),
            "knee_offset": KNEE_OFFSET, "n_ticks": LOOP_TICKS, "ticks": ticks,
            "transitions": loop.stats.transitions, "last_fault": loop.stats.last_fault,
            "hal_modes": hal.modes, "resets": ctrl.resets, "episodes": rec.episodes,
            "events": rec.events}


if __name__ == "__main__":
    data = {"fsm": gen_fsm(), "safety": gen_safety(), "arbiter": gen_arbiter(), "loop": gen_loop()}
    OUT.write_text(json.dumps(data, allow_nan=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
