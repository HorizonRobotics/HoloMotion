#!/usr/bin/env python
"""Stand-walk gait library for the HoloMotion ``stand`` sub-mode (offline, SONIC planner).

The HoloMotion controller walks in its stand sub-mode by playing back a cyclic gait
(``stand_walk`` in the controller config). This script generates that gait library
offline with the SONIC kinematic planner (``planner_sonic.onnx`` V2): for each of
8 walking directions (heading frame, 45 deg apart, 0 = forward, 90 = left) the
planner walks at the direction's maximum speed (ellipse of ``--max-vx`` /
``--max-vx-back`` / ``--max-vy``) with a fixed facing. One steady gait cycle (left
foot liftoff to left foot liftoff, MuJoCo forward kinematics) is cut out, made
periodic and resampled to ``--samples`` phase samples. All clips start at the same
phase, so the controller can blend neighbouring directions sample by sample.

Per clip (YAML, robot joint order):
  angle_deg  walking direction, heading frame
  period_s   cycle duration
  velocity   mean root velocity [vx, vy], heading frame, m/s
  q          [N][29] joint positions
  root       [N][3]  root offset, heading frame: xy minus the mean drift,
                     z minus the planner's standing height
  yaw        [N]     root yaw minus the mean heading
  tilt       [N][2]  root roll / pitch as a rotation vector (x, y), yaw removed

Turning in place (``turn``) is synthesised, since the planner turns in place by sliding
the feet: a per-leg MuJoCo IK table of leg joint offsets from the stand pose over (foot
heading about the pelvis axis relative to the pelvis, phase); the runtime keeps each foot's
heading (gait.rs). Left swing on ``[0, swing)``, right on ``[0.5, 0.5 + swing)`` (left
liftoff at phase 0, like the walking clips); the feet lift ``--turn-lift`` and the pelvis
sways toward the stance foot. The pelvis (IK and root z) is at the forward walking clip's
mean pelvis height above the feet (gait.rs ramps it in from the stand pose).

    .venv/bin/python scripts/holomotion_make_gait.py \
        --planner models/sonic_planner_v2/planner_sonic.onnx \
        --out assets/gaits/holomotion_stand_walk.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from humanoid_deploy.controllers.sonic.planner import ReplanPolicy, SonicPlanner  # noqa: E402
from humanoid_deploy.controllers.sonic.timeline import MotionTimeline  # noqa: E402
from humanoid_deploy.core.types import LocomotionCommand  # noqa: E402
from holomotion_make_clip import default_pose, robot_joint_names  # noqa: E402

FPS = 50
MJCF = ROOT / "assets/robots/unitree_g1/mjcf/g1_29dof_with_hand.xml"


def yaw_of(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w0, x0, y0, z0 = np.moveaxis(a, -1, 0)
    w1, x1, y1, z1 = np.moveaxis(b, -1, 0)
    return np.stack([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                     w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1], -1)


def rollout(planner: SonicPlanner, q0: np.ndarray, cmd_at, seconds: float):
    """Play the planner like the SONIC controller (10 Hz replanning decisions)."""
    tl = MotionTimeline(FPS)
    tl.set_clip(planner.run(planner.initial_context(q0), LocomotionCommand()))
    replan = ReplanPolicy(0.1)
    replan.last = LocomotionCommand()
    jp, rp, rq = [], [], []
    for k in range(int(seconds * FPS)):
        cmd = cmd_at(k / FPS)
        if k % 5 == 0 and replan(cmd):
            g = tl.frame + planner.look_ahead
            tl.splice(planner.run(planner.context_from_timeline(tl, g), cmd), g)
        j, _, p, q = tl.sample(1, 1)
        jp.append(j[0])
        rp.append(p[0])
        rq.append(q[0] / np.linalg.norm(q[0]))
        tl.advance()
    return np.array(jp), np.array(rp), np.array(rq)


class Feet:
    def __init__(self, names: list[str]) -> None:
        import mujoco

        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(MJCF))
        self.d = mujoco.MjData(self.m)
        jid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.adr = [self.m.jnt_qposadr[jid(n)] for n in names]
        bid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.bodies = [bid("left_ankle_roll_link"), bid("right_ankle_roll_link")]

    def heights(self, jp, rp, rq) -> np.ndarray:
        out = np.empty((len(jp), 2))
        for i, (j, p, q) in enumerate(zip(jp, rp, rq)):
            self.d.qpos[:] = 0
            self.d.qpos[:3], self.d.qpos[3:7] = p, q
            self.d.qpos[self.adr] = j
            self.mj.mj_kinematics(self.m, self.d)
            out[i] = [self.d.xpos[b][2] for b in self.bodies]
        return out


class LegIK:
    """Damped least squares on the 6 leg joints for both ankle-roll link poses."""

    LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")

    def __init__(self, feet: Feet, names: list[str]) -> None:
        self.f, m = feet, feet.m
        self.legs = [[names.index(f"{s}_{j}_joint") for j in self.LEGS] for s in ("left", "right")]
        jid = lambda n: feet.mj.mj_name2id(m, feet.mj.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.dofs = [[m.jnt_dofadr[jid(names[i])] for i in leg] for leg in self.legs]

    def fk(self, q: np.ndarray, root: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        d = self.f.d
        d.qpos[:] = 0
        d.qpos[:3], d.qpos[3] = root, 1.0
        d.qpos[self.f.adr] = q
        self.f.mj.mj_kinematics(self.f.m, d)
        return [(d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b in self.f.bodies]

    def solve(self, q: np.ndarray, root: np.ndarray, targets) -> np.ndarray:
        mj, m, d = self.f.mj, self.f.m, self.f.d
        q = q.copy()
        for _ in range(100):
            poses, err = self.fk(q, root), 0.0
            mj.mj_comPos(m, d)
            for (p, r), (tp, tr), b, leg, dofs in zip(poses, targets, self.f.bodies, self.legs, self.dofs):
                e = np.concatenate([tp - p, 0.5 * sum(np.cross(r[:, i], tr[:, i]) for i in range(3))])
                err = max(err, float(np.abs(e).max()))
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mj.mj_jacBody(m, d, jp, jr, b)
                J = np.vstack([jp, jr])[:, dofs]
                q[leg] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            if err < 1e-5:
                break
        if err > 1e-3:
            raise SystemExit(f"leg IK did not converge (error {err:.4f})")
        return q


def walk_height(feet: Feet, q0: np.ndarray, clip: dict) -> float:
    """Mean pelvis height above the lower foot of a clip relative to the stand pose."""
    up = lambda q, p, r: p[:, 2] - feet.heights(q, p, r).min(1)  # noqa: E731
    z = np.array(clip["root"])[:, 2]
    t = np.array(clip["tilt"])
    ang = np.linalg.norm(t, axis=1, keepdims=True)
    rq = np.concatenate([np.cos(ang / 2), np.sinc(ang / 2 / np.pi) / 2 * t, 0 * ang], 1)
    walk = up(np.array(clip["q"]), np.stack([0 * z, 0 * z, 1.0 + z], 1), rq)
    stand = up(q0[None], np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0, 0, 0]]))
    return float(walk.mean() - stand[0])


def turn_table(ik: LegIK, names: list[str], q0: np.ndarray, args, dz: float) -> dict:
    """In-place turn stepping table (see the module docstring), heading frame."""
    n, s = args.samples, args.turn_swing
    z0 = 0.8
    nominal = ik.fk(q0, np.array([0.0, 0.0, z0]))
    theta = np.round(np.arange(-args.turn_theta, args.turn_theta + 1e-9, args.turn_theta_step), 6)
    ph = np.arange(n) / n
    # zero at the double-support midpoints (s + 0.5) / 2 and + 0.5, toward the stance foot
    sway = -args.turn_sway * np.cos(2 * np.pi * (ph - s / 2))
    dq = np.empty((2, len(theta), n, 6))
    for ti, th in enumerate(theta):
        c, si = np.cos(th), np.sin(th)
        R = np.array([[c, -si, 0.0], [si, c, 0.0], [0.0, 0.0, 1.0]])
        qk = q0.copy()
        for k in range(n):
            targets = []
            for a, (p, r) in zip((0.0, 0.5), nominal):
                tp = R @ (p - [0.0, 0.0, z0]) + [0.0, 0.0, z0]
                u = ((ph[k] - a) % 1.0) / s
                if u < 1:
                    tp[2] += args.turn_lift * np.sin(np.pi * u) ** 2
                targets.append((tp, R @ r))
            qk = ik.solve(qk, np.array([0.0, sway[k], z0 + dz]), targets)
            for f, leg in enumerate(ik.legs):
                dq[f, ti, k] = qk[leg] - q0[leg]
    legs = {side: {"joints": [names[i] for i in leg], "dq": dq[f]} for f, (side, leg) in
            enumerate(zip(("left", "right"), ik.legs))}
    return {"period_s": float(args.turn_period), "swing": float(s), "theta": theta,
            "root": np.stack([0 * sway, sway, 0 * sway + dz], 1), **legs}


def liftoffs(z: np.ndarray, lift: float) -> np.ndarray:
    up = (z > z.min() + lift).astype(int)
    return np.where(np.diff(up) == 1)[0] + 1


def gait_cycles(feet_z: np.ndarray, start: int, lift: float) -> list[slice]:
    """Steady left-liftoff to left-liftoff cycles with exactly one right liftoff inside."""
    on_l = liftoffs(feet_z[start:, 0], lift) + start
    on_r = liftoffs(feet_z[start:, 1], lift) + start
    cycles = [slice(a, b) for a, b in zip(on_l[:-1], on_l[1:]) if ((on_r > a) & (on_r < b)).sum() == 1]
    if not cycles:
        raise SystemExit(f"no regular gait cycle found (left liftoffs {on_l}, right {on_r})")
    return cycles


def periodic(x: np.ndarray) -> np.ndarray:
    """T + 1 frames (last = first of the next cycle) -> T frames, endpoint jump removed linearly."""
    t = (np.arange(len(x) - 1) / (len(x) - 1)).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[:-1] - t * (x[-1] - x[0])


def resample(x: np.ndarray, n: int) -> np.ndarray:
    """Periodic linear resampling of T frames to n phase samples."""
    t = len(x)
    s = np.arange(n) * t / n
    i0 = np.floor(s).astype(int) % t
    i1 = (i0 + 1) % t
    w = (s - np.floor(s)).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[i0] * (1 - w) + x[i1] * w


def rotvec_xy(q: np.ndarray) -> np.ndarray:
    """Tilt quaternion (yaw removed) -> rotation vector x, y."""
    q = q * np.where(q[:, :1] < 0, -1.0, 1.0)
    ang = 2 * np.arccos(np.clip(q[:, 0], -1, 1))
    s = np.sqrt(np.maximum(1 - q[:, 0] ** 2, 1e-12))
    return (q[:, 1:3] / s[:, None]) * ang[:, None]


def cycle_arrays(jp, rp, rq, yaw, sl: slice, z_stand: float):
    """One cycle (T + 1 frames) in the heading frame -> (arrays, velocity)."""
    end, T = sl.stop, sl.stop - sl.start
    heading = float(yaw[sl].mean())
    c, s = np.cos(-heading), np.sin(-heading)
    xy = (rp[sl.start:end + 1, :2] - rp[sl.start, :2]) @ np.array([[c, -s], [s, c]]).T
    vel = xy[-1] / (T / FPS)
    t = np.arange(T + 1) / FPS
    root = np.concatenate([xy - t[:, None] * vel[None], rp[sl.start:end + 1, 2:3] - z_stand], 1)
    yaw_c = yaw[sl.start:end + 1]
    yaw_res = yaw_c - (yaw_c[0] + (yaw_c[-1] - yaw_c[0]) * t / t[-1])
    qy_inv = np.stack([np.cos(yaw_c / 2), 0 * yaw_c, 0 * yaw_c, -np.sin(yaw_c / 2)], -1)
    tilt = rotvec_xy(quat_mul(qy_inv, rq[sl.start:end + 1]))
    return dict(q=jp[sl.start:end + 1], root=root, yaw=yaw_res, tilt=tilt), vel


def make_clip(planner, feet, q0, angle_deg: float, target: float, args) -> dict:
    """Clip closest to ``target`` m/s; the planner command is rescaled by target / measured."""
    speed, best = target, None
    for _ in range(args.calibrate + 1):
        clip = walk_clip(planner, feet, q0, angle_deg, speed, args)
        got = max(float(np.hypot(*clip["velocity"])), 1e-3)
        if best is None or abs(got - target) < abs(np.hypot(*best["velocity"]) - target):
            best = clip
        speed *= target / got
    return best


def walk_clip(planner, feet, q0, angle_deg: float, speed: float, args) -> dict:
    th = np.deg2rad(angle_deg)
    move = (float(np.cos(th)), float(np.sin(th)), 0.0)
    walk = LocomotionCommand(mode=args.mode, movement=move, facing=(1.0, 0.0, 0.0), speed=speed)
    idle = LocomotionCommand()
    jp, rp, rq = rollout(planner, q0, lambda t: idle if t < args.idle_s else walk, args.seconds)
    z_stand = float(rp[: int(args.idle_s * FPS), 2].mean())
    fz = feet.heights(jp, rp, rq)
    cycles = gait_cycles(fz, int((args.idle_s + args.settle_s) * FPS), args.lift)
    yaw = np.unwrap(yaw_of(rq))
    parts, vels = [], []
    for sl in cycles:
        arrays, vel = cycle_arrays(jp, rp, rq, yaw, sl, z_stand)
        parts.append({k: resample(periodic(v), args.samples) for k, v in arrays.items()})
        vels.append(vel)
    # phase-normalised mean over the steady cycles
    out = {k: np.mean([p[k] for p in parts], 0) for k in parts[0]}
    out["yaw"] -= out["yaw"].mean()
    spread = float(np.mean([np.abs(p["q"] - out["q"]).mean() for p in parts]))
    vel = np.mean(vels, 0)
    period = float(np.mean([(c.stop - c.start) / FPS for c in cycles]))
    span = slice(cycles[0].start, cycles[-1].stop)
    lift_l, lift_r = float(np.ptp(fz[span, 0])), float(np.ptp(fz[span, 1]))
    print(f"  {angle_deg:5.1f} deg cmd {speed:.2f} m/s -> v [{vel[0]:+.3f} {vel[1]:+.3f}] |v| "
          f"{np.hypot(*vel):.3f}  period {period:.2f} s ({len(cycles)} cycles, spread {spread:.3f} rad)  "
          f"foot lift L {lift_l:.3f} R {lift_r:.3f} m  stand z {z_stand:.3f}", flush=True)
    return {"angle_deg": float(angle_deg), "period_s": round(period, 4),
            "velocity": [round(float(v), 4) for v in vel], **out}


def ellipse_speed(th: float, vx_f: float, vx_b: float, vy: float) -> float:
    vx = vx_f if np.cos(th) >= 0 else vx_b
    return float(1.0 / np.hypot(np.cos(th) / vx, np.sin(th) / vy))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planner", default=str(ROOT / "models/sonic_planner_v2/planner_sonic.onnx"))
    ap.add_argument("--out", default=str(ROOT / "assets/gaits/holomotion_stand_walk.yaml"))
    ap.add_argument("--max-vx", type=float, default=0.6, help="forward speed of the 0 deg clip, m/s")
    ap.add_argument("--max-vx-back", type=float, default=0.6, help="backward speed of the 180 deg clip, m/s")
    ap.add_argument("--max-vy", type=float, default=0.4, help="sideways speed of the 90 / 270 deg clips, m/s")
    ap.add_argument("--mode", type=int, default=1, help="SONIC locomotion mode (1 slow walk)")
    ap.add_argument("--samples", type=int, default=64, help="phase samples per cycle")
    ap.add_argument("--seconds", type=float, default=16.0)
    ap.add_argument("--idle-s", type=float, default=2.0)
    ap.add_argument("--settle-s", type=float, default=3.0, help="skip after the walk starts")
    ap.add_argument("--lift", type=float, default=0.02, help="foot liftoff threshold, m")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--turn-period", type=float, default=1.0, help="turn cycle duration, s")
    ap.add_argument("--turn-swing", type=float, default=0.4, help="swing fraction of the turn cycle per foot")
    ap.add_argument("--turn-lift", type=float, default=0.12, help="turn step height, m")
    ap.add_argument("--turn-sway", type=float, default=0.04, help="turn pelvis sway, m")
    ap.add_argument("--turn-theta", type=float, default=0.6, help="turn table foot heading range +-, rad")
    ap.add_argument("--turn-theta-step", type=float, default=0.1, help="turn table foot heading step, rad")
    ap.add_argument("--calibrate", type=int, default=2, help="speed calibration rollouts per direction")
    args = ap.parse_args()

    import yaml

    names = robot_joint_names()
    q0 = default_pose(names)
    planner = SonicPlanner(args.planner, "cpu", seed=args.seed)
    feet = Feet(names)
    sha = hashlib.sha256(Path(args.planner).read_bytes()).hexdigest()
    clips = []
    for k in range(8):
        th = k * np.pi / 4
        clips.append(make_clip(planner, feet, q0, k * 45.0, ellipse_speed(th, args.max_vx, args.max_vx_back,
                                                                          args.max_vy), args))
    ik = LegIK(feet, names)
    dz = walk_height(feet, q0, clips[0])
    print(f"  turn at the forward walking height: pelvis {dz:+.4f} m")
    turn = turn_table(ik, names, q0, args, dz)
    rnd = lambda a, d=4: np.round(np.asarray(a, float), d).tolist()  # noqa: E731
    doc = {
        "format": "holodeploy.holomotion_gait/1",
        "generator": "scripts/holomotion_make_gait.py",
        "planner_sha256": sha,
        "joint_names": names,
        "samples": args.samples,
        "clips": [{**c, "q": rnd(c["q"]), "root": rnd(c["root"]), "yaw": rnd(c["yaw"]),
                   "tilt": rnd(c["tilt"])} for c in clips],
        "turn": {**turn, "theta": rnd(turn["theta"]), "root": rnd(turn["root"]),
                 **{side: {**turn[side], "dq": rnd(turn[side]["dq"])} for side in ("left", "right")}},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# HoloMotion stand-walk gait library ({doc['format']}), generated by\n"
              f"# {doc['generator']} from the SONIC planner V2 (sha256 {sha[:16]}...).\n"
              f"# Do not edit by hand: regenerate.\n")
    out.write_text(header + yaml.safe_dump(doc, default_flow_style=None, sort_keys=False, width=1 << 16))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
