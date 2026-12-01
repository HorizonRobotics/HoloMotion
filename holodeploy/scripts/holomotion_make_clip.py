#!/usr/bin/env python
"""Synthetic HoloMotion motion clips (npz) for the `holomotion_clip` source.

Writes the HoloMotion offline-motion npz format:
  ref_dof_pos              [T, 29]    joint positions, URDF (= robot) order
  ref_global_translation   [T, 1, 3]  root (pelvis) position, world, m
  ref_global_rotation_quat [T, 1, 4]  root quaternion, xyzw
  fps                      scalar     50

Clips:
  stand     the v1.4.1 default pose (ONNX default_joint_pos), root still
  arm_wave  stand + right arm raised and waving (elbow / shoulder yaw at 1 Hz),
            left arm swinging slightly, 1 s ramps in and out

The standing root height is computed with MuJoCo from the robot MJCF (feet on the
ground, lowest foot collision box at z = 0); fallback 0.793 m.

    .venv/bin/python scripts/holomotion_make_clip.py --out ~/holodeploy_data/holomotion_clips
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 50

# HoloMotion v1.4.1 (model_16200) metadata: joint_names / default_joint_pos, ONNX order
ONNX_NAMES = (
    "left_hip_pitch_joint,right_hip_pitch_joint,waist_yaw_joint,left_hip_roll_joint,right_hip_roll_joint,"
    "waist_roll_joint,left_hip_yaw_joint,right_hip_yaw_joint,waist_pitch_joint,left_knee_joint,right_knee_joint,"
    "left_shoulder_pitch_joint,right_shoulder_pitch_joint,left_ankle_pitch_joint,right_ankle_pitch_joint,"
    "left_shoulder_roll_joint,right_shoulder_roll_joint,left_ankle_roll_joint,right_ankle_roll_joint,"
    "left_shoulder_yaw_joint,right_shoulder_yaw_joint,left_elbow_joint,right_elbow_joint,left_wrist_roll_joint,"
    "right_wrist_roll_joint,left_wrist_pitch_joint,right_wrist_pitch_joint,left_wrist_yaw_joint,right_wrist_yaw_joint"
).split(",")
ONNX_DEFAULT = [
    -0.312, -0.312, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.669, 0.669, 0.2, 0.2, -0.363, -0.363,
    0.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
]


def robot_joint_names() -> list[str]:
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/robots/unitree_g1.yaml").read_text())
    return [j["name"] for j in cfg["joints"]]


def default_pose(names: list[str]) -> np.ndarray:
    d = dict(zip(ONNX_NAMES, ONNX_DEFAULT))
    return np.array([d[n] for n in names])


def stand_height(names: list[str], q: np.ndarray) -> float:
    try:
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robots/unitree_g1/mjcf/g1_29dof_with_hand.xml"))
        dd = mujoco.MjData(m)
        dd.qpos[:] = 0
        dd.qpos[2] = 1.0
        dd.qpos[3] = 1.0
        for n, v in zip(names, q):
            dd.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = v
        mujoco.mj_kinematics(m, dd)
        low = np.inf
        for g in range(m.ngeom):
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if "ankle_roll" in body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                # lowest corner of the (possibly rotated) foot box
                r = dd.geom_xmat[g].reshape(3, 3)
                s = m.geom_size[g]
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            low = min(low, (dd.geom_xpos[g] + r @ (s * [sx, sy, sz]))[2])
        if np.isfinite(low):
            return float(1.0 - low)
    except Exception as e:  # noqa: BLE001 - optional dependency / asset
        print(f"MuJoCo stand height unavailable ({e}); using 0.793 m")
    return 0.793


def smooth(t: np.ndarray, t0: float, t1: float) -> np.ndarray:
    x = np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def make(kind: str, seconds: float, names: list[str]) -> dict[str, np.ndarray]:
    t = np.arange(int(round(seconds * FPS))) / FPS
    q0 = default_pose(names)
    dof = np.repeat(q0[None], len(t), axis=0)
    if kind == "arm_wave":
        j = {n: i for i, n in enumerate(names)}
        ramp = smooth(t, 1.0, 2.0) * (1.0 - smooth(t, seconds - 2.0, seconds - 1.0))
        w = 2 * np.pi * 1.0
        dof[:, j["right_shoulder_pitch_joint"]] += ramp * -1.2
        dof[:, j["right_shoulder_roll_joint"]] += ramp * -0.5
        dof[:, j["right_elbow_joint"]] += ramp * (-0.3 + 0.35 * np.sin(w * t))
        dof[:, j["right_shoulder_yaw_joint"]] += ramp * 0.35 * np.sin(w * t)
        dof[:, j["left_shoulder_pitch_joint"]] += ramp * 0.25 * np.sin(0.5 * w * t)
    elif kind != "stand":
        raise SystemExit(f"unknown clip kind {kind}")
    h = stand_height(names, q0)
    tr = np.zeros((len(t), 1, 3))
    tr[:, 0, 2] = h
    rot = np.zeros((len(t), 1, 4))
    rot[:, 0, 3] = 1.0  # xyzw identity
    return {
        "ref_dof_pos": dof.astype(np.float32),
        "ref_global_translation": tr.astype(np.float32),
        "ref_global_rotation_quat": rot.astype(np.float32),
        "fps": np.array(FPS, dtype=np.float32),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path.home() / "holodeploy_data/holomotion_clips"))
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--kinds", nargs="+", default=["stand", "arm_wave"])
    args = ap.parse_args()
    names = robot_joint_names()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for k in args.kinds:
        d = make(k, args.seconds, names)
        p = out / f"{k}.npz"
        np.savez(p, **d)
        print(f"wrote {p}: {d['ref_dof_pos'].shape[0]} frames, root z {d['ref_global_translation'][0, 0, 2]:.4f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
