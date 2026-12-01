#!/usr/bin/env python
"""Golden observations / actions for the Rust `holomotion_motion` controller.

Runs the *canonical* HoloMotion v1.4.1 actor-observation kernel (extracted with
`git show v1.4.1:...` from a HoloMotion checkout into a temp dir; the checkout is not
modified) on synthetic 13-frame reference windows + robot states, captures the
yaw alignment like the tag's `ObservationEvaluator.begin_motion_yaw_alignment`, and
runs the motion ONNX (onnxruntime CPU) with the KV-cache loop of the tag's
`policy_runtime.py`. Writes `rust/crates/hd-controllers/tests/golden/data/holomotion_v141.json`.

Needs torch + warp (Warp runs on the CPU here) + onnxruntime, e.g.

    ~/ws/loco-manip/robot-locomanip/.venv-simple-main/bin/python scripts/holomotion_golden.py \
        --holomotion ~/ws/holomotion --model models/holomotion_v141/model_16200.onnx

Scenarios (20 steps each):
  yawed_walk   root walks + turns, reference yaw 1.0 rad vs robot yaw -2.0 rad (alignment)
  tilt_signs   tilted reference/robot, random quaternion sign flips, slightly non-unit quats
  freeze       like yawed_walk, but from step 10 on the source sends no window: the
               controller freezes (all 13 rows = last current qpos) and keeps inferring
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rust/crates/hd-controllers/tests/golden/data/holomotion_v141.json"
TAG = "v1.4.1"
KERNEL_FILES = {
    "holomotion/src/motion_tracking/actor_observation.py": "hm_kernel/actor_observation.py",
    "holomotion/src/motion_tracking/reference_observation.py": "hm_kernel/reference_observation.py",
    "deployment/unitree_g1_ros2_29dof/src/humanoid_policy/observation_evaluator.py": "humanoid_policy/observation_evaluator.py",
    "deployment/unitree_g1_ros2_29dof/src/humanoid_policy/offline_motion_reference.py": "humanoid_policy/offline_motion_reference.py",
    "deployment/unitree_g1_ros2_29dof/src/humanoid_policy/motion_clip_library.py": "humanoid_policy/motion_clip_library.py",
}
STEPS = 20
WINDOW = 13


def extract(holomotion: Path, dst: Path) -> None:
    for src, rel in KERNEL_FILES.items():
        text = subprocess.run(
            ["git", "-C", str(holomotion), "show", f"{TAG}:{src}"], check=True, capture_output=True, text=True
        ).stdout
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (dst / "hm_kernel/__init__.py").write_text("")
    (dst / "humanoid_policy/__init__.py").write_text("")
    # HoloRetarget is not needed for the kernel; only its schema constants are imported
    (dst / "holoretarget").mkdir(exist_ok=True)
    (dst / "holoretarget/__init__.py").write_text("")
    (dst / "holoretarget/schema.py").write_text("DOF_POS_DIM = 29\nQPOS_DIM = 3 + 4 + DOF_POS_DIM\n")


def robot_joint_names() -> list[str]:
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/robots/unitree_g1.yaml").read_text())
    return [j["name"] for j in cfg["joints"]]


def quat_from_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return np.array(
        [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
    )


def make_scenario(name: str, rng, default_robot: np.ndarray):
    n_frames = STEPS + WINDOW
    t = np.arange(n_frames) / 50.0
    traj = np.zeros((n_frames, 36))
    if name in ("yawed_walk", "freeze"):
        yaw = 1.0 + 0.3 * t
        traj[:, 0] = 0.5 * t * np.cos(yaw)
        traj[:, 1] = 0.5 * t * np.sin(yaw) + 2.0
        traj[:, 2] = 0.78 + 0.02 * np.sin(2 * np.pi * 1.5 * t)
        for k in range(n_frames):
            traj[k, 3:7] = quat_from_rpy(0.05 * np.sin(3 * t[k]), 0.08 * np.cos(2 * t[k]), yaw[k])
        robot_rpy = (0.02, -0.03, -2.0)
    else:
        yaw = -2.5 + 1.2 * t
        traj[:, 0:3] = np.cumsum(rng.normal(0, 0.01, (n_frames, 3)), axis=0) + [10.0, -5.0, 0.7]
        for k in range(n_frames):
            q = quat_from_rpy(0.25 * np.sin(4 * t[k]), -0.3 + 0.2 * t[k], yaw[k])
            if rng.random() < 0.4:
                q = -q
            traj[k, 3:7] = q * (1.0 + rng.uniform(-2e-3, 2e-3))
        robot_rpy = (0.2, -0.15, 2.8)
    phase = rng.uniform(0, 2 * np.pi, 29)
    amp = rng.uniform(0.05, 0.4, 29)
    traj[:, 7:] = default_robot + amp * np.sin(2 * np.pi * 0.8 * t[:, None] + phase)
    traj = traj.astype(np.float32).astype(np.float64)  # exact f32 values
    states = []
    q = default_robot.copy()
    rpy = np.array(robot_rpy)
    for _ in range(STEPS):
        q = q + rng.normal(0, 0.02, 29)
        dq = rng.normal(0, 0.5, 29)
        rpy = rpy + rng.normal(0, 0.01, 3)
        quat = quat_from_rpy(*rpy)
        gyro = rng.normal(0, 0.3, 3)
        st = dict(q=q, dq=dq, quat=quat, gyro=gyro)
        states.append({k: np.asarray(v, dtype=np.float32).astype(np.float64) for k, v in st.items()})
    freeze_from = 10 if name == "freeze" else None
    return traj, states, freeze_from


def f32hex(a) -> str:
    return np.asarray(a, dtype="<f4").tobytes().hex()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holomotion", default=str(Path.home() / "ws/holomotion"))
    ap.add_argument("--model", default=str(ROOT / "models/holomotion_v141/model_16200.onnx"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=141)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="hm141_kernel_"))
    extract(Path(args.holomotion).expanduser(), tmp)
    sys.path.insert(0, str(tmp))
    import onnxruntime as ort
    import torch
    import warp as wp

    wp.config.quiet = True
    from hm_kernel.actor_observation import (
        MotionActorObservationInput,
        build_motion_actor_observation_torch,
    )
    from humanoid_policy.observation_evaluator import PolicyObservationEvaluator as Ev
    from humanoid_policy.offline_motion_reference import yaw_from_quat_wxyz

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    onnx_names = meta["joint_names"].split(",")
    default_onnx = np.array([float(v) for v in meta["default_joint_pos"].split(",")], dtype=np.float32)
    robot_names = robot_joint_names()
    r2o = [robot_names.index(n) for n in onnx_names]  # ONNX k -> robot index (= ref_to_onnx)
    default_robot = np.zeros(29)
    default_robot[r2o] = default_onnx
    kv_shape = [d if isinstance(d, int) else 1 for d in sess.get_inputs()[1].shape]

    rng = np.random.default_rng(args.seed)
    scenarios = []
    for name in ("yawed_walk", "tilt_signs", "freeze"):
        traj, states, freeze_from = make_scenario(name, rng, default_robot)
        kv = np.zeros(kv_shape, dtype=np.float32)
        last_action = np.zeros(29, dtype=np.float32)
        align = None
        obs_hex, act_hex, kv_hex = [], [], []
        last_window = None
        for s, st in enumerate(states):
            if freeze_from is not None and s >= freeze_from:
                cur = last_window[1].copy()
                window = np.repeat(cur[None], WINDOW, axis=0)
            else:
                window = traj[s : s + WINDOW].astype(np.float32)
                last_window = window
            robot_quat = st["quat"].astype(np.float32)
            if s == 0:  # begin_motion_yaw_alignment at motion entry
                q_ref = Ev._standardize_quaternion_wxyz(None, window[1, 3:7])
                q_rob = Ev._standardize_quaternion_wxyz(None, robot_quat)
                off = float(yaw_from_quat_wxyz(q_rob)) - float(yaw_from_quat_wxyz(q_ref))
                align = Ev._yaw_quat_wxyz(off)
            inp = MotionActorObservationInput(
                reference_qpos=torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32)),
                robot_root_quat_wxyz=torch.from_numpy(robot_quat),
                robot_root_angvel_local=torch.from_numpy(st["gyro"].astype(np.float32)),
                robot_dof_pos=torch.from_numpy(st["q"][r2o].astype(np.float32)),
                robot_dof_vel=torch.from_numpy(st["dq"][r2o].astype(np.float32)),
                last_action=torch.from_numpy(last_action.copy()),
                default_dof_pos=torch.from_numpy(default_onnx),
                reference_dof_indices=torch.tensor(r2o, dtype=torch.int32),
                reference_yaw_alignment_wxyz=torch.from_numpy(align.astype(np.float32)),
            )
            obs = build_motion_actor_observation_torch(inp, fps=50.0).numpy().astype(np.float32)
            wp.synchronize()
            out = sess.run(
                ["actions", "present_key_values"],
                {"obs": obs, "past_key_values": kv, "step_idx": np.array([s], dtype=np.int64)},
            )
            action = out[0].reshape(-1).astype(np.float32)
            kv = out[1]
            kv_hex.append(f32hex(kv))
            last_action = action
            obs_hex.append(f32hex(obs.reshape(-1)))
            act_hex.append(f32hex(action))
        scenarios.append(
            {
                "name": name,
                "traj": traj.tolist(),
                "freeze_from": freeze_from,
                "states": [{k: v.tolist() for k, v in st.items()} for st in states],
                "yaw_alignment": [float(v) for v in align],
                "obs_f32le_hex": obs_hex,
                "action_f32le_hex": act_hex,
                "kv_f32le_hex": kv_hex,
            }
        )
    doc = {
        "about": "HoloMotion v1.4.1 golden obs/actions (scripts/holomotion_golden.py); canonical kernel "
        f"from tag {TAG}, onnxruntime {ort.__version__} CPU, warp {wp.__version__} CPU",
        "model_sha256": sha256_file(args.model),
        "model": Path(args.model).name,
        "window": WINDOW,
        "fps": 50.0,
        "robot_joint_names": robot_names,
        "onnx_joint_names": onnx_names,
        "default_joint_pos_onnx": default_onnx.tolist(),
        "scenarios": scenarios,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
