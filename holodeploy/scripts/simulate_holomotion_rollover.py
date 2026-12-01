#!/usr/bin/env python3
"""Run Transformer policies for >5 minutes through natural RoPE boundaries.

Uses the full Rust FSM/controller, Python MuJoCo, and the repository's Unitree
motor envelope/friction. Supply an importable freshly built holodeploy_rs.
Outputs stay outside the source tree. Real-time pacing is enabled by default.
"""
# Source checkout bootstrap precedes project imports.
# ruff: noqa: E402

from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import mujoco
import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "holodeploy/python")]

from holodeploy.collection.recorder import load_episode
from holodeploy.rs import build_system, load_profile, make_python_hal

from holomotion.src.env.reference_tracking.unitree import joint_parameters


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ping_pong_motion(path: Path, count: int, names: list[str]):
    """Copy source frames forward/backward with continuous endpoint poses."""
    with np.load(path, allow_pickle=False) as source:
        q = np.asarray(source["ref_dof_pos"], dtype=np.float32)
        tr = np.asarray(source["ref_global_translation"], dtype=np.float32)
        quat = np.asarray(source["ref_global_rotation_quat"], dtype=np.float32)
        if (
            "joint_names" in source
            and list(source["joint_names"].astype(str)) != names
        ):
            raise ValueError("Source joint order differs from the robot")
        if float(source["fps"]) != 50:
            raise ValueError("The source must be 50 Hz")
    if (
        len(q) < 2
        or q.shape != (len(q), 29)
        or tr.shape != (len(q), 1, 3)
        or quat.shape != (len(q), 1, 4)
    ):
        raise ValueError("Expected at least two G1 reference frames")
    if not all(np.isfinite(a).all() for a in [q, tr, quat]) or not np.allclose(
        np.linalg.norm(quat, axis=-1), 1, atol=1e-3
    ):
        raise ValueError("Nonfinite motion or non-unit root quaternion")
    period = np.concatenate((np.arange(len(q)), np.arange(len(q) - 2, 0, -1)))
    index = np.resize(period, count)
    delta = np.diff(index)
    turns = np.flatnonzero(delta[:-1] * delta[1:] < 0) + 1
    direction = np.r_[1, np.sign(delta)].astype(np.int8)
    info = {
        "kind": "source_forward_backward",
        "source": str(path.resolve()),
        "source_sha256": sha(path),
        "source_frames": len(q),
        "source_seconds": len(q) / 50,
        "period_frames": len(period),
        "turnaround_frame_indices": turns.tolist(),
        "turnaround_seconds": (turns / 50).tolist(),
        "source_frame_values_preserved": True,
    }
    return q[index], tr[index], quat[index], index, direction, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument(
        "--family", choices=["v2", "heft", "transformer"], default="v2"
    )
    ap.add_argument("--manifest", type=Path)
    ap.add_argument(
        "--motion-clip", type=Path, help="repeat this clip forward/backward"
    )
    ap.add_argument("--mjcf", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--providers", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument(
        "--seconds",
        type=float,
        default=360.0,
        help="continuous ACTIVE seconds",
    )
    ap.add_argument("--accelerated", action="store_true")
    args = ap.parse_args()
    if args.seconds <= 300 or not np.isfinite(args.seconds):
        ap.error("--seconds must exceed 300")
    args.output.mkdir(parents=True, exist_ok=False)
    profile = {
        "v2": "sim_holomotion_v2.yaml",
        "heft": "sim_supermimic_heft.yaml",
        "transformer": "sim_supermimic_transformer.yaml",
    }[args.family]
    cfg = load_profile(str(ROOT / "holodeploy/configs/profiles" / profile))
    assert cfg["hal"]["kind"] == "mujoco" and cfg["controller"]["kind"] in {
        "holomotion_link",
        "supermimic_heft",
        "supermimic_transformer",
    }
    cfg["robot"]["sim"].update(mjcf=str(args.mjcf.resolve()), timestep=0.005)
    cfg["hal"].update(elastic_band=False, viewer=False, realtime=False)
    cfg["controller"].update(
        model=str(args.model.resolve()),
        providers=args.providers,
        allow_cpu_fallback=False,
        joystick=None,
        telemetry_obs=False,
        require_pinned_sha256=True,
    )
    if args.family != "v2":
        if args.manifest is None:
            ap.error("SuperMimic Transformer requires --manifest")
        manifest = json.loads(args.manifest.read_text())
        cfg["controller"]["manifest"] = str(args.manifest.resolve())
        cfg["controller"]["sha256"] = manifest["model_sha256"]
    expected_sha = cfg["controller"]["sha256"]
    if sha(args.model) != expected_sha:
        raise ValueError("This validation profile requires its pinned model")
    # Smooth periodic upper-body motion, grounded legs, no clip boundary/reset.
    if args.family == "v2":
        metadata = {
            p.key: p.value for p in onnx.load(args.model).metadata_props
        }
        model_names = metadata["joint_names"].split(",")
        defaults = np.fromstring(metadata["default_joint_pos"], sep=",")
    else:
        model_names = manifest["joint_names"]
        defaults = np.asarray(manifest["default_q"])
    names = [j["name"] for j in cfg["robot"]["joints"]]
    q0 = np.array([defaults[model_names.index(n)] for n in names])
    t = np.arange(round((args.seconds + 5) * 50)) / 50
    q = np.repeat(q0[None], len(t), axis=0)
    ramp = np.clip(t / 2, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    for name, amplitude, frequency in [
        ("right_shoulder_pitch_joint", 0.4, 0.2),
        ("right_shoulder_yaw_joint", 0.25, 0.3),
        ("right_elbow_joint", 0.2, 0.3),
        ("left_shoulder_pitch_joint", 0.2, 0.2),
    ]:
        q[:, names.index(name)] += (
            amplitude * ramp * np.sin(2 * np.pi * frequency * t)
        )
    tr = np.zeros((len(t), 1, 3), np.float32)
    tr[:, 0, 2] = 0.793
    quat = np.zeros((len(t), 1, 4), np.float32)
    quat[:, 0, 3] = 1
    motion_info = {"kind": "generated_periodic_upper_body"}
    if args.motion_clip is not None:
        q, tr, quat, source_index, direction, motion_info = ping_pong_motion(
            args.motion_clip, len(t), names
        )
        np.savez_compressed(
            args.output / "reference_mapping.npz",
            source_frame_index=source_index,
            direction=direction,
        )
    clip = args.output / "continuous_arm_motion.npz"
    np.savez(
        clip,
        ref_dof_pos=q.astype(np.float32),
        ref_global_translation=tr,
        ref_global_rotation_quat=quat,
        fps=np.float32(50),
    )
    if args.family == "heft":
        import torch
        from supermimic_heft import REFERENCE_KEY, pack_reference

        from holomotion.src.env.reference_tracking import rotations

        torch.set_num_threads(2)
        features = pack_reference(
            torch.from_numpy(tr[:, 0]),
            rotations.quat_to_mat(
                torch.from_numpy(quat[:, 0][:, [3, 0, 1, 2]])
            ),
            torch.from_numpy(q.astype(np.float32)),
            torch.arange(len(q)),
        ).numpy()
        np.savez(
            clip,
            ref_dof_pos=q.astype(np.float32),
            ref_global_translation=tr,
            ref_global_rotation_quat=quat,
            fps=np.float32(50),
            supermimic_schema_version=np.array([1], dtype=np.int64),
            **{REFERENCE_KEY: features},
        )
    elif args.family == "transformer":
        import torch
        from supermimic_common import prepare_clip

        torch.set_num_threads(2)
        prepared = args.output / "prepared_arm_motion.npz"
        prepare_clip(clip, prepared)
        clip = prepared
    cfg["sources"]["clip"].update(clip=str(clip.resolve()), loop=False)
    if args.family != "v2":
        cfg["sources"]["clip"]["sha256"] = sha(clip)
    cfg["sources"]["script"]["steps"] = [
        {"t": 0.2, "events": ["standup"]},
        {"t": 3.5, "events": ["activate", "episode_start"]},
    ]
    cfg["recording"].update(
        enabled=True, root=str((args.output / "episodes").resolve())
    )
    cfg["announce"] = {"enabled": False}
    (args.output / "profile.json").write_text(json.dumps(cfg, indent=2))
    hal = make_python_hal(cfg)
    assert not hal.band_enabled and not hal.fix_base and hal.lockstep
    p = {key: np.asarray(value) for key, value in joint_parameters().items()}

    def physics(self):
        d, c = self.data, self._cmd
        dq = d.qvel[self.vadr]
        effort = (
            c.kp * (c.q - d.qpos[self.qadr]) + c.kd * (c.dq - dq) + c.tau_ff
        )
        peak = np.where(dq * effort > 0, p["Y1"], p["Y2"])
        limit = np.where(
            np.abs(dq) >= p["X1"],
            np.maximum(
                0, peak - peak / (p["X2"] - p["X1"]) * (np.abs(dq) - p["X1"])
            ),
            peak,
        )
        self._tau = (
            np.clip(effort, -limit, limit)
            - p["Fs"] * np.tanh(dq / p["Va"])
            - p["Fd"] * dq
        )
        d.ctrl[self.act_ids] = self._tau
        d.xfrc_applied[:] = 0
        mujoco.mj_step(self.model, d)
        self.tick += 1

    hal._physics_step = types.MethodType(physics, hal)
    import holodeploy_rs

    evidence = {
        "model_sha256": sha(args.model),
        "family": args.family,
        "motion_reference": motion_info,
        "extension_sha256": sha(Path(holodeploy_rs.__file__)),
        "clip_sha256": sha(clip),
        "mjcf_sha256": sha(args.mjcf),
        "mujoco_version": mujoco.__version__,
        "backend": (
            f"Rust controller + FSM / ONNX Runtime {args.providers} FP32 / "
            "Python MuJoCo"
        ),
        "requested_provider": args.providers,
        "allow_cpu_fallback": False,
        "physics": (
            "200 Hz Unitree torque-speed envelope and friction; 50 Hz policy"
        ),
        "physical_support": "free base, no elastic band or external forces",
        "real_time_pacing": not args.accelerated,
    }
    (args.output / "provenance.json").write_text(
        json.dumps(evidence, indent=2)
    )
    system = build_system(cfg, hal=hal)
    started = time.monotonic()
    rows, failure, transitions = [], None, []
    try:
        for i in range(round((3.5 + args.seconds) * 50)):
            mode = system.tick()
            status = system.status()
            pos = hal.data.qpos.copy()
            tilt = float(
                np.rad2deg(
                    np.arccos(
                        np.clip(1 - 2 * (pos[4] ** 2 + pos[5] ** 2), -1, 1)
                    )
                )
            )
            rows.append((i / 50, pos, hal.data.qvel.copy(), tilt, str(mode)))
            if not transitions or transitions[-1]["mode"] != str(mode):
                transitions.append({"time": i / 50, "mode": str(mode)})
                print(transitions[-1], flush=True)
            if status.get("last_fault"):
                failure = {"time": i / 50, "reason": str(status["last_fault"])}
            elif (
                not np.isfinite(pos).all()
                or not np.isfinite(hal.data.qvel).all()
            ):
                failure = {"time": i / 50, "reason": "nonfinite physics"}
            elif pos[2] < 0.4 or tilt > 60:
                failure = {
                    "time": i / 50,
                    "reason": "fall",
                    "height": float(pos[2]),
                    "tilt": tilt,
                }
            elif any(w.number for w in hal.data.warning):
                failure = {"time": i / 50, "reason": "MuJoCo warning"}
            if failure:
                print(failure, flush=True)
                break
            if i % 1500 == 0:
                print(
                    f"sim={i / 50:.1f}s height={pos[2]:.4f}m "
                    f"tilt={tilt:.2f}deg",
                    flush=True,
                )
            if not args.accelerated:
                time.sleep(max(0, started + (i + 1) / 50 - time.monotonic()))
    finally:
        system.stop()
    elapsed = time.monotonic() - started
    np.savez_compressed(
        args.output / "trajectory.npz",
        time=np.array([r[0] for r in rows]),
        qpos=np.array([r[1] for r in rows]),
        qvel=np.array([r[2] for r in rows]),
        tilt=np.array([r[3] for r in rows]),
        mode=np.array([r[4] for r in rows]),
    )
    episodes = list((args.output / "episodes").glob("*/meta.json"))
    if len(episodes) != 1:
        raise RuntimeError(
            f"Expected one continuous episode, found {len(episodes)}"
        )
    _, data = load_episode(episodes[0].parent)
    count = np.asarray(data["controller/rope_rollovers"]).ravel()
    indexes = np.asarray(data["controller/step_idx"]).ravel()
    active = np.asarray(data["fsm"]).ravel() == 4
    gpu_verified = bool(
        np.all(np.asarray(data["controller/gpu_provider_active"])[active] == 1)
    )
    events = np.flatnonzero(np.diff(count, prepend=0) > 0)
    action_key = (
        "controller/action_raw" if args.family == "v2" else "controller/action"
    )
    action = np.asarray(data[action_key])
    joints = np.asarray(data["joint_cmd/q"])
    boundaries = []
    for e in events:
        boundaries.append(
            {
                "episode_tick": int(e),
                "step_before": int(indexes[e - 1]),
                "step_after": int(indexes[e]),
                "action_jump_max_abs": float(
                    np.abs(action[e] - action[e - 1]).max()
                ),
                "q_target_jump_max_rad": float(
                    np.abs(joints[e] - joints[e - 1]).max()
                ),
                "rollover_seconds": float(
                    np.asarray(data["controller/rope_rollover_s"])[e].item()
                ),
            }
        )
    summary = {
        **evidence,
        "failure": failure,
        "simulated_seconds": len(rows) / 50,
        "continuous_active_seconds": int(active.sum()) / 50,
        "elapsed_wall_seconds": elapsed,
        "episode_count": len(episodes),
        "gpu_provider_verified": gpu_verified,
        "transitions": transitions,
        "min_height_m": float(min(r[1][2] for r in rows)),
        "max_tilt_degrees": float(max(r[3] for r in rows)),
        "rope_resets": int(np.asarray(data["controller/rope_resets"]).max()),
        "rope_rollovers": int(count.max()),
        "boundaries": boundaries,
        "passed": failure is None
        and active.sum() / 50 > 300
        and len(events) >= 2
        and (args.providers == "cpu" or gpu_verified)
        and int(np.asarray(data["controller/rope_resets"]).max()) == 0,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
