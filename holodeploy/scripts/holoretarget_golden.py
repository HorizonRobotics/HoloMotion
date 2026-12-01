#!/usr/bin/env python
"""Golden data for the Rust retargeter (`rust/crates/hd-retarget`).

Runs the *production* HoloRetarget path (`holoretarget.HoloRetargeter` ->
`_gpu_targets.HoloPicoGpuTargetRunner`: target kernel, newton IK CUDA graph, pack kernel)
stage by stage on a CUDA GPU and records, per frame, the input body_poses, the objective
targets, the IK seed, the solved state, the LM accept flag and the packed reference_qpos.
Also exports newton's kinematic model so the Rust MJCF reader can be checked against
`newton.ModelBuilder.add_mjcf`. Writes
`rust/crates/hd-retarget/tests/golden/data/holoretarget_v141.json`.

Needs CUDA + warp-lang 1.12 + newton 1.0 (Python >= 3.10) and a HoloRetarget checkout
whose assets match `assets/retarget/holoretarget/` (sha256-checked), e.g.

    ~/ws/loco-manip/hd-v2/.venv-retarget/bin/python scripts/holoretarget_golden.py \
        --holoretarget-root ~/ws/loco-manip/humanoid_locomotion/holomotion

Scenarios (input: python/tests/fixtures/retarget/stand_wave_squat_72hz.npz):
  stand_wave_squat  every 2nd frame (36 Hz, 270 frames): A-pose, wave, squat, turn
  stress            90 frames with 3 cm position / 0.15 quaternion noise and drift
                    (adversarial: only stage-wise parity is meaningful, see claw/architecture/hd_retarget.md)
  reset             60 frames, reset_sequence(), 40 frames from elsewhere in the clip
  repeat            the same pose 30 times (rerun_on_repeat behaviour)
`meta.self_noise` records how far the GPU implementation drifts from itself when the
input gets 1e-6 noise - the scale below which no reimplementation can be judged.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rust/crates/hd-retarget/tests/golden/data/holoretarget_v141.json"
FIXTURE = ROOT / "python/tests/fixtures/retarget/stand_wave_squat_72hz.npz"
VENDORED = ROOT / "assets/retarget/holoretarget"
ASSET_FILES = ("unitree_g1/g1_mocap_29dof.xml", "target_configs/smplx_to_g1.json")


def b64(a) -> str:
    """float32 little-endian, base64 (standard alphabet, padded)."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(a, dtype="<f4")).tobytes()).decode()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holoretarget-root", default=os.environ.get("HOLORETARGET_ROOT", ""),
                    help="directory that contains the holoretarget/ package")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.holoretarget_root:
        sys.path.insert(0, str(Path(args.holoretarget_root).expanduser().resolve()))

    import warp as wp

    wp.config.quiet = True
    wp.init()
    if wp.get_cuda_device_count() == 0:
        sys.exit("the production HoloRetarget path needs a CUDA device")
    import holoretarget
    import newton
    from holoretarget import DEFAULT_CONFIG, HoloRetargeter
    from holoretarget._gpu_targets import _pack_reference_qpos_kernel

    assets = Path(DEFAULT_CONFIG.resolved_asset_root)
    hashes = {}
    for rel in ASSET_FILES:
        up, ours = sha256(assets / rel), sha256(VENDORED / rel)
        if up != ours:
            sys.exit(f"{rel}: upstream {up} != vendored {ours}; update assets/retarget/holoretarget first")
        hashes[rel] = up

    r = HoloRetargeter(DEFAULT_CONFIG)
    g = r._gpu_target_runner
    s = r._runner.newton_solver
    m = s.model
    impl = s.ik_solver._impl
    if s.graph_capture is None:
        sys.exit("expected the CUDA-graph path (use_cuda_graph=True on a CUDA device)")

    def lst(a):
        return np.asarray(a.numpy()).tolist()

    model = {
        "joint_type": lst(m.joint_type),
        "joint_type_names": {k: int(v) for k, v in newton.JointType.__members__.items()},
        "joint_parent": lst(m.joint_parent),
        "joint_X_p": lst(m.joint_X_p),
        "joint_X_c": lst(m.joint_X_c),
        "joint_axis": lst(m.joint_axis),
        "joint_q_start": lst(m.joint_q_start),
        "joint_qd_start": lst(m.joint_qd_start),
        "joint_limit_lower": lst(m.joint_limit_lower),
        "joint_limit_upper": lst(m.joint_limit_upper),
        "joint_q": lst(m.joint_q),
        "body_names": list(s._body_names),
        "target_link_index": [int(i) for i in s._body_indices],
        "position_def_indices": [int(i) for i in s._position_target_def_indices],
        "rotation_def_indices": [int(i) for i in s._rotation_target_def_indices],
        "pos_affects_dof": [lst(o.affects_dof) for o in s.position_objectives],
        "rot_affects_dof": [lst(o.affects_dof) for o in s.rotation_objectives],
        "n_residuals": int(impl.n_residuals),
    }

    def step(body: np.ndarray) -> dict:
        """retarget_qpos_device_from_body_poses, stage by stage."""
        g._write_targets(body)
        wp.synchronize()
        rec = {
            "obj_pos": b64(g.objective_pos_dev.numpy()),
            "obj_rot_xyzw": b64(g.objective_rot_dev.numpy()),
            "q_seed": b64(s.joint_q.numpy()[0]),
        }
        wp.capture_launch(s.graph_capture)
        wp.synchronize()
        rec["q_solved"] = b64(s.joint_q.numpy()[0])
        rec["accept"] = int(impl.accept_flags.numpy()[0])
        wp.launch(_pack_reference_qpos_kernel, dim=1, device=g.device, inputs=[
            s.joint_q, g.limit_lower_dev, g.limit_upper_dev, g.limit_mask_dev, g.limit_mid_dev,
            g.previous_dof_dev, g.previous_root_dev, g.has_previous_dev, float(s.max_joint_step),
            g.reference_qpos_dev])
        wp.synchronize()
        rec["ref"] = b64(g.reference_qpos_dev.numpy())
        return rec

    clip = np.load(FIXTURE)["body_poses"].astype(np.float32)
    rng = np.random.default_rng(0)
    stress = clip[100:190].astype(np.float64).copy()
    for i in range(len(stress)):
        stress[i, :, :3] += rng.normal(0, 0.03, size=(24, 3)) + [0.002 * i, 0.0, 0.0]
        q = stress[i, :, 3:7] + rng.normal(0, 0.15, size=(24, 4))
        stress[i, :, 3:7] = q / np.linalg.norm(q, axis=1, keepdims=True)
    scenarios_in = {
        "stand_wave_squat": (clip[::2], []),
        "stress": (stress.astype(np.float32), []),
        "reset": (np.concatenate([clip[100:160], clip[300:340]]), [60]),
        "repeat": (np.repeat(clip[200:201], 30, axis=0), []),
    }

    scenarios = []
    for name, (frames, resets) in scenarios_in.items():
        r.reset_sequence()
        recs = []
        for i, body in enumerate(frames):
            if i in resets:
                r.reset_sequence()
            recs.append({"body": b64(body), **step(body)})
        # the public API must reproduce the stage-wise run bit for bit
        r.reset_sequence()
        for i, body in enumerate(frames):
            if i in resets:
                r.reset_sequence()
            if b64(r.retarget_qpos_from_body_poses(body)) != recs[i]["ref"]:
                sys.exit(f"{name}: frame {i}: stage-wise run differs from retarget_qpos_from_body_poses")
        scenarios.append({"name": name, "reset_before": resets, "frames": recs})
        acc = np.mean([f["accept"] for f in recs])
        print(f"{name}: {len(recs)} frames, accept rate {acc:.3f}")

    def run(frames):
        r.reset_sequence()
        return np.asarray([r.retarget_qpos_from_body_poses(b) for b in frames], dtype=np.float64)

    self_noise = {}
    for name in ("stand_wave_squat", "stress"):
        frames = scenarios_in[name][0]
        base = run(frames)
        noisy = run(frames + np.random.default_rng(1).normal(0, 1e-6, frames.shape).astype(np.float32))
        d = np.abs(base - noisy)
        self_noise[name] = {"root_pos": float(d[:, :3].max()), "root_quat": float(d[:, 3:7].max()),
                            "dof": float(d[:, 7:].max())}
        print(f"self-noise {name}: {self_noise[name]}")

    meta = {
        "generator": "scripts/holoretarget_golden.py",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "holoretarget": str(Path(holoretarget.__file__).parent),
        "warp": wp.config.version,
        "newton": getattr(newton, "__version__", "?"),
        "device": str(wp.get_device().name),
        "config": {k: getattr(DEFAULT_CONFIG, k) for k in DEFAULT_CONFIG.__dataclass_fields__},
        "asset_sha256": hashes,
        "self_noise": self_noise,
        "layout": {
            "body": "f32le base64 [24,7] px py pz qx qy qz qw (Unity)",
            "obj_pos": "f32le base64 [16,3] position objective targets (ground offset applied)",
            "obj_rot_xyzw": "f32le base64 [14,4] rotation objective targets, xyzw",
            "q_seed": "f32le base64 [36] newton joint_q before the IK step (root p, q_xyzw, 29 dof)",
            "q_solved": "f32le base64 [36] joint_q after the IK step",
            "ref": "f32le base64 [36] reference_qpos (root p, q_wxyz, 29 dof)",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "model": model, "scenarios": scenarios}, separators=(",", ":")))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
