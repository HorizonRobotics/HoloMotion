"""Export a HEFT-style Transformer and prepare 50 Hz references.

All model weights and prepared clips remain external to the repository.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from supermimic_heft import (
    OBSERVATION_DIM,
    REFERENCE_DIM,
    REFERENCE_KEYS,
    HeftDeploymentPolicy,
    pack_reference,
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_legacy_actor(checkpoint, source_root):
    # Pinned, locally obtained checkpoints are trusted inputs. mmap prevents
    # loading world-model buffers and optimizer state into memory at once.
    bundle = torch.load(
        checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    spec = bundle["specification"]
    if bundle.get("format") != "supermimic_episode_boundary_v1":
        raise ValueError("Unsupported checkpoint format")
    for path, expected in spec["source_sha256"].items():
        if sha256(source_root / path) != expected:
            raise ValueError(f"Training source hash mismatch: {path}")
    args = spec["arguments"]
    required = {
        "actor": "shared_transformer",
        "actor_input": "heft_style",
        "kv_reuse": True,
        "goal_frames": 4,
        "goal_stride": 1,
        "actor_fine_experts": 0,
        "actor_top_k": 0,
    }
    if (
        any(args.get(k) != v for k, v in required.items())
        or not 1 <= args["hist"] <= 64
    ):
        raise ValueError("Unsupported actor, reference layout, or history")
    if (
        spec["actor_observation_dim"] != OBSERVATION_DIM
        or spec["goal_dim"] != 292
    ):
        raise ValueError("Unexpected actor observation or goal dimensions")
    from holomotion.src.algo.supermimic.transformer import (
        SharedTransformerPolicy,
    )

    routed = (
        bundle["schedule"]["vector_steps"] >= args["shared_stage_steps"]
        and args["routed_stage_steps"] > 0
    )
    options = (
        {"num_fine_experts": 2, "top_k": 2}
        if routed
        else {"num_fine_experts": 0, "top_k": 0}
    )
    actor = SharedTransformerPolicy(
        OBSERVATION_DIM,
        292,
        hist=args["hist"],
        kv_reuse=True,
        options=options,
        input_representation="heft_style",
    )
    actor.load_state_dict(bundle["pi"], strict=True)
    config = {
        "history": args["hist"],
        "goal_stride": args["goal_stride"],
        **options,
    }
    return actor, config, spec["source_sha256"]


def load_release_actor(checkpoint, digest):
    from holomotion.scripts.evaluation.benchmark_checkpoint import (
        build_compact_actor,
        load_policy,
    )

    weights, config = load_policy(checkpoint, digest)
    if (
        config["history"] != 8
        or not config["kv_reuse"]
        or config.get("router_input") != "reference_motion"
        or config["num_fine_experts"] != 1024
        or config["top_k"] != 2
        or config.get("learned_residual_gate") is not True
    ):
        raise ValueError("Expected the HoloMotion-1.5 final H8 Top-2 gated policy")
    return build_compact_actor(weights, config, "cpu"), config, {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expected-sha256", required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clips-dir", type=Path)
    p.add_argument("--holomotion-1-5", action="store_true",
                   help="Export the final gated HoloMotion-1.5 policy snapshot")
    a = p.parse_args()
    torch.set_num_threads(2)
    digest = sha256(a.checkpoint)
    if digest != a.expected_sha256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    sys.path.insert(0, str(a.source_root.resolve()))
    from holomotion.src.env.reference_tracking import robot, rotations

    if a.holomotion_1_5:
        actor, config, source_sha = load_release_actor(a.checkpoint, digest)
    else:
        actor, config, source_sha = load_legacy_actor(a.checkpoint, a.source_root)
    goal_stride = config["goal_stride"]
    reference_key = REFERENCE_KEYS[goal_stride]
    actor.eval().requires_grad_(False)
    wrapper = HeftDeploymentPolicy(
        actor, robot.default_joint_pos_list(), rotations.quat_to_mat
    ).eval()
    proprio = torch.zeros(1, 65)
    proprio[0, :29] = torch.as_tensor(robot.default_joint_pos_list())
    proprio[0, 61] = 1
    ref = pack_reference(
        torch.tensor([[0.0, 0.0, 0.793], [0.0, 0.0, 0.793]]),
        torch.eye(3).repeat(2, 1, 1),
        torch.as_tensor(robot.default_joint_pos_list()).repeat(2, 1),
        torch.tensor([0]),
        goal_stride=goal_stride,
    )
    inputs = (
        proprio,
        ref,
        torch.zeros(1, 29),
        torch.zeros(1, 2, 1, config["history"], 4, 64),
        torch.zeros(1, dtype=torch.long),
    )
    a.output.mkdir(parents=True, exist_ok=True)
    model_path = a.output / "policy.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            inputs,
            str(model_path),
            input_names=[
                "proprio",
                "reference",
                "previous_action",
                "memory",
                "step",
            ],
            output_names=["actions", "present_memory", "observation"],
            opset_version=17,
            dynamo=False,
        )
    manifest = {
        "schema": "holodeploy.supermimic_heft/1",
        "kind": "supermimic_heft",
        "checkpoint_sha256": digest,
        "source_sha256": source_sha,
        "joint_names": robot.G1_JOINT_NAMES,
        "default_q": robot.default_joint_pos_list(),
        "kp": [robot._kp(robot.motor_of(n)[2]) for n in robot.G1_JOINT_NAMES],
        "kd": [robot._kd(robot.motor_of(n)[2]) for n in robot.G1_JOINT_NAMES],
        "action_scale": [robot.action_scale(n) for n in robot.G1_JOINT_NAMES],
        "action_clip": None,
        "training_action_clip": 20.0,
        "joint_calibration_offsets": [0.0] * 29,
        "execution_contract": "noise-free evaluation; no actor clipping",
        "control_hz": 50,
        "history_length": config["history"],
        "fine_experts": config["num_fine_experts"],
        "top_k": config["top_k"],
        "memory_shape": list(inputs[3].shape),
        "observation_dim": OBSERVATION_DIM,
        "reference_dim": REFERENCE_DIM,
        "reference_key": reference_key,
        "goal_frames": 4,
        "goal_stride": goal_stride,
        "max_steps": 65536,
        "precision": "float32",
    }
    model = onnx.load(model_path)
    onnx.helper.set_model_props(
        model, {"supermimic_manifest": json.dumps(manifest, sort_keys=True)}
    )
    onnx.checker.check_model(model)
    onnx.save(model, model_path)
    manifest["model_sha256"] = sha256(model_path)
    (a.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    if a.clips_dir:
        out = a.output / "clips"
        out.mkdir(exist_ok=True)
        for path in sorted(a.clips_dir.glob("*.npz")):
            with np.load(path, allow_pickle=False) as f:
                arrays = {k: f[k].copy() for k in f.files}
            q = np.asarray(arrays["ref_dof_pos"], np.float32)
            pos = np.asarray(arrays["ref_global_translation"], np.float32)
            quat = np.asarray(arrays["ref_global_rotation_quat"], np.float32)
            if (
                len(q) < 2
                or q.shape != (len(q), 29)
                or pos.shape != (len(q), 1, 3)
                or quat.shape != (len(q), 1, 4)
                or float(arrays.get("fps", 0)) != 50
            ):
                raise ValueError(f"{path}: invalid 50 Hz G1 clip")
            if not all(
                np.isfinite(x).all() for x in (q, pos, quat)
            ) or not np.allclose(
                np.linalg.norm(quat[:, 0], axis=1), 1, atol=1e-3
            ):
                raise ValueError(f"{path}: invalid values or quaternion")
            if (
                "joint_names" in arrays
                and list(arrays["joint_names"].astype(str))
                != robot.G1_JOINT_NAMES
            ):
                raise ValueError(f"{path}: unsupported joint order")
            p0 = torch.from_numpy(pos[:, 0])
            rot = rotations.quat_to_mat(
                torch.from_numpy(quat[:, 0][:, [3, 0, 1, 2]])
            )
            features = pack_reference(
                p0, rot, torch.from_numpy(q), torch.arange(len(q)),
                goal_stride=goal_stride,
            ).numpy()
            np.savez_compressed(
                out / path.name,
                ref_dof_pos=q,
                ref_global_translation=pos,
                ref_global_rotation_quat=quat,
                fps=np.array(50.0),
                supermimic_schema_version=np.array([1], dtype=np.int64),
                **{reference_key: features},
            )
            print("prepared", path.name, sha256(out / path.name), flush=True)
    print(
        json.dumps(
            {
                "model": str(model_path),
                "sha256": manifest["model_sha256"],
                "checkpoint_sha256": digest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
