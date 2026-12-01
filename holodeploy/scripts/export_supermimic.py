"""Export a pinned SuperMimic actor without touching v2 artifacts."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import onnx
import torch
from supermimic_common import (
    CONTRACT,
    REFERENCE_SOURCE_SHA256,
    DeploymentPolicy,
    initial_inputs,
    load_actor,
    prepare_clip,
    sha256_file,
    training_modules,
    use_training_source,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument(
        "--kind", choices=("mlp", "transformer"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    digest = sha256_file(args.checkpoint)
    if digest != args.expected_sha256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    specification = use_training_source(args.training_dir)
    actor = load_actor(args.checkpoint, args.kind, specification)
    robot, _, _, _ = training_modules()
    wrapper = DeploymentPolicy(actor, args.kind).eval()
    inputs = initial_inputs(args.kind, robot.default_joint_pos_list())
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "policy.onnx"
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
        "schema": CONTRACT,
        "kind": "supermimic_" + args.kind,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest,
        "training_dir": str(args.training_dir.resolve()),
        "source_sha256": specification["source_sha256"],
        "canonical_reference_sha256": REFERENCE_SOURCE_SHA256,
        "joint_names": robot.G1_JOINT_NAMES,
        "default_q": robot.default_joint_pos_list(),
        "kp": [
            robot._kp(robot.motor_of(name)[2]) for name in robot.G1_JOINT_NAMES
        ],
        "kd": [
            robot._kd(robot.motor_of(name)[2]) for name in robot.G1_JOINT_NAMES
        ],
        "action_scale": [
            robot.action_scale(name) for name in robot.G1_JOINT_NAMES
        ],
        "action_clip": None,
        "training_action_clip": 20.0,
        "joint_calibration_offsets": [0.0] * 29,
        "execution_contract": "noise-free evaluation; no actor clipping",
        "control_hz": 50,
        "memory_shape": list(inputs[3].shape),
        "observation_dim": 93 if args.kind == "mlp" else 604,
        "max_steps": 65536,
        "reference_dim": 1334,
        "precision": "float32",
    }
    model = onnx.load(model_path)
    onnx.helper.set_model_props(
        model, {"supermimic_manifest": json.dumps(manifest, sort_keys=True)}
    )
    onnx.checker.check_model(model)
    onnx.save(model, model_path)
    manifest["model_sha256"] = sha256_file(model_path)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    if args.clips_dir:
        for path in sorted(args.clips_dir.glob("*.npz")):
            result = prepare_clip(path, args.output / "clips" / path.name)
            print("prepared", path.name, result["frames"], flush=True)
    print(
        json.dumps(
            {
                "model": str(model_path),
                "sha256": manifest["model_sha256"],
                "kind": manifest["kind"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
