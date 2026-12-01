"""Compare a HEFT ONNX model with its checkpoint across streaming steps."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch
from export_supermimic_heft import (
    load_legacy_actor,
    load_release_actor,
    sha256,
)
from supermimic_heft import (
    REFERENCE_KEYS,
    HeftDeploymentPolicy,
    pack_reference,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--fixture-output",
        type=Path,
        help="Save the verified CPU replay as an NPZ",
    )
    a = p.parse_args()
    if a.steps < 2 or a.atol <= 0:
        raise ValueError("invalid verification bounds")
    torch.set_num_threads(2)
    manifest = json.loads((a.artifact / "manifest.json").read_text())
    if (
        sha256(a.checkpoint) != manifest["checkpoint_sha256"]
        or sha256(a.artifact / "policy.onnx") != manifest["model_sha256"]
    ):
        raise ValueError("artifact hash mismatch")
    sys.path.insert(0, str(a.source_root.resolve()))
    from holomotion.src.env.reference_tracking import (
        representation_observation,
        robot,
        rotations,
    )

    stride = manifest["goal_stride"]
    if REFERENCE_KEYS.get(stride) != manifest["reference_key"]:
        raise ValueError("Unsupported reference layout")
    if stride == 5:
        actor, config, _ = load_release_actor(
            a.checkpoint, manifest["checkpoint_sha256"]
        )
    else:
        actor, config, _ = load_legacy_actor(a.checkpoint, a.source_root)
    hist = config["history"]
    if (hist, config["goal_stride"]) != (manifest["history_length"], stride):
        raise ValueError(
            "Export and checkpoint use different history or future frames"
        )
    actor.eval().requires_grad_(False)
    wrapper = HeftDeploymentPolicy(
        actor, robot.default_joint_pos_list(), rotations.quat_to_mat
    ).eval()
    sess = ort.InferenceSession(
        str(a.artifact / "policy.onnx"), providers=["CPUExecutionProvider"]
    )
    torch.manual_seed(421)
    n = a.steps + 2
    refp = torch.randn(n, 3) * 0.1
    refp[:, 2] += 0.8
    refq = torch.randn(n, 29) * 0.1
    refquat = torch.randn(n, 4)
    refquat = refquat / refquat.norm(dim=-1, keepdim=True)
    refr = rotations.quat_to_mat(refquat)
    motion = SimpleNamespace(
        root_p=refp,
        root_R=refr,
        q=refq,
        root_v=torch.zeros(n, 3),
        root_v_local=torch.zeros(n, 3),
        root_w_local=torch.zeros(n, 3),
        clip_start=torch.tensor([0]),
        clip_end=torch.tensor([n - 1]),
        clip_id=torch.zeros(n, dtype=torch.long),
        goal_stride=stride,
    )
    motion.future_frames = lambda f, k: (
        f[:, None] + 1 + stride * torch.arange(k)
    ).clamp(max=n - 1)
    memory = torch.zeros(1, 2, 1, hist, 4, 64)
    onnx_memory = memory.numpy().copy()
    previous = torch.zeros(1, 29)
    onnx_previous = previous.numpy().copy()
    maxerr = {
        "observation_training": 0.0,
        "observation_onnx": 0.0,
        "action": 0.0,
        "memory": 0.0,
    }
    if stride == 5:
        maxerr["action_training"] = 0.0
    fixture = (
        None
        if a.fixture_output is None
        else {
            name: []
            for name in (
                "proprio",
                "reference",
                "previous_action",
                "actions",
                "observation",
                "resets",
            )
        }
    )
    actor.begin_rollout()
    for i in range(a.steps):
        if i == a.steps // 2:
            memory = torch.zeros(1, 2, 1, hist, 4, 64)
            onnx_memory = memory.numpy().copy()
            previous = torch.zeros(1, 29)
            onnx_previous = previous.numpy().copy()
            actor.begin_rollout()
            step = 0
        elif i > a.steps // 2:
            step = i - a.steps // 2
        else:
            step = i
        robotq = torch.randn(1, 29) * 0.3 + wrapper.default_q
        vel = torch.randn(1, 29) * 0.3
        gyro = torch.randn(1, 3) * 0.2
        quat = torch.randn(1, 4)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        rotation = rotations.quat_to_mat(quat)
        proprio = torch.cat((robotq, vel, gyro, quat), -1)
        frame = torch.tensor([i])
        ref = pack_reference(refp, refr, refq, frame, goal_stride=stride)
        state = (
            torch.zeros(1, 3),
            rotation,
            torch.zeros(1, 3),
            (rotation @ gyro[..., None]).squeeze(-1),
            robotq,
            vel,
        )
        truth = representation_observation.observation(
            state, previous, frame, motion, wrapper.default_q, "heft_style", 4
        )
        with torch.inference_mode():
            action, next_memory, obs = wrapper(
                proprio, ref, previous, memory, torch.tensor([step])
            )
            if stride == 5:
                native_action = actor.rollout_action(truth, None)
                maxerr["action_training"] = max(
                    maxerr["action_training"],
                    (native_action - action).abs().max().item(),
                )
                perturbed = wrapper.observation(
                    torch.cat(
                        (robotq + 0.1, vel - 0.2, -gyro, refquat[i : i + 1]),
                        -1,
                    ),
                    ref,
                    previous + 0.5,
                )
                router = actor.net.layers[0].router
                obs_ref = actor.net._compute_router_hidden(actor.obs_norm(obs))
                perturbed_ref = actor.net._compute_router_hidden(
                    actor.obs_norm(perturbed)
                )
                torch.testing.assert_close(
                    router(obs_ref), router(perturbed_ref), rtol=0, atol=0
                )
        out = sess.run(
            None,
            {
                "proprio": proprio.numpy(),
                "reference": ref.numpy(),
                "previous_action": onnx_previous,
                "memory": onnx_memory,
                "step": np.array([step], dtype=np.int64),
            },
        )
        maxerr["observation_training"] = max(
            maxerr["observation_training"], (obs - truth).abs().max().item()
        )
        maxerr["observation_onnx"] = max(
            maxerr["observation_onnx"],
            float(np.max(np.abs(obs.numpy() - out[2]))),
        )
        maxerr["action"] = max(
            maxerr["action"], float(np.max(np.abs(action.numpy() - out[0])))
        )
        maxerr["memory"] = max(
            maxerr["memory"],
            float(np.max(np.abs(next_memory.numpy() - out[1]))),
        )
        if fixture is not None:
            fixture["proprio"].append(proprio.numpy()[0])
            fixture["reference"].append(ref.numpy()[0])
            fixture["previous_action"].append(onnx_previous[0])
            fixture["actions"].append(out[0][0])
            fixture["observation"].append(out[2][0])
            fixture["resets"].append(step == 0)
        previous = action
        memory = next_memory
        onnx_previous = out[0]
        onnx_memory = out[1]
    report = {
        "steps": a.steps,
        "history_length": hist,
        "reset_at": a.steps // 2,
        "atol": a.atol,
        "max_absolute_error": maxerr,
        "passed": all(np.isfinite(v) and v <= a.atol for v in maxerr.values()),
        "scope": (
            "CPU FP32, synthetic references and state; "
            "this is not target-device or robot validation"
        ),
    }
    if a.output:
        a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)
    if fixture is not None:
        arrays = {
            name: np.asarray(values, dtype=np.float32)
            for name, values in fixture.items()
        }
        with a.fixture_output.open("xb") as stream:
            np.savez_compressed(stream, **arrays, final_memory=onnx_memory)


if __name__ == "__main__":
    main()
