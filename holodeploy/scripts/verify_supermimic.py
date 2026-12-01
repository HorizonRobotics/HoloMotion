"""Sequential original PyTorch / ONNX / native-controller parity gates."""

from __future__ import annotations
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


def export_parity(artifact: Path, clips_dir: Path, output: Path):
    import onnxruntime as ort
    import torch
    from supermimic_common import (
        DeploymentPolicy,
        initial_inputs,
        load_actor,
        motion_from_npz,
        reference_features,
        sha256_file,
        training_modules,
        use_training_source,
    )

    manifest = json.loads((artifact / "manifest.json").read_text())
    if sha256_file(artifact / "policy.onnx") != manifest["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    specification = use_training_source(Path(manifest["training_dir"]))
    kind = manifest["kind"].removeprefix("supermimic_")
    actor = load_actor(Path(manifest["checkpoint"]), kind, specification)
    wrapper = DeploymentPolicy(actor, kind).eval()
    robot, rotations, _, _ = training_modules()
    from holomotion.src.env.reference_tracking.mdp import MDP

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(artifact / "policy.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(29)
    default = torch.tensor(robot.default_joint_pos_list())
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in sorted(clips_dir.glob("*.npz")):
        motion, arrays = motion_from_npz(path)
        mdp = MDP.__new__(MDP)
        mdp.actor_input = "supermimic" if kind == "mlp" else "original_moe"
        mdp.default_q = default
        mdp.reference_orientation = False
        mdp.motion = motion
        mdp.actor_future_frames = 10
        reference = reference_features(motion)
        count = len(reference)
        perturbation_quat = torch.randn(count, 4, generator=generator) * 0.04
        perturbation_quat[:, 0] += 1
        perturbation_quat /= perturbation_quat.norm(dim=-1, keepdim=True)
        perturbation = rotations.quat_to_mat(perturbation_quat)
        rotation = motion.root_R @ perturbation
        quaternion = rotations.mat_to_quat(rotation)
        joints = motion.q + torch.randn(count, 29, generator=generator) * 0.03
        velocity = (
            motion.qd + torch.randn(count, 29, generator=generator) * 0.1
        )
        gyro = (
            motion.root_w_local
            + torch.randn(count, 3, generator=generator) * 0.05
        )
        proprio = torch.cat((joints, velocity, gyro, quaternion), -1)
        history = torch.zeros(1, 32, 93)
        original_previous = torch.zeros(1, 29)
        torch_memory = initial_inputs(kind, default)[3]
        onnx_memory = torch_memory.numpy().copy()
        original_actions, original_observations, resets = [], [], []
        maximum = {
            "observation_wrapper": 0.0,
            "observation_onnx": 0.0,
            "action_wrapper": 0.0,
            "action_onnx": 0.0,
            "memory_onnx": 0.0,
        }
        step_index = 0
        with torch.inference_mode():
            for frame_index in range(count):
                reset = frame_index in (0, 31, 64, 129)
                if reset:
                    history.zero_()
                    original_previous.zero_()
                    torch_memory.zero_()
                    onnx_memory.fill(0)
                    step_index = 0
                    if kind == "transformer":
                        actor.begin_rollout()
                current_rotation = rotation[frame_index : frame_index + 1]
                world_angular = (
                    current_rotation
                    @ gyro[frame_index : frame_index + 1, :, None]
                ).squeeze(-1)
                state = (
                    motion.root_p[frame_index : frame_index + 1],
                    current_rotation,
                    motion.root_v[frame_index : frame_index + 1],
                    world_angular,
                    joints[frame_index : frame_index + 1],
                    velocity[frame_index : frame_index + 1],
                )
                observation = mdp.obs(
                    state,
                    original_previous,
                    torch.zeros(1, 33),
                    torch.tensor([frame_index]),
                )
                if kind == "mlp":
                    history = (
                        observation[:, None].expand(1, 32, 93).clone()
                        if reset
                        else torch.cat(
                            (history[:, 1:], observation[:, None]), 1
                        )
                    )
                    action = actor(
                        history, motion.goal(torch.tensor([frame_index]), 10)
                    )
                else:
                    action = actor.rollout_action(
                        observation,
                        motion.goal(torch.tensor([frame_index]), 10),
                    )
                inputs = (
                    proprio[frame_index : frame_index + 1],
                    reference[frame_index : frame_index + 1],
                    original_previous,
                    torch_memory,
                    torch.tensor([step_index]),
                )
                torch_action, torch_memory, torch_obs = wrapper(*inputs)
                feed = {
                    name: tensor.numpy()
                    for name, tensor in zip(
                        (
                            "proprio",
                            "reference",
                            "previous_action",
                            "memory",
                            "step",
                        ),
                        inputs,
                        strict=True,
                    )
                }
                feed["memory"] = onnx_memory
                onnx_action, onnx_memory, onnx_obs = session.run(None, feed)
                for name, actual, expected, tolerance in (
                    (
                        "observation_wrapper",
                        torch_obs.numpy(),
                        observation.numpy(),
                        3e-5,
                    ),
                    ("observation_onnx", onnx_obs, observation.numpy(), 3e-5),
                    (
                        "action_wrapper",
                        torch_action.numpy(),
                        action.numpy(),
                        3e-4,
                    ),
                    ("action_onnx", onnx_action, action.numpy(), 3e-4),
                    ("memory_onnx", onnx_memory, torch_memory.numpy(), 3e-4),
                ):
                    maximum[name] = max(
                        maximum[name], float(np.max(np.abs(actual - expected)))
                    )
                    np.testing.assert_allclose(
                        actual,
                        expected,
                        rtol=2e-5,
                        atol=tolerance,
                        err_msg=f"{path.name}:{frame_index}:{name}",
                    )
                original_actions.append(action.numpy()[0].copy())
                original_observations.append(observation.numpy()[0].copy())
                resets.append(reset)
                original_previous = action
                step_index += 1
        current_reference = np.concatenate(
            (
                arrays["ref_global_translation"][:, 0],
                arrays["ref_global_rotation_quat"][:, 0, [3, 0, 1, 2]],
                arrays["ref_dof_pos"],
            ),
            -1,
        )
        np.savez_compressed(
            output / f"{path.stem}.npz",
            proprio=proprio.numpy(),
            reference=reference.numpy(),
            actions=np.asarray(original_actions),
            observations=np.asarray(original_observations),
            resets=np.asarray(resets),
            current_reference=current_reference,
        )
        report = {
            "clip": path.name,
            "frames": count,
            "resets": int(np.sum(resets)),
            "max_abs_error": maximum,
            "passed": True,
        }
        reports.append(report)
        print(json.dumps(report), flush=True)
    report = {
        "stage": "original_source_fp32_to_onnx",
        "model_sha256": manifest["model_sha256"],
        "clips": reports,
        "frames": sum(item["frames"] for item in reports),
        "passed": bool(reports),
    }
    (output / "export_parity.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if not reports:
        raise ValueError("No input clips")


def native_parity(artifact: Path, fixtures: Path, bindings: Path):
    sys.path.insert(0, str(bindings.resolve()))
    from holodeploy.core.math3d import quat_to_matrix, yaw_from_quat
    from holodeploy.core.types import CommandFrame, RobotState
    from holodeploy.rs import RustController, extension_staleness

    if extension_staleness():
        raise RuntimeError(extension_staleness())
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((artifact / "manifest.json").read_text())
    aligned_session = None
    if manifest["kind"] == "supermimic_transformer":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        aligned_session = ort.InferenceSession(
            str(artifact / "policy.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    controller = RustController(
        str(root / "configs/robots/unitree_g1.yaml"),
        {
            "kind": manifest["kind"],
            "model": str(artifact / "policy.onnx"),
            "manifest": str(artifact / "manifest.json"),
            "providers": "cpu",
        },
    )
    controller.load()
    reports = []
    try:
        for path in sorted(fixtures.glob("*.npz")):
            maximum_action = maximum_observation = maximum_target = 0.0
            step_count = 0
            yaw_alignment = None
            expected_previous = np.zeros((1, 29), dtype=np.float32)
            expected_memory = np.zeros(
                manifest["memory_shape"], dtype=np.float32
            )
            with np.load(path, allow_pickle=False) as data:
                for frame_index, proprio in enumerate(data["proprio"]):
                    stamp = frame_index * 20_000_000
                    state = RobotState(
                        q=proprio[:29],
                        dq=proprio[29:58],
                        tau=np.zeros(29),
                        base_quat_wxyz=proprio[61:65],
                        base_gyro=proprio[58:61],
                        base_acc=np.zeros(3),
                        stamp_ns=stamp,
                    )
                    current = data["current_reference"][frame_index]
                    frame = CommandFrame(
                        stamp_ns=stamp,
                        joint_reference=current[7:].reshape(1, 29),
                        root_reference=current[:7].reshape(1, 7),
                        extras={
                            "supermimic_reference_v1": data["reference"][
                                frame_index
                            ]
                        },
                    )
                    if data["resets"][frame_index]:
                        controller.reset(state)
                        step_count = 0
                        yaw_alignment = None
                        expected_previous.fill(0)
                        expected_memory.fill(0)
                    command = controller.step(state, frame)
                    telemetry = controller.telemetry()
                    expected_action = data["actions"][frame_index]
                    expected_obs = data["observations"][frame_index]
                    if aligned_session is not None:
                        reference = data["reference"][frame_index].copy()
                        reference_yaw = np.arctan2(
                            float(reference[769]), float(reference[770])
                        )
                        if yaw_alignment is None:
                            yaw_alignment = (
                                yaw_from_quat(state.base_quat_wxyz)
                                - reference_yaw
                            )
                        reference[769:771] = [
                            np.sin(reference_yaw + yaw_alignment),
                            np.cos(reference_yaw + yaw_alignment),
                        ]
                        alignment = quat_to_matrix(
                            [
                                np.cos(yaw_alignment / 2),
                                0,
                                0,
                                np.sin(yaw_alignment / 2),
                            ]
                        )
                        reference[1274:] = (
                            alignment[None]
                            @ reference[1274:].reshape(10, 3, 2)
                        ).reshape(-1)
                        expected_previous, expected_memory, expected_obs = (
                            aligned_session.run(
                                None,
                                {
                                    "proprio": proprio.reshape(1, 65),
                                    "reference": reference.reshape(1, 1334),
                                    "previous_action": expected_previous,
                                    "memory": expected_memory,
                                    "step": np.array(
                                        [step_count], dtype=np.int64
                                    ),
                                },
                            )
                        )
                        expected_action = expected_previous[0]
                        expected_obs = expected_obs[0]
                    expected_target = np.asarray(
                        manifest["default_q"]
                    ) + expected_action * np.asarray(manifest["action_scale"])
                    for actual, expected in (
                        (telemetry["action"], expected_action),
                        (telemetry["obs"], expected_obs),
                        (command.q, expected_target),
                    ):
                        np.testing.assert_allclose(
                            actual,
                            expected,
                            rtol=3e-5,
                            atol=5e-4,
                            err_msg=f"{path.name}:{frame_index}",
                        )
                    maximum_action = max(
                        maximum_action,
                        float(
                            np.max(
                                np.abs(
                                    np.asarray(telemetry["action"])
                                    - expected_action
                                )
                            )
                        ),
                    )
                    maximum_observation = max(
                        maximum_observation,
                        float(
                            np.max(
                                np.abs(
                                    np.asarray(telemetry["obs"]) - expected_obs
                                )
                            )
                        ),
                    )
                    maximum_target = max(
                        maximum_target,
                        float(np.max(np.abs(command.q - expected_target))),
                    )
                    step_count += 1
                    assert telemetry["step_idx"] == step_count
            report = {
                "clip": path.name,
                "max_action_error": maximum_action,
                "max_observation_error": maximum_observation,
                "max_joint_target_error": maximum_target,
                "passed": True,
            }
            reports.append(report)
            print(json.dumps(report), flush=True)
    finally:
        controller.close()
    (fixtures / "native_parity.json").write_text(
        json.dumps(
            {
                "stage": "native_controller_fp32",
                "heading_alignment": (
                    "activation" if aligned_session is not None else "none"
                ),
                "model_sha256": manifest["model_sha256"],
                "clips": reports,
                "passed": bool(reports),
            },
            indent=2,
        )
        + "\n"
    )
    if not reports:
        raise ValueError("No parity fixtures")


def stand_parity(artifact: Path, traces: Path, output: Path):
    import torch
    from supermimic_common import (
        motion_from_npz,
        reference_features,
        use_training_source,
    )

    torch.set_num_threads(2)
    manifest = json.loads((artifact / "manifest.json").read_text())
    use_training_source(Path(manifest["training_dir"]))
    reports = []
    for path in sorted(traces.rglob("stand_trace.npz")):
        summary = json.loads(path.with_name("summary.json").read_text())
        if summary["model_sha256"] != manifest["model_sha256"]:
            continue
        with np.load(path, allow_pickle=False) as data:
            poses = data["pose"].astype(np.float32)
            actual = data["reference"]
            np.testing.assert_array_equal(data["tick"], np.arange(len(poses)))
            np.testing.assert_array_equal(np.diff(data["step"]), 1)
        if len(poses) < 75:
            raise ValueError(f"Incomplete standing preparation: {path}")
        padded = np.concatenate((poses, np.repeat(poses[-1:], 21, axis=0)))
        with tempfile.TemporaryDirectory() as directory:
            motion_path = Path(directory) / "stand.npz"
            np.savez(
                motion_path,
                fps=np.array(50),
                ref_dof_pos=padded[:, 7:],
                ref_global_translation=padded[:, None, :3],
                ref_global_rotation_quat=padded[:, None, [4, 5, 6, 3]],
            )
            motion, _ = motion_from_npz(motion_path)
            expected = reference_features(motion).numpy()[: len(poses)]
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=3e-5)
        np.testing.assert_allclose(
            poses[-1, 7:],
            manifest["default_q"],
            atol=1e-6,
            rtol=0,
        )
        report = {
            "trace": str(path),
            "frames": len(poses),
            "max_goal_error": float(
                np.abs(actual[:, :730] - expected[:, :730]).max()
            ),
            "max_template_error": float(
                np.abs(actual[:, 730:] - expected[:, 730:]).max()
            ),
            "passed": True,
        }
        reports.append(report)
        path.with_name("stand_parity.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report), flush=True)
    if not reports:
        raise ValueError("No matching standing traces")
    output.mkdir(parents=True, exist_ok=True)
    (output / "stand_parity.json").write_text(
        json.dumps(
            {
                "stage": "native_stand_reference_vs_training_source",
                "model_sha256": manifest["model_sha256"],
                "clips": reports,
                "passed": True,
            },
            indent=2,
        )
        + "\n"
    )


def walk_parity(
    artifact: Path,
    traces: Path,
    output: Path,
    training_dir: Path | None = None,
):
    import torch
    from supermimic_common import (
        motion_from_npz,
        reference_features,
        use_training_source,
    )

    torch.set_num_threads(2)
    manifest = json.loads((artifact / "manifest.json").read_text())
    training_dir = training_dir or Path(manifest["training_dir"])
    use_training_source(training_dir)
    reports = []
    for path in sorted(traces.rglob("walk_trace.npz")):
        summary = json.loads(path.with_name("summary.json").read_text())
        if summary["model_sha256"] != manifest["model_sha256"]:
            continue
        with np.load(path, allow_pickle=False) as data:
            windows = data["windows"].astype(np.float32)
            actual = data["references"]
        if len(windows) < 50:
            raise ValueError(f"Incomplete walking trace: {path}")
        maximum = 0.0
        indices = np.unique(np.linspace(0, len(windows) - 1, 50).astype(int))
        with tempfile.TemporaryDirectory() as directory:
            motion_path = Path(directory) / "walk.npz"
            for index in indices:
                poses = windows[index]
                np.savez(
                    motion_path,
                    fps=np.array(50),
                    ref_dof_pos=poses[:, 7:],
                    ref_global_translation=poses[:, None, :3],
                    ref_global_rotation_quat=poses[:, None, [4, 5, 6, 3]],
                )
                motion, _ = motion_from_npz(motion_path)
                expected = reference_features(motion).numpy()[1]
                np.testing.assert_allclose(
                    actual[index], expected, atol=1e-4, rtol=3e-5
                )
                maximum = max(
                    maximum, float(np.abs(actual[index] - expected).max())
                )
        reports.append(
            {
                "trace": str(path),
                "windows_checked": len(indices),
                "max_error": maximum,
                "passed": True,
            }
        )
    if not reports:
        raise ValueError("No matching walking traces")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "model_sha256": manifest["model_sha256"],
        "training_dir": str(training_dir),
        "traces": reports,
        "passed": True,
    }
    (output / "walk_parity.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("export", "native", "stand", "walk"))
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--traces-dir", type=Path)
    parser.add_argument("--training-dir", type=Path)
    args = parser.parse_args()
    if args.phase == "export":
        if args.clips_dir is None:
            parser.error("export requires --clips-dir")
        export_parity(args.artifact.resolve(), args.clips_dir, args.output)
    elif args.phase in {"stand", "walk"}:
        if args.traces_dir is None:
            parser.error(f"{args.phase} requires --traces-dir")
        if args.phase == "stand":
            stand_parity(args.artifact.resolve(), args.traces_dir, args.output)
        else:
            walk_parity(
                args.artifact.resolve(),
                args.traces_dir,
                args.output,
                args.training_dir,
            )
    else:
        if args.bindings is None:
            parser.error("native requires --bindings")
        native_parity(args.artifact.resolve(), args.output, args.bindings)


if __name__ == "__main__":
    main()
