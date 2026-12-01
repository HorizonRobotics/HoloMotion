"""Training-source-backed SuperMimic export and offline-reference helpers."""

from __future__ import annotations
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

REFERENCE_KEY = "supermimic_reference_v1"
REFERENCE_DIM = 1334
CONTRACT = "holodeploy.supermimic/1"
REFERENCE_SOURCE_SHA256 = (
    "48e5c23715ef79f90c70a9cd566ce1380f735ac1a13bccbc476a544e7af41343"
)
RETARGET_SCHEMA_SHA256 = (
    "7d854fccb795e7f9e1865b7114995939c72c687ced77532d85a12eb4c3430cf9"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def use_training_source(training_dir: Path) -> dict:
    specification = json.loads(
        (training_dir / "specification.json").read_text()
    )
    snapshot = training_dir / "source_snapshot"
    for relative, expected in specification["source_sha256"].items():
        path = snapshot / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Training source mismatch: {path}")
    if "holomotion" in sys.modules:
        raise RuntimeError(
            "Select the training snapshot before importing holomotion"
        )
    sys.path.insert(0, str(snapshot))
    source_root = Path(__file__).resolve().parents[2] / "holomotion" / "src"
    reference_source = (
        source_root / "motion_tracking" / "reference_observation.py"
    )
    if sha256_file(reference_source) != REFERENCE_SOURCE_SHA256:
        raise ValueError(
            "Reference derivative differs from handoff commit 271c8995"
        )
    retarget_root = Path(__file__).resolve().parents[2] / "holoretarget"
    if sha256_file(retarget_root / "schema.py") != RETARGET_SCHEMA_SHA256:
        raise ValueError(
            "HoloRetarget schema differs from handoff commit 271c8995"
        )
    for name, directory in (
        ("holomotion", snapshot / "holomotion"),
        ("holomotion.src", snapshot / "holomotion" / "src"),
        ("holomotion.src.motion_tracking", source_root / "motion_tracking"),
        ("holoretarget", retarget_root),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(directory)]
        package.__package__ = name
        sys.modules[name] = package
    return specification


def training_modules():
    base = "holomotion.src.env.reference_tracking"
    return tuple(
        importlib.import_module(f"{base}.{name}")
        for name in ("robot", "rotations", "motion", "moe_observation")
    )


def load_actor(checkpoint: Path, kind: str, specification: dict):
    from holomotion.src.algo.supermimic.networks import Policy
    from holomotion.src.algo.supermimic.transformer import (
        SharedTransformerPolicy,
    )
    from numpy.core.multiarray import _reconstruct

    expected = "mlp" if kind == "mlp" else "shared_transformer"
    arguments = specification["arguments"]
    if arguments["actor"] != expected or arguments["hist"] != 32:
        raise ValueError(
            "Only first-hour MLP/shared-transformer contracts are supported"
        )
    if arguments["goal_frames"] != 10 or arguments["goal_stride"] != 2:
        raise ValueError("Expected ten future goals with stride two")
    safe = [np.ndarray, np.dtype, _reconstruct, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(safe):
        bundle = torch.load(
            checkpoint, map_location="cpu", weights_only=True, mmap=True
        )
    if (
        bundle["format"] != "supermimic_episode_boundary_v1"
        or bundle["specification"] != specification
    ):
        raise ValueError(
            "Checkpoint format/specification differs from training metadata"
        )
    if kind == "mlp":
        actor = Policy(93, 730, hist=32)
    else:
        if (
            arguments["actor_input"] != "original_moe"
            or not arguments["kv_reuse"]
        ):
            raise ValueError("Expected original_moe with KV reuse")
        actor = SharedTransformerPolicy(
            604,
            730,
            hist=32,
            kv_reuse=True,
            input_representation="original_moe",
        )
    actor.load_state_dict(bundle["pi"], strict=True)
    actor.eval().requires_grad_(False)
    return actor


def motion_from_npz(path: Path):
    robot, rotations, motion_module, moe = training_modules()
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    joints = np.asarray(arrays["ref_dof_pos"], np.float32)
    position = np.asarray(arrays["ref_global_translation"], np.float32)
    quaternion = np.asarray(arrays["ref_global_rotation_quat"], np.float32)
    if joints.ndim != 2 or joints.shape[1] != 29 or len(joints) < 2:
        raise ValueError(f"{path}: expected at least two frames of 29 joints")
    if position.shape != (len(joints), 1, 3) or quaternion.shape != (
        len(joints),
        1,
        4,
    ):
        raise ValueError(f"{path}: expected a single root body with xyz/xyzw")
    if float(arrays.get("fps", 0)) != 50:
        raise ValueError(
            f"{path}: expected explicit 50 Hz data; resample upstream"
        )
    if not all(
        np.isfinite(values).all() for values in (joints, position, quaternion)
    ):
        raise ValueError(f"{path}: nonfinite motion")
    if not np.allclose(np.linalg.norm(quaternion[:, 0], axis=1), 1, atol=1e-3):
        raise ValueError(f"{path}: root quaternions are not normalized")
    if (
        "joint_names" in arrays
        and list(arrays["joint_names"].astype(str)) != robot.G1_JOINT_NAMES
    ):
        raise ValueError(f"{path}: unsupported joint order")
    motion = motion_module.MotionLib.__new__(motion_module.MotionLib)
    motion.root_p = torch.from_numpy(position[:, 0].copy())
    root_quat = torch.from_numpy(quaternion[:, 0, [3, 0, 1, 2]].copy())
    motion.root_R = rotations.quat_to_mat(root_quat)
    motion.q = torch.from_numpy(joints)
    motion.qd = motion_module._gradient(motion.q, 0.02)
    motion.root_v = motion_module._gradient(motion.root_p, 0.02)
    angular = torch.zeros_like(motion.root_p)
    rotation = motion.root_R
    angular[1:-1] = (
        rotations.so3_log(rotation[2:] @ rotation[:-2].transpose(-1, -2))
        / 0.04
    )
    angular[0] = rotations.so3_log(rotation[1] @ rotation[0].T) / 0.02
    angular[-1] = rotations.so3_log(rotation[-1] @ rotation[-2].T) / 0.02
    motion.root_w = angular
    transpose = rotation.transpose(-1, -2)
    motion.root_v_local = (transpose @ motion.root_v.unsqueeze(-1)).squeeze(-1)
    motion.root_w_local = (transpose @ angular.unsqueeze(-1)).squeeze(-1)
    motion.goal_stride = 2
    motion.clip_start = torch.tensor([0])
    motion.clip_len = torch.tensor([len(joints)])
    motion.clip_end = torch.tensor([len(joints) - 1])
    motion.clip_id = torch.zeros(len(joints), dtype=torch.long)
    moe.prepare_reference(motion)
    return motion, arrays


def reference_features(motion) -> torch.Tensor:
    robot, _, _, moe = training_modules()
    count = len(motion.q)
    default = torch.tensor(robot.default_joint_pos_list())
    zeros = torch.zeros(count, 3)
    state = (
        zeros,
        torch.eye(3).expand(count, 3, 3),
        zeros,
        zeros,
        default.expand(count, 29),
        torch.zeros(count, 29),
    )
    frames = torch.arange(count)
    original = moe.observation(
        state, torch.zeros(count, 29), frames, motion, default
    )
    result = torch.cat((motion.goal(frames, 10), original), -1)
    if (
        result.shape != (count, REFERENCE_DIM)
        or not torch.isfinite(result).all()
    ):
        raise ValueError("Invalid prepared reference")
    return result


def prepare_clip(path: Path, output: Path) -> dict:
    robot, _, _, _ = training_modules()
    motion, arrays = motion_from_npz(path)
    features = reference_features(motion).numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **{
            name: arrays[name]
            for name in (
                "ref_dof_pos",
                "ref_global_translation",
                "ref_global_rotation_quat",
                "fps",
            )
        },
        **{
            REFERENCE_KEY: features,
            "supermimic_schema_version": np.array([1], dtype=np.int64),
        },
    )
    manifest = {
        "schema": CONTRACT,
        "source": str(path.resolve()),
        "source_sha256": sha256_file(path),
        "prepared_sha256": sha256_file(output),
        "frames": len(features),
        "fps": 50,
        "joint_names": robot.G1_JOINT_NAMES,
        "assumed_input_joint_order": "Unitree SDK; NPZ has no joint names"
        if "joint_names" not in arrays
        else "explicit",
    }
    output.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


class DeploymentPolicy(torch.nn.Module):
    """Streaming state and training-equivalent observation assembly."""

    def __init__(self, actor, kind: str):
        super().__init__()
        robot, rotations, _, _ = training_modules()
        self.actor = actor
        self.kind = kind
        self.quat_to_mat = rotations.quat_to_mat
        self.register_buffer(
            "default_q", torch.tensor(robot.default_joint_pos_list())
        )

    def observation(self, proprio, reference, previous):
        rotation = self.quat_to_mat(proprio[:, 61:65])
        relative_q = proprio[:, :29] - self.default_q
        if self.kind == "mlp":
            return torch.cat(
                (
                    relative_q,
                    proprio[:, 29:58],
                    proprio[:, 58:61],
                    -rotation[:, 2, :],
                    previous,
                ),
                -1,
            )
        template = reference[:, 730:]
        robot_yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        delta = torch.atan2(template[:, 39], template[:, 40]) - robot_yaw
        future_columns = template[:, 544:].reshape(1, 10, 3, 2)
        future_rotation = (
            rotation.transpose(-1, -2).unsqueeze(1) @ future_columns
        ).flatten(1)
        return torch.cat(
            (
                template[:, :39],
                torch.stack((delta.sin(), delta.cos()), -1),
                -rotation[:, 2, :],
                proprio[:, 58:61],
                relative_q,
                proprio[:, 29:58],
                previous,
                template[:, 134:544],
                future_rotation,
            ),
            -1,
        )

    def forward(self, proprio, reference, previous_action, memory, step):
        observation = self.observation(proprio, reference, previous_action)
        if self.kind == "mlp":
            current = observation.unsqueeze(1)
            present = torch.where(
                step.reshape(1, 1, 1) == 0,
                current.expand(1, 32, 93),
                torch.cat((memory[:, 1:], current), 1),
            )
            action = self.actor(present, reference[:, :730])
        else:
            token = self.actor.obs_norm(observation)
            action, present = self.actor.net._forward_inference_onnx(
                token, memory, step, functional_cache=True
            )
        return action.float(), present.float(), observation


def initial_inputs(kind: str, default_q) -> tuple:
    proprio = torch.zeros(1, 65)
    proprio[0, :29] = torch.as_tensor(default_q)
    proprio[0, 61] = 1
    shape = (1, 32, 93) if kind == "mlp" else (1, 2, 1, 32, 4, 64)
    return (
        proprio,
        torch.zeros(1, REFERENCE_DIM),
        torch.zeros(1, 29),
        torch.zeros(shape),
        torch.zeros(1, dtype=torch.long),
    )
