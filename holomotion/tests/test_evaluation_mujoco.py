"""MuJoCo evaluation entrypoints, HDF5 evaluation runner, tracking metrics, and recorded pose rendering."""
from __future__ import annotations


# ============================================================================
# Merged from test_evaluation_entrypoints.py
# ============================================================================

"""CPU-only checks for batch-to-checkpoint evaluation dispatch."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from holomotion.src.evaluation import eval_motion_tracking as batch

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "holomotion/scripts/evaluation/eval_motion_tracking.sh"


def test_batch_calls_existing_checkpoint_entry(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model_3.pt"
    checkpoint.write_bytes(b"fixture")
    calls = []
    monkeypatch.setattr(batch.subprocess, "run", lambda command, **kw: calls.append((command, kw)))
    dataset = str(tmp_path / "dataset")
    batch.main(str(checkpoint), None, dataset, "isaaclab", "4")
    command, kwargs = calls[0]
    assert Path(command[1]).is_file()
    assert command[2:] == [str(checkpoint), "isaaclab", dataset, "4"]
    assert kwargs["check"] is True


def test_batch_propagates_checkpoint_failure(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model_3.pt"
    checkpoint.write_bytes(b"fixture")
    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(9, command)
    monkeypatch.setattr(batch.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        batch.main(str(checkpoint), None, str(tmp_path / "dataset"), "isaaclab", "4")


@pytest.mark.parametrize("use_environment", [False, True])
def test_shell_forwards_inputs_without_loading_policy(tmp_path, use_environment):
    root = tmp_path / "repo"
    entry = root / "holomotion/scripts/evaluation/eval_motion_tracking.sh"
    entry.parent.mkdir(parents=True)
    entry.write_text(ENTRY.read_text())
    env_root = root / "fake_environment"
    executable = env_root / "bin/accelerate"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json,os,sys\n"
        "with open(os.environ['EVAL_TEST_TRACE'],'w') as f:\n"
        " json.dump({'args':sys.argv[1:],'gpu':os.environ.get('CUDA_VISIBLE_DEVICES')},f)\n"
        "sys.exit(int(os.environ.get('EVAL_TEST_EXIT','0')))\n"
    )
    executable.chmod(0o755)
    (root / "train.env").write_text("export Train_CONDA_PREFIX=" + repr(str(env_root)) + "\n")
    checkpoint = str(tmp_path / "checkpoint.pt")
    trace = tmp_path / "trace.json"
    environment = dict(os.environ, EVAL_TEST_TRACE=str(trace), CUDA_VISIBLE_DEVICES="2")
    args = ["bash", str(entry)]
    dataset = str(tmp_path / "dataset")
    if use_environment:
        environment.update(CKPT_PATH=checkpoint, CONFIG_NAME="isaaclab",
                           EVAL_H5_DATASET_PATH=dataset, NUM_ENVS="7")
    else:
        args.extend([checkpoint, "isaaclab", dataset, "7"])
    result = subprocess.run(args, cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    record = json.loads(trace.read_text())
    assert record["gpu"] == "2"
    assert record["args"][0] == "launch"
    assert record["args"][1].endswith("eval_motion_tracking_checkpoint.py")
    assert "--config-name=evaluation/standalone/isaaclab" in record["args"]
    assert "checkpoint=" + checkpoint in record["args"]
    assert "motion_h5_path=" + dataset in record["args"]
    assert "num_envs=7" in record["args"]
    environment["EVAL_TEST_EXIT"] = "9"
    result = subprocess.run(args, cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 9


@pytest.mark.parametrize("use_environment", [False, True])
def test_velocity_shell_uses_standalone_config_and_preserves_inputs(tmp_path, use_environment):
    root = tmp_path / "repo"
    entry = root / "holomotion/scripts/evaluation/eval_velocity_tracking.sh"
    entry.parent.mkdir(parents=True)
    entry.write_text((ROOT / "holomotion/scripts/evaluation/eval_velocity_tracking.sh").read_text())
    executable = root / "environment/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json,os,sys\n"
        "with open(os.environ['EVAL_TEST_TRACE'],'w') as f:\n"
        " json.dump({'args':sys.argv[1:],'gpu':os.environ['CUDA_VISIBLE_DEVICES']},f)\n"
        "sys.exit(int(os.environ.get('EVAL_TEST_EXIT','0')))\n"
    )
    executable.chmod(0o755)
    (root / "train.env").write_text("export Train_CONDA_PREFIX=" + repr(str(executable.parent.parent)) + "\n")
    trace = tmp_path / "trace.json"
    checkpoint = str(tmp_path / "model with spaces.pt")
    env = dict(os.environ, EVAL_TEST_TRACE=str(trace), CUDA_VISIBLE_DEVICES="3", NUM_ENVS="7")
    env.pop("CONFIG_NAME", None)
    cmd = ["bash", str(entry)]
    if use_environment:
        env["CKPT_PATH"] = checkpoint
    else:
        cmd.extend([checkpoint, "headless=true"])
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    record = json.loads(trace.read_text())
    assert record["gpu"] == "3"
    assert record["args"][0].endswith("eval_velocity_tracking.py")
    assert "--config-name=evaluation/standalone/velocity_tracking" in record["args"]
    assert (ROOT / "holomotion/config/evaluation/standalone/velocity_tracking.yaml").is_file()
    assert "checkpoint=" + checkpoint in record["args"]
    assert "num_envs=7" in record["args"]
    if not use_environment:
        assert record["args"][-1] == "headless=true"
    env["EVAL_TEST_EXIT"] = "9"
    assert subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True).returncode == 9

# ============================================================================
# Merged from test_evaluation_metrics.py
# ============================================================================

import csv
import json
from pathlib import Path

import numpy as np

from holomotion.src.evaluation.metrics import (
    _compute_clip_stability_summary,
    _per_frame_metrics_from_npz,
    offline_evaluate_dumped_npzs,
)


def _make_eval_data(
    robot_dof_torque: np.ndarray,
    *,
    robot_dof_vel: np.ndarray | None = None,
    robot_dof_acc: np.ndarray | None = None,
    robot_action_rate: np.ndarray | None = None,
    robot_low_level_dof_torque: np.ndarray | None = None,
    ref_global_rotation_quat: np.ndarray | None = None,
    robot_global_rotation_quat: np.ndarray | None = None,
    ref_global_angular_velocity: np.ndarray | None = None,
    robot_global_angular_velocity: np.ndarray | None = None,
    robot_low_level_foot_contact: np.ndarray | None = None,
    robot_low_level_foot_normal_force: np.ndarray | None = None,
    robot_low_level_foot_tangent_speed: np.ndarray | None = None,
    robot_moe_expert_logits: np.ndarray | None = None,
):
    num_frames = int(robot_dof_torque.shape[0])
    num_dofs = int(robot_dof_torque.shape[1])

    root = np.zeros((num_frames, 1, 3), dtype=np.float32)
    child = np.tile(
        np.array([[[0.0, 0.0, 1.0]]], dtype=np.float32), (num_frames, 1, 1)
    )
    global_translation = np.concatenate([root, child], axis=1)
    global_rotation = np.tile(
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        (num_frames, 2, 1),
    )
    if ref_global_rotation_quat is not None:
        ref_global_rotation = ref_global_rotation_quat.astype(np.float32)
    else:
        ref_global_rotation = global_rotation.copy()
    if robot_global_rotation_quat is not None:
        robot_global_rotation = robot_global_rotation_quat.astype(np.float32)
    else:
        robot_global_rotation = global_rotation.copy()

    zeros_dof = np.zeros((num_frames, num_dofs), dtype=np.float32)

    payload = {
        "ref_dof_pos": zeros_dof.copy(),
        "robot_dof_pos": zeros_dof.copy(),
        "ref_dof_vel": zeros_dof.copy(),
        "ref_global_translation": global_translation.copy(),
        "robot_global_translation": global_translation.copy(),
        "ref_global_rotation_quat": ref_global_rotation,
        "robot_global_rotation_quat": robot_global_rotation,
        "ref_global_velocity": np.zeros((num_frames, 2, 3), dtype=np.float32),
        "ref_global_angular_velocity": (
            np.zeros((num_frames, 2, 3), dtype=np.float32)
            if ref_global_angular_velocity is None
            else ref_global_angular_velocity.astype(np.float32)
        ),
        "robot_global_velocity": np.zeros(
            (num_frames, 2, 3), dtype=np.float32
        ),
        "robot_global_angular_velocity": (
            np.zeros((num_frames, 2, 3), dtype=np.float32)
            if robot_global_angular_velocity is None
            else robot_global_angular_velocity.astype(np.float32)
        ),
        "robot_dof_vel": (
            zeros_dof.copy()
            if robot_dof_vel is None
            else robot_dof_vel.astype(np.float32)
        ),
        "robot_dof_acc": (
            zeros_dof.copy()
            if robot_dof_acc is None
            else robot_dof_acc.astype(np.float32)
        ),
        "robot_dof_torque": robot_dof_torque.astype(np.float32),
        "robot_action_rate": (
            np.zeros((num_frames,), dtype=np.float32)
            if robot_action_rate is None
            else robot_action_rate.astype(np.float32)
        ),
    }
    if robot_low_level_dof_torque is not None:
        payload["robot_low_level_dof_torque"] = (
            robot_low_level_dof_torque.astype(np.float32)
        )
    if robot_low_level_foot_contact is not None:
        payload["robot_low_level_foot_contact"] = (
            robot_low_level_foot_contact.astype(np.float32)
        )
    if robot_low_level_foot_normal_force is not None:
        payload["robot_low_level_foot_normal_force"] = (
            robot_low_level_foot_normal_force.astype(np.float32)
        )
    if robot_low_level_foot_tangent_speed is not None:
        payload["robot_low_level_foot_tangent_speed"] = (
            robot_low_level_foot_tangent_speed.astype(np.float32)
        )
    if robot_moe_expert_logits is not None:
        payload["robot_moe_expert_logits"] = robot_moe_expert_logits.astype(
            np.float32
        )
    return payload


def _root_yaw_quats(num_frames: int, yaw: np.ndarray) -> np.ndarray:
    quat = np.zeros((num_frames, 2, 4), dtype=np.float32)
    quat[..., 2] = np.sin(yaw[:, None] * 0.5)
    quat[..., 3] = np.cos(yaw[:, None] * 0.5)
    return quat


def test_per_frame_metrics_include_torque_jump_diagnostics():
    constant_torque = np.ones((4, 2), dtype=np.float32)
    constant_df = _per_frame_metrics_from_npz(
        motion_key="constant",
        data=_make_eval_data(constant_torque),
        robot_control_dt=0.5,
    )

    assert "mean_torque_jump_norm" in constant_df.columns
    assert "mean_torque_jump_ratio" in constant_df.columns
    assert np.isnan(constant_df["mean_torque_jump_norm"].iloc[0])
    assert np.isnan(constant_df["mean_torque_jump_ratio"].iloc[0])
    np.testing.assert_allclose(
        np.nan_to_num(constant_df["mean_torque_jump_norm"].to_numpy()),
        np.zeros(4, dtype=np.float64),
    )
    np.testing.assert_allclose(
        np.nan_to_num(constant_df["mean_torque_jump_ratio"].to_numpy()),
        np.zeros(4, dtype=np.float64),
    )

    jump_torque = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    jump_df = _per_frame_metrics_from_npz(
        motion_key="jump",
        data=_make_eval_data(jump_torque),
        robot_control_dt=0.5,
    )

    assert jump_df["mean_torque_jump_norm"].iloc[2] > 3.9
    assert jump_df["mean_torque_jump_ratio"].iloc[2] > 1.9


def test_offline_evaluate_dumped_npzs_exports_yaw_diagnostics(
    tmp_path: Path,
):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()

    num_frames = 5
    ref_yaw = np.linspace(0.0, 0.6, num_frames, dtype=np.float32)
    robot_yaw = np.linspace(0.0, 0.3, num_frames, dtype=np.float32)
    ref_ang_vel = np.zeros((num_frames, 2, 3), dtype=np.float32)
    robot_ang_vel = np.zeros((num_frames, 2, 3), dtype=np.float32)
    ref_ang_vel[:, 0, 2] = 0.6
    robot_ang_vel[:, 0, 2] = 0.3

    payload = _make_eval_data(
        np.zeros((num_frames, 2), dtype=np.float32),
        ref_global_rotation_quat=_root_yaw_quats(num_frames, ref_yaw),
        robot_global_rotation_quat=_root_yaw_quats(num_frames, robot_yaw),
        ref_global_angular_velocity=ref_ang_vel,
        robot_global_angular_velocity=robot_ang_vel,
    )
    np.savez_compressed(eval_dir / "turning_clip.npz", **payload)

    result = offline_evaluate_dumped_npzs(
        npz_dir=str(eval_dir),
        output_json_path=str(eval_dir / "summary.json"),
    )

    per_clip = result["per_clip"][0]
    assert per_clip["root_y_error"] > 0.0
    assert per_clip["p95_root_y_error"] > per_clip["root_y_error"]
    assert per_clip["root_quat_error"] > 0.0
    assert per_clip["root_ang_vel_error"] > 0.0
    assert per_clip["root_yaw_drift_error"] > 0.29
    assert per_clip["turning_motion_rate"] == 1.0

    dataset_mean = result["dataset"]["mean"]
    assert dataset_mean["turning_root_y_error"] == per_clip["root_y_error"]
    assert (
        dataset_mean["turning_root_yaw_drift_error"]
        == per_clip["root_yaw_drift_error"]
    )

    csv_path = eval_dir / "per_clip_metrics.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert "p95_root_y_error" in row
    assert "root_yaw_drift_error" in row


def test_offline_evaluate_dumped_npzs_exports_torque_jump_summary_metrics(
    tmp_path: Path,
):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()

    jump_torque_50hz = np.tile(
        np.array([[1.0, 0.0]], dtype=np.float32), (4, 1)
    )
    jump_torque_low_level = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    payload = _make_eval_data(
        jump_torque_50hz,
        robot_low_level_dof_torque=jump_torque_low_level,
    )
    payload["metadata"] = np.array(
        json.dumps({"clip_length": 4, "robot_low_level_torque_dt": 0.005}),
        dtype=np.str_,
    )

    np.savez_compressed(eval_dir / "demo_clip.npz", **payload)

    output_json_path = eval_dir / "summary.json"
    result = offline_evaluate_dumped_npzs(
        npz_dir=str(eval_dir),
        output_json_path=str(output_json_path),
    )

    per_clip = result["per_clip"][0]
    for key in (
        "mean_torque_jump_norm",
        "p95_torque_jump_norm",
        "mean_torque_jump_ratio",
        "p95_torque_jump_ratio",
    ):
        assert key in per_clip
        assert key in result["dataset"]["mean"]

    assert per_clip["mean_dof_torque"] == 1.0
    assert per_clip["p95_torque_jump_norm"] > 300.0
    assert per_clip["p95_torque_jump_ratio"] > 1.0

    with output_json_path.open("r", encoding="utf-8") as handle:
        written = json.load(handle)
    assert "p95_torque_jump_ratio" in written["dataset"]["mean"]

    csv_path = eval_dir / "per_clip_metrics.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader)
    assert "p95_torque_jump_ratio" in row
    assert "mean_torque_jump_norm" in row


def test_compute_clip_stability_summary_detects_chatter_and_support_events():
    num_frames = 50
    num_low_level = 200
    policy_dt = 0.02
    low_level_dt = 0.005

    t_policy = np.arange(num_frames, dtype=np.float32) * policy_dt
    t_low = np.arange(num_low_level, dtype=np.float32) * low_level_dt

    smooth_ang_vel = np.zeros((num_frames, 2, 3), dtype=np.float32)
    smooth_ang_vel[:, 0, 0] = 0.2 * np.sin(2.0 * np.pi * 1.0 * t_policy)

    unstable_ang_vel = smooth_ang_vel.copy()
    unstable_ang_vel[:, 0, 0] += 0.7 * np.sin(
        2.0 * np.pi * 8.0 * t_policy
    ).astype(np.float32)
    unstable_ang_vel[:, 0, 1] += 0.4 * np.sin(
        2.0 * np.pi * 6.0 * t_policy
    ).astype(np.float32)

    smooth_low_level_torque = np.zeros((num_low_level, 2), dtype=np.float32)
    smooth_low_level_torque[:, 0] = np.sin(2.0 * np.pi * 1.0 * t_low)

    unstable_low_level_torque = smooth_low_level_torque.copy()
    unstable_low_level_torque[:, 0] += 0.8 * np.sin(
        2.0 * np.pi * 15.0 * t_low
    ).astype(np.float32)
    unstable_low_level_torque[80:85, 0] += 2.5
    unstable_low_level_torque[120:123, 0] -= 2.5

    stable_contact = np.zeros((num_low_level, 2), dtype=np.float32)
    stable_contact[:100, 0] = 1.0
    stable_contact[100:, 1] = 1.0
    stable_normal_force = stable_contact * np.array(
        [[80.0, 75.0]], dtype=np.float32
    )
    stable_tangent_speed = stable_contact * 0.01

    unstable_contact = np.zeros((num_low_level, 2), dtype=np.float32)
    for start in range(0, num_low_level, 10):
        unstable_contact[start : start + 5, 0] = 1.0
        unstable_contact[start + 5 : start + 10, 1] = 1.0
    unstable_normal_force = unstable_contact * 60.0
    touchdown_mask = unstable_contact.copy()
    touchdown_mask[1:] = np.clip(
        unstable_contact[1:] - unstable_contact[:-1], a_min=0.0, a_max=None
    )
    unstable_normal_force += touchdown_mask * 120.0
    unstable_tangent_speed = unstable_contact * 0.25

    smooth_metrics = _compute_clip_stability_summary(
        data=_make_eval_data(
            np.zeros((num_frames, 2), dtype=np.float32),
            robot_low_level_dof_torque=smooth_low_level_torque,
            robot_global_angular_velocity=smooth_ang_vel,
            robot_low_level_foot_contact=stable_contact,
            robot_low_level_foot_normal_force=stable_normal_force,
            robot_low_level_foot_tangent_speed=stable_tangent_speed,
        ),
        robot_control_dt=policy_dt,
        low_level_contact_dt=low_level_dt,
    )
    unstable_metrics = _compute_clip_stability_summary(
        data=_make_eval_data(
            np.zeros((num_frames, 2), dtype=np.float32),
            robot_low_level_dof_torque=unstable_low_level_torque,
            robot_global_angular_velocity=unstable_ang_vel,
            robot_low_level_foot_contact=unstable_contact,
            robot_low_level_foot_normal_force=unstable_normal_force,
            robot_low_level_foot_tangent_speed=unstable_tangent_speed,
        ),
        robot_control_dt=policy_dt,
        low_level_contact_dt=low_level_dt,
    )

    assert (
        unstable_metrics["torque_chatter_hf_ratio"]
        > smooth_metrics["torque_chatter_hf_ratio"]
    )
    assert (
        unstable_metrics["torque_jump_burst_max"]
        > smooth_metrics["torque_jump_burst_max"]
    )
    assert (
        unstable_metrics["torso_rp_hf_ratio"]
        > smooth_metrics["torso_rp_hf_ratio"]
    )
    assert (
        unstable_metrics["torso_rp_angacc_p95"]
        > smooth_metrics["torso_rp_angacc_p95"]
    )
    assert (
        unstable_metrics["foot_contact_toggle_rate"]
        > smooth_metrics["foot_contact_toggle_rate"]
    )
    assert (
        unstable_metrics["foot_impact_force_p95"]
        > smooth_metrics["foot_impact_force_p95"]
    )
    assert (
        unstable_metrics["stance_slip_speed_p95"]
        > smooth_metrics["stance_slip_speed_p95"]
    )


def test_compute_clip_stability_summary_reports_expert_switching_js_div():
    num_frames = 8
    stable_logits = np.tile(
        np.array(
            [
                [8.0, -4.0, -4.0],
                [-4.0, 8.0, -4.0],
            ],
            dtype=np.float32,
        )[None, :, :],
        (num_frames, 1, 1),
    )
    switching_logits = stable_logits.copy()
    switching_logits[1::2, 0, :] = np.array(
        [-4.0, 8.0, -4.0], dtype=np.float32
    )
    switching_logits[1::2, 1, :] = np.array(
        [-4.0, -4.0, 8.0], dtype=np.float32
    )

    stable_metrics = _compute_clip_stability_summary(
        data=_make_eval_data(
            np.zeros((num_frames, 2), dtype=np.float32),
            robot_moe_expert_logits=stable_logits,
        ),
        robot_control_dt=0.02,
        low_level_contact_dt=0.02,
    )
    switching_metrics = _compute_clip_stability_summary(
        data=_make_eval_data(
            np.zeros((num_frames, 2), dtype=np.float32),
            robot_moe_expert_logits=switching_logits,
        ),
        robot_control_dt=0.02,
        low_level_contact_dt=0.02,
    )

    assert stable_metrics["expert_switching_js_div"] < 1e-6
    assert (
        switching_metrics["expert_switching_js_div"]
        > stable_metrics["expert_switching_js_div"]
    )


def test_offline_evaluate_dumped_npzs_reports_nan_contact_metrics_for_legacy_npz(
    tmp_path: Path,
):
    eval_dir = tmp_path / "legacy_eval"
    eval_dir.mkdir()

    payload = _make_eval_data(np.ones((8, 2), dtype=np.float32))
    payload["metadata"] = np.array(
        json.dumps({"clip_length": 8, "robot_low_level_torque_dt": 0.005}),
        dtype=np.str_,
    )
    np.savez_compressed(eval_dir / "legacy_clip.npz", **payload)

    output_json_path = eval_dir / "summary.json"
    result = offline_evaluate_dumped_npzs(
        npz_dir=str(eval_dir),
        output_json_path=str(output_json_path),
    )

    per_clip = result["per_clip"][0]
    for key in (
        "torque_chatter_hf_ratio",
        "torque_jump_burst_max",
        "torso_rp_hf_ratio",
        "torso_rp_angacc_p95",
        "foot_contact_toggle_rate",
        "foot_impact_force_p95",
        "stance_slip_speed_p95",
        "expert_switching_js_div",
    ):
        assert key in per_clip
        assert key in result["dataset"]["mean"]

    assert np.isnan(per_clip["foot_contact_toggle_rate"])
    assert np.isnan(per_clip["foot_impact_force_p95"])
    assert np.isnan(per_clip["stance_slip_speed_p95"])
    assert np.isnan(per_clip["expert_switching_js_div"])

# ============================================================================
# Merged from test_mujoco_evaluation_metrics.py
# ============================================================================

# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""CPU regressions for MuJoCo metrics and clip-level result aggregation."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from holomotion.src.evaluation.metrics import mujoco as metrics
from holomotion.src.evaluation.reporting.aggregate import (
    aggregate_shards,
)

ROOT = Path(__file__).resolve().parents[2]


def row(name, height=0.1, world=0.2, steps=10, threshold=0.25):
    return {
        "clip": name,
        "status": "completed",
        "expected_policy_steps": steps,
        "executed_policy_steps": steps,
        "reference_frames": steps + 5,
        "common_metrics": {
            "all14_link_names": ["pelvis"] + [f"link{i}" for i in range(13)],
            "active_link_names": ["pelvis"] + [f"link{i}" for i in range(4)],
            "protocol_id": metrics.PROTOCOL_ID,
            "coverage_complete": True,
            "expected_steps": steps,
            "observed_steps": steps,
            "metrics": {
                "active_world_link_pos_error_m": world,
                "active_local_link_pos_error_m": 0.05,
            },
            "root_height_SR": {
                "metric_standard_id": metrics.ROOT_HEIGHT_SR_STANDARD_ID,
                "criterion": (
                    "max_t abs(robot_root_z-reference_root_z) <= 0.25 m"
                ),
                "threshold_m": threshold,
                "max_root_height_error_m": height,
                "height_tracking_success": height <= threshold,
            },
        },
    }


def run_aggregate(tmp_path, rows, expected=None, workers=1, extra_args=()):
    raw = tmp_path / "phase/results/worker0"
    raw.mkdir(parents=True)
    (raw / "per_clip.json").write_text(json.dumps(rows))
    (raw / "summary.json").write_text("{}")
    expected = expected if expected is not None else [r["clip"] for r in rows]
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"val_handpicked_motion_names": expected}))
    output = tmp_path / "aggregate"
    cmd = [
        sys.executable,
        "-m",
        "holomotion.src.evaluation.reporting.aggregate",
        "--phase-dir",
        str(tmp_path / "phase"),
        "--workers",
        str(workers),
        "--expected-clips",
        str(len(expected)),
        "--model",
        "fixture",
        "--phase",
        "full29",
        "--selection",
        str(selection),
        "--output-dir",
        str(output),
    ]
    cmd.extend(extra_args)
    result = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, check=False
    )
    summary = (
        json.loads((output / "summary.json").read_text())
        if output.exists()
        else None
    )
    return result, summary, cmd


def test_sr_failure_still_contributes_to_mkpe_and_clips_have_equal_weight(
    tmp_path,
):
    result, summary, cmd = run_aggregate(
        tmp_path,
        [
            row("short", height=0.25, world=0.1, steps=5),
            row("long", height=0.26, world=0.9, steps=100),
        ],
    )
    assert result.returncode == 0, result.stderr
    assert summary["root_height_SR"]["root_height_SR_percent"] == 50
    assert (
        summary["equal_clip_common_metrics_completed_only"][
            "active_world_link_pos_error_m"
        ]
        == 0.5
    )
    before = (tmp_path / "aggregate/summary.json").read_bytes()
    rerun = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert rerun.returncode != 0
    assert (tmp_path / "aggregate/summary.json").read_bytes() == before


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_clip",
        "duplicate",
        "missing_clip",
        "execution_failed",
        "incomplete",
        "wrong_steps",
        "wrong_protocol",
        "wrong_threshold",
        "wrong_sr",
        "missing_metric",
        "negative_metric",
        "missing_worker",
    ],
)
def test_invalid_coverage_never_produces_official_sr(tmp_path, mutation):
    rows = [row("a"), row("b")]
    workers = 1
    if mutation == "wrong_clip":
        rows[1]["clip"] = "substitute"
    elif mutation == "duplicate":
        rows[1]["clip"] = "a"
    elif mutation == "missing_clip":
        rows.pop()
    elif mutation == "execution_failed":
        rows[1]["status"] = "failed"
    elif mutation == "incomplete":
        rows[1]["common_metrics"]["coverage_complete"] = False
    elif mutation == "wrong_steps":
        rows[1]["executed_policy_steps"] = 9
    elif mutation == "wrong_protocol":
        rows[1]["common_metrics"]["protocol_id"] = "other"
    elif mutation == "wrong_threshold":
        rows[1]["common_metrics"]["root_height_SR"]["threshold_m"] = 0.5
    elif mutation == "wrong_sr":
        rows[1]["common_metrics"]["root_height_SR"][
            "height_tracking_success"
        ] = False
    elif mutation == "missing_metric":
        rows[1]["common_metrics"]["metrics"].pop(
            "active_world_link_pos_error_m"
        )
    elif mutation == "negative_metric":
        rows[1]["common_metrics"]["metrics"][
            "active_world_link_pos_error_m"
        ] = -1
    elif mutation == "missing_worker":
        workers = 2
    result, summary, _ = run_aggregate(tmp_path, rows, ["a", "b"], workers)
    assert result.returncode != 0
    assert summary["status"] == "failed"
    assert summary["root_height_SR"]["root_height_SR_percent"] is None


def simulator_state_bytes(data):
    return {
        name: np.asarray(getattr(data, name)).tobytes()
        for name in ("qpos", "qvel", "ctrl", "qacc_warmstart", "xpos", "xquat")
    }


def test_passive_observer_global_local_and_full_trajectory_sr():
    mujoco = pytest.importorskip("mujoco")
    names = ["pelvis"] + [f"link{i}" for i in range(13)]
    children = "".join(
        f'<body name="link{i}" pos="{i / 10} 0 0">'
        '<geom size=".01" mass=".1"/></body>'
        for i in range(13)
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="pelvis" pos="0 0 1"><freejoint/>'
        '<geom size=".1" mass="1"/>'
        + children
        + "</body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names
    ]
    target = data.xpos[ids].copy()
    quaternions = data.xquat[ids].copy()
    target += np.array([0.1, 0.2, 0.3])
    before = simulator_state_bytes(data)
    tracker = metrics.MujocoMetricTracker(model, names, names[:5])
    tracker.observe(data, target, quaternions, 0)
    tracker.observe(data, data.xpos[ids], quaternions, 1)
    result = tracker.report(2)
    assert simulator_state_bytes(data) == before
    assert result["coverage_complete"]
    assert result["metrics"]["active_world_link_pos_error_m"] == pytest.approx(
        np.sqrt(0.14) / 2
    )
    assert result["metrics"]["active_local_link_pos_error_m"] == pytest.approx(
        0
    )
    assert not result["root_height_SR"]["height_tracking_success"]
    assert not tracker.report(3)["coverage_complete"]


@pytest.mark.parametrize("missing_worker", [False, True])
def test_python_api_matches_cli(tmp_path, missing_worker):
    rows = [row("first", world=0.1), row("second", height=0.3, world=0.5)]
    workers = 2 if missing_worker else 1
    _, cli_summary, _ = run_aggregate(tmp_path, rows, workers=workers)
    api_summary = aggregate_shards(
        phase_dir=tmp_path / "phase",
        workers=workers,
        expected_clips=2,
        selection_path=tmp_path / "selection.json",
        model="fixture",
        phase="full29",
        output_dir=tmp_path / "api_output",
    )
    assert api_summary == cli_summary
    assert (
        json.loads((tmp_path / "api_output/summary.json").read_text())
        == api_summary
    )


def test_python_api_refuses_existing_output(tmp_path):
    run_aggregate(tmp_path, [row("a")])
    before = (tmp_path / "aggregate/summary.json").read_bytes()
    with pytest.raises(ValueError, match="output-dir must be fresh"):
        aggregate_shards(
            phase_dir=tmp_path / "phase",
            workers=1,
            expected_clips=1,
            selection_path=tmp_path / "selection.json",
            model="fixture",
            phase="full29",
            output_dir=tmp_path / "aggregate",
        )
    assert (tmp_path / "aggregate/summary.json").read_bytes() == before


def test_shared_root_height_definition_matches_legacy():
    from holomotion.src.evaluation.metrics import (
        compute_root_height_error,
        root_height_success,
    )

    actual = np.array([0.9, 0.5, 1.0])
    reference = np.array([0.8, 0.75, 0.7])
    errors = compute_root_height_error(actual, reference)
    np.testing.assert_array_equal(errors, np.abs(actual - reference))
    maximum = float(np.max(errors))
    for threshold in (0.0, 0.25, 0.4):
        assert root_height_success(maximum, threshold) == bool(
            maximum <= threshold
        )
    assert root_height_success(0.25, 0.25)
    for invalid in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            root_height_success(0.0, invalid)


@pytest.mark.parametrize(
    "selected", [["pelvis"], ["link2", "pelvis"], ["link4"]]
)
def test_named_control_configuration_preserves_schema_order(selected):
    from holomotion.src.core.representation.link_observation.control_mask import (
        resolve_control_links,
    )

    names = ["pelvis"] + [f"link{i}" for i in range(13)]
    active, mask = resolve_control_links(
        names,
        mask_mode="custom",
        active_link_names=selected,
    )
    assert active == [name for name in names if name in selected]
    assert [
        name for name, enabled in zip(names, mask, strict=True) if enabled
    ] == active
    assert all(resolve_control_links(names)[1])


@pytest.mark.parametrize(
    "selected", [[], ["missing"], ["pelvis", "pelvis"], "pelvis"]
)
def test_bad_control_selection_is_rejected(selected):
    from holomotion.src.core.representation.link_observation.control_mask import (
        resolve_control_links,
    )

    with pytest.raises(ValueError):
        resolve_control_links(
            ["pelvis"],
            mask_mode="custom",
            active_link_names=selected,
        )


def test_yaml_configuration_controls_sr_and_checks_point_identity(tmp_path):
    config = tmp_path / "evaluation.yaml"
    config.write_text(
        "failure_pos_err_thresh_m: 0.4\nlink_eval:\n  mask_mode: custom\n"
        "  active_link_names: [pelvis]\n"
    )
    rows = [
        row("a", height=0.3, threshold=0.4),
        row("b", height=0.5, threshold=0.4),
    ]
    for item in rows:
        item["common_metrics"]["active_link_names"] = ["pelvis"]
    result, summary, _ = run_aggregate(
        tmp_path, rows, extra_args=["--config", str(config)]
    )
    assert result.returncode == 0, result.stderr
    assert summary["root_height_SR"]["threshold_m"] == 0.4
    assert summary["root_height_SR"]["root_height_SR_percent"] == 50
    assert summary["coverage"]["active_link_names"] == ["pelvis"]


@pytest.mark.parametrize(
    "overrides",
    [
        ["--failure-pos-err-thresh-m", "0.4"],
        ["--active-link-names", "pelvis"],
    ],
)
def test_cannot_mix_thresholds_or_control_sets(tmp_path, overrides):
    result, summary, _ = run_aggregate(
        tmp_path, [row("a")], extra_args=overrides
    )
    assert result.returncode != 0
    assert summary["root_height_SR"]["root_height_SR_percent"] is None


def test_configured_observer_uses_active_points_but_sr_always_uses_root():
    import mujoco

    names = ["pelvis"] + [f"link{i}" for i in range(13)]
    children = "".join(
        f'<body name="{name}"><geom size=".01" mass=".1"/></body>'
        for name in names[1:]
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="pelvis" pos="0 0 1"><freejoint/>'
        '<geom size=".1" mass="1"/>'
        + children
        + "</body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in names
    ]
    target = data.xpos[ids].copy()
    target[0, 2] += 0.3
    target[2, 0] += (
        10.0  # inactive link must not enter the active-point metric
    )
    for threshold in (0.25, 0.4):
        tracker = metrics.MujocoMetricTracker.from_config(
            model,
            names,
            {
                "failure_pos_err_thresh_m": threshold,
                "link_eval": {
                    "mask_mode": "custom",
                    "active_link_names": ["link0"],
                },
            },
        )
        tracker.observe(data, target, data.xquat[ids], 0)
        result = tracker.report(1)
        assert result["metrics"][
            "active_world_link_pos_error_m"
        ] == pytest.approx(0)
        assert result["root_height_SR"]["height_tracking_success"] == (
            threshold == 0.4
        )
        assert tracker.control_mask.sum() == 1


@pytest.mark.parametrize("root_index", [None, 0, 4])
def test_shared_position_error_preserves_framewise_formulas(root_index):
    from holomotion.src.evaluation.metrics import compute_position_error

    rng = np.random.default_rng(7)
    actual, reference = rng.normal(size=(2, 11, 14, 3))
    delta = actual - reference
    if root_index is not None:
        delta -= delta[:, [root_index], :]
    expected = np.linalg.norm(delta, axis=-1)
    np.testing.assert_array_equal(
        compute_position_error(actual, reference, root_index=root_index),
        expected,
    )
    for frame in range(11):
        np.testing.assert_array_equal(
            compute_position_error(
                actual[frame], reference[frame], root_index=root_index
            ),
            expected[frame],
        )


def test_translation_only_local_error_retains_heading_difference():
    from holomotion.src.evaluation.metrics import compute_position_error

    reference = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    actual = np.array([[2.0, 3.0, 1.0], [2.0, 4.0, 1.0]])
    np.testing.assert_allclose(
        compute_position_error(actual, reference, root_index=0),
        [0.0, np.sqrt(2)],
    )

# ============================================================================
# Merged from test_mujoco_hdf5_evaluation.py
# ============================================================================

# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""HDF5 loading, CPU evaluation, and fail-closed orchestration regressions."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import onnx
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.utils import setup_globals
from omegaconf import OmegaConf
from holomotion.tests.test_export_and_onnx import fixture_actor

from holomotion.src.evaluation.mujoco import hdf5 as runtime
from holomotion.src.deploy.export.checkpoint_parity import actor_example_from_flat
from holomotion.src.models.checkpoints import construct_checkpoint_actor
from holomotion.src.evaluation.mujoco.hdf5 import (
    build_hdf5_evaluation_dataset,
)
from holomotion.src.utils.config import setup_hydra_resolvers

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def hdf5_config(tmp_path):
    lengths = [8, 12]
    frames = sum(lengths)
    root_pos = np.zeros((frames, 3), dtype=np.float32)
    root_pos[:, 2] = 0.8
    root_rot = np.zeros((frames, 4), dtype=np.float32)
    root_rot[:, 3] = 1
    with h5py.File(tmp_path / "motions.h5", "w") as handle:
        handle["ref_root_pos"] = root_pos
        handle["ref_root_rot"] = root_rot
        handle["ref_dof_pos"] = np.zeros((frames, 29), dtype=np.float32)
    clips = {
        name: {
            "shard": 0,
            "start": start,
            "length": length,
            "metadata": {"motion_fps": 50.0},
        }
        for name, start, length in zip(
            ["short", "long"], [0, 8], lengths, strict=True
        )
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"hdf5_shards": [{"file": "motions.h5"}], "clips": clips})
    )
    urdf = (
        Path(__file__).resolve().parents[2]
        / "assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf"
    )
    return {
        "evaluation_data": {
            "manifest_path": str(manifest),
            "clip_names": ["short", "long"],
            "fk_robot_file_path": str(urdf),
            "reference_horizon": 5,
        }
    }


def test_hdf5_full_clips_load_into_existing_evaluator_without_npz(
    hdf5_config, tmp_path
):
    pytest.importorskip("cv2")
    pytest.importorskip("pytorch_kinematics")
    from holomotion.src.evaluation.eval_mujoco_sim2sim import MujocoEvaluator

    dataset, index = build_hdf5_evaluation_dataset(hdf5_config)
    try:
        assert set(index) == {"short", "long"}
        assert len(dataset) == 2
        for name, frames in [("short", 8), ("long", 12)]:
            sample = dataset[index[name]]
            assert sample.length == frames
            assert sample.tensors["ref_rg_pos"].shape[0] == frames
            evaluator = MujocoEvaluator.__new__(MujocoEvaluator)
            evaluator.config = SimpleNamespace(
                robot=SimpleNamespace(
                    body_names=dataset._fk_transform._fk.body_names,
                )
            )
            evaluator.num_actions = 29
            evaluator.n_fut_frames = 5
            arrays = {
                key: value.numpy()
                for key, value in sample.tensors.items()
                if key.startswith("ref_")
            }
            evaluator.load_motion_arrays(
                arrays, motion_key=name, reference_horizon=5
            )
            assert evaluator.n_motion_frames == frames
            assert evaluator.eval_motion_key == name
            np.testing.assert_array_equal(
                evaluator.ref_global_translation, arrays["ref_rg_pos"]
            )
            np.testing.assert_array_equal(
                evaluator.ref_global_rotation_quat_xyzw, arrays["ref_rb_rot"]
            )
        assert not list(tmp_path.rglob("*.npz"))
    finally:
        dataset.close()


@pytest.mark.parametrize("names", [["missing"], ["short", "short"], []])
def test_hdf5_rejects_wrong_or_duplicate_selection(hdf5_config, names):
    hdf5_config["evaluation_data"]["clip_names"] = names
    with pytest.raises(ValueError):
        build_hdf5_evaluation_dataset(hdf5_config)


def test_hdf5_selection_json_and_horizon(hdf5_config, tmp_path):
    pytest.importorskip("pytorch_kinematics")
    selection = tmp_path / "selected.json"
    selection.write_text(json.dumps({"val_handpicked_motion_names": ["long"]}))
    options = hdf5_config["evaluation_data"]
    options["selection_path"] = str(selection)
    options["clip_names"] = None
    dataset, index = build_hdf5_evaluation_dataset(hdf5_config)
    try:
        assert list(index) == ["long"]
        assert dataset[index["long"]].length == 12
    finally:
        dataset.close()
    options["reference_horizon"] = 12
    with pytest.raises(ValueError, match="future horizon"):
        build_hdf5_evaluation_dataset(hdf5_config)


def test_gate_requires_matching_identity_and_eight_fp32_steps(tmp_path):
    gate = tmp_path / "gate.json"
    passed = {
        "status": "passed",
        "checked_steps": 8,
        "identity_sha256": "same",
        "torch_allow_tf32": False,
    }
    for field, value in (
        ("status", "failed"),
        ("checked_steps", 7),
        ("identity_sha256", "different"),
        ("torch_allow_tf32", True),
    ):
        gate.write_text(json.dumps({**passed, field: value}))
        with pytest.raises(ValueError):
            runtime.verify_attestation(gate, {"sha256": "same"})
    gate.write_text(json.dumps(passed))
    runtime.verify_attestation(gate, {"sha256": "same"})


def test_failed_gate_never_launches_workers_or_aggregation(
    tmp_path, monkeypatch
):
    config = OmegaConf.create(
        {"evaluation_run": {"output_dir": str(tmp_path / "result")}}
    )
    monkeypatch.setattr(
        runtime, "resolve_hdf5_config", lambda cfg: (cfg, ["clip"])
    )
    monkeypatch.setattr(
        runtime, "runtime_identity", lambda cfg: {"sha256": "identity"}
    )
    stages = []

    def fail_gate(path, *args):
        stages.append(args)
        raise RuntimeError("parity failed")

    monkeypatch.setattr(runtime, "launch_stage", fail_gate)
    with pytest.raises(RuntimeError, match="parity failed"):
        runtime.run_hdf5_evaluation(config)
    assert stages == [("--gate",)]
    assert not (tmp_path / "result/done.json").exists()
    assert (tmp_path / "result/failed.json").is_file()


def test_full_cpu_hdf5_gate_rollout_mask_and_aggregation(tmp_path, monkeypatch):
    """Test real PD rollout, not model quality, using a small random actor."""
    # The shipped recipe uses repository-relative asset paths.
    pytest.importorskip("pytorch_kinematics")
    monkeypatch.chdir(ROOT)
    setup_globals()
    setup_hydra_resolvers()
    with initialize_config_dir(
        config_dir=str(ROOT / "holomotion/config"), version_base=None
    ):
        train = compose(
            config_name="training/motion_tracking/ppo/isaaclab"
        )
    OmegaConf.set_struct(train, False)
    train.experiment_name = "fixture"
    train.num_envs = 1
    train.num_processes = 1
    train.main_process = True
    train.process_id = 0
    train.headless = True
    train.motion_h5_path = str(tmp_path / "data")
    train.experiment_save_dir = str(tmp_path / "model")
    cfg_actor, actor = fixture_actor(include_error_terms=True, frames=5)
    train.algo = OmegaConf.merge(train.algo, cfg_actor.algo)
    train.algo.config.module_dict.actor = (
        cfg_actor.algo.config.module_dict.actor
    )
    actor = construct_checkpoint_actor(
        train, actor_example_from_flat(torch.zeros(1, 1378), train)
    )
    model_root = tmp_path / "model"
    actor_dir = model_root / "model_0/actor"
    actor_dir.mkdir(parents=True)
    torch.save(actor.state_dict(), actor_dir / "pytorch_model.bin")
    onnx_path = model_root / "exported/model_0.onnx"
    onnx_path.parent.mkdir()
    actor.export_onnx(onnx_path)
    graph = onnx.load(onnx_path)
    metadata = {
        "joint_names": ",".join(train.robot.dof_names),
        "action_scale": ",".join(["0.1"] * 29),
        "joint_stiffness": ",".join(["20"] * 29),
        "joint_damping": ",".join(["2"] * 29),
        "default_joint_pos": ",".join(["0"] * 29),
    }
    onnx.helper.set_model_props(graph, metadata)
    onnx.save(graph, onnx_path)
    # Keep G1 inertias, joints and collisions; omit visual meshes.
    xml = ET.parse(ROOT / "assets/robots/unitree/G1/29dof/g1_29dof.xml")
    for parent in xml.iter():
        for child in list(parent):
            if child.tag == "mesh" or (
                child.tag == "geom" and "mesh" in child.attrib
            ):
                parent.remove(child)
    xml_path = tmp_path / "g1_primitives.xml"
    xml.write(xml_path)
    data = tmp_path / "data"
    data.mkdir()
    lengths = [13, 15]
    frames = sum(lengths)
    pos = np.zeros((frames, 3), np.float32)
    pos[:, 2] = 0.8
    rot = np.zeros((frames, 4), np.float32)
    rot[:, 3] = 1
    with h5py.File(data / "motions.h5", "w") as h5:
        h5["ref_root_pos"] = pos
        h5["ref_root_rot"] = rot
        h5["ref_dof_pos"] = np.zeros((frames, 29), np.float32)
    manifest = {
        "hdf5_shards": [{"file": "motions.h5"}],
        "clips": {
            name: {
                "shard": 0,
                "start": start,
                "length": length,
                "metadata": {"motion_fps": 50.0},
            }
            for name, start, length in zip(
                ("a", "b"), (0, 13), lengths, strict=True
            )
        },
    }
    (data / "manifest.json").write_text(json.dumps(manifest))
    OmegaConf.save(train, model_root / "config.yaml")
    with initialize_config_dir(
        config_dir=str(ROOT / "holomotion/config"), version_base=None
    ):
        evaluation = compose(config_name="evaluation/standalone/mujoco")
    cfg = OmegaConf.merge(
        train,
        evaluation,
        {
            "ckpt_onnx_path": str(onnx_path),
            "use_gpu": False,
            "headless": True,
            "robot_xml_path": str(xml_path),
            "link_eval": {
                "mask_mode": "custom",
                "active_link_names": ["pelvis"],
            },
            "evaluation_data": {
                "backend": "hdf5_v2",
                "manifest_path": str(data / "manifest.json"),
                "clip_names": ["a", "b"],
                "reference_horizon": 5,
            },
            "evaluation_run": {
                "output_dir": str(tmp_path / "result"),
                "workers": 2,
                "gpus": 1,
                "phase": "pelvis",
            },
        },
    )
    summary = runtime.run_hdf5_evaluation(cfg)
    assert summary["pelvis"]["status"] == "completed"
    assert summary["pelvis"]["coverage"]["active_link_names"] == ["pelvis"]
    assert summary["pelvis"]["coverage"]["completed_clips"] == 2
    gate = json.loads((tmp_path / "result/checkpoint_parity.json").read_text())
    assert gate["status"] == "passed" and gate["checked_steps"] == 8
    for worker in range(2):
        row = json.loads(
            (
                tmp_path
                / f"result/pelvis/results/worker{worker}/per_clip.json"
            ).read_text()
        )[0]
        assert row["executed_policy_steps"] == row["reference_frames"] - 5
    assert not list(tmp_path.rglob("*.npz"))
    with pytest.raises(FileExistsError):
        runtime.run_hdf5_evaluation(cfg)


@pytest.mark.parametrize(
    "names", [["same", "same"], ["../escape"], ["/absolute"], []]
)
def test_group_names_reject_duplicates_and_unsafe_paths(names):
    cfg = OmegaConf.create(
        {
            "evaluation_run": {
                "groups": [
                    {"name": name, "link_eval": {"mask_mode": "all14"}}
                    for name in names
                ]
            }
        }
    )
    with pytest.raises(ValueError):
        runtime.evaluation_groups(cfg)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"evaluation_data": {"backend": "hdf5"}}, "backend=hdf5_v2"),
        (
            {"ckpt_onnx_root_dir": "/unused/models"},
            "one explicit ckpt_onnx_path",
        ),
        (
            {"ckpt_onnx_names": ["a.onnx", "b.onnx"]},
            "one explicit ckpt_onnx_path",
        ),
        ({"ckpt_onnx_names": []}, "one explicit ckpt_onnx_path"),
        ({"metric_calculation": "per_frame"}, "metric_calculation=per_clip"),
        ({"generate_report": True}, "generate_report is unsupported"),
        ({"dump_onnx_io_npy": True}, "dump_onnx_io_npy is unsupported"),
        ({"max_policy_steps": 20}, "max_policy_steps must be 0"),
    ],
)
def test_hdf5_rejects_unsupported_options_before_opening_inputs(
    settings, message
):
    config = OmegaConf.merge(
        {
            "evaluation_data": {"backend": "hdf5_v2"},
            "evaluation_run": {"output_dir": None},
        },
        settings,
    )
    with pytest.raises(ValueError, match=message):
        runtime.resolve_hdf5_config(config)


def test_npz_only_options_are_reported_as_ignored():
    config = OmegaConf.create(
        {
            "evaluation_data": {"backend": "hdf5_v2"},
            "evaluation_run": {"output_dir": None},
            "link_observation": {"enabled": True},
            "dof_mode": "23",
            "ray_actors_per_gpu": 16,
            "dump_npzs": True,
        }
    )
    with pytest.warns(
        UserWarning, match="ignores NPZ-only options"
    ) as warnings:
        with pytest.raises(ValueError, match="fresh directory"):
            runtime.resolve_hdf5_config(config)
    assert len(warnings) == 1
    assert "link_eval" in str(warnings[0].message)
    assert "evaluation_run.workers" in str(warnings[0].message)


@pytest.mark.parametrize("backend", ["hdf5", "hdf5_v22", "invalid"])
def test_existing_entry_rejects_unknown_backend(monkeypatch, backend):
    pytest.importorskip("ray")
    pytest.importorskip("cv2")
    from holomotion.src.evaluation.mujoco import batch as entry

    monkeypatch.setattr(
        entry.hydra.utils, "get_original_cwd", lambda: str(ROOT)
    )
    monkeypatch.setattr(entry, "process_config", lambda config: config)
    config = OmegaConf.create({"evaluation_data": {"backend": backend}})
    with pytest.raises(ValueError, match="npz or hdf5_v2"):
        entry.run_mujoco_sim2sim_eval(config)


def test_existing_entry_dispatches_hdf5_v2(monkeypatch):
    pytest.importorskip("ray")
    pytest.importorskip("cv2")
    from holomotion.src.evaluation.mujoco import batch as entry

    monkeypatch.setattr(
        entry.hydra.utils, "get_original_cwd", lambda: str(ROOT)
    )
    monkeypatch.setattr(entry, "process_config", lambda config: config)
    config = OmegaConf.create({"evaluation_data": {"backend": "hdf5_v2"}})
    seen = []

    def run(cfg):
        seen.append(cfg)
        return "delegated"

    monkeypatch.setattr(runtime, "run_hdf5_evaluation", run)
    assert entry.run_mujoco_sim2sim_eval(config) == "delegated"
    assert seen == [config]

# ============================================================================
# Merged from test_recorded_pose_rendering.py
# ============================================================================

"""Recorded-pose timeline validation, independent of cluster submission."""

import numpy as np
import pytest

pytest.importorskip("mujoco", reason="Recorded-pose rendering requires MuJoCo")
from holomotion.src.evaluation.rendering import recorded as renderer


def test_complete_failure_trace_can_continue_after_first_failure():
    renderer.validate_render_timeline(np.ones(20), 0, 20, 4, True)


@pytest.mark.parametrize(
    "active",
    [
        np.ones(4),
        np.r_[np.ones(4), np.zeros(16)],
        np.r_[np.ones(4), False, np.ones(15)],
    ],
)
def test_missing_failed_frames_cannot_be_frozen_or_padded(active):
    with pytest.raises(ValueError, match="refusing to freeze"):
        renderer.validate_render_timeline(active, 0, 20, 4, True)


@pytest.mark.parametrize("first", [0, 21])
def test_failure_marker_cannot_escape_video(first):
    with pytest.raises(ValueError, match="outside"):
        renderer.validate_render_timeline(np.ones(20), 0, 20, first, True)
