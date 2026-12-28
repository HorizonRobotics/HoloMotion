"""Compatibility checks against an external, compatible official HumanTracker checkout."""

from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys

import numpy as np
import pytest

source = os.environ.get("HUMANTRACKER_SOURCE")
if source:
    sys.path.insert(0, str(Path(source).resolve() / "src"))
metric = pytest.importorskip(
    "humantracker.eval.core.termination_metrics",
    reason="Install a compatible official HumanTracker checkout, or set HUMANTRACKER_SOURCE",
)
from humantracker.eval.core.keypoints import KPT_NAMES
from holomotion.src.evaluation.humantracker import metrics as adapter


def fake_model():
    return SimpleNamespace(
        nv=35, body=lambda name: SimpleNamespace(id=KPT_NAMES.index(name))
    )


def history(count=5, first=None, xy_shift=0.0):
    states = []
    poses = np.tile(np.eye(4), (count, 14, 1, 1))
    poses[:, :, 2, 3] = 0.8
    for i in range(count):
        q = np.zeros(36)
        q[2] = 0.8
        q[3] = 1.0
        q[0] = xy_shift
        pos = np.zeros((14, 3))
        pos[:, 2] = 0.8
        pos[:, 0] = xy_shift
        if first is not None and i + 1 >= first:
            pos[3, 2] -= 0.3 + 0.05 * (i + 1 - first)
        states.append(
            dict(
                qpos=q,
                qvel=np.zeros(35),
                xpos=pos,
                xmat=np.tile(np.eye(3), (14, 1, 1)),
                site_xpos=np.zeros((2, 3)),
            )
        )
    return states, dict(
        qpos=np.tile(states[0]["qpos"], (count, 1)),
        qvel=np.zeros((count, 35)),
        kpt2gv_pose=poses,
    )


@pytest.mark.parametrize(
    "first,success", [(None, True), (3, False), (5, True)]
)
def test_official_metric_and_final_frame_boundary_remain_unchanged(
    first, success
):
    states, ref = history(first=first)
    backend = SimpleNamespace(
        calculate_trajectory_length=metric.calculate_trajectory_length
    )
    original = backend.calculate_trajectory_length
    with adapter.capture_official_metric(backend) as captured:
        actual = backend.calculate_trajectory_length(
            states, ref, fake_model(), "whole_body"
        )
    assert backend.calculate_trajectory_length is original
    assert (
        captured["first_violation_step"] == first
        and captured["success"] is success
    )
    expected = 5 if first is None else first
    assert actual == (expected / 5, expected)
    assert len(captured["states"]) == 5


def test_navigation_rule_does_not_become_world_distance_or_mask_rule():
    states, ref = history(xy_shift=10.0)
    assert metric.calculate_trajectory_length(
        states, ref, fake_model(), "whole_body"
    ) == (1.0, 5)
    states, ref = history(
        first=2
    )  # Ankle is outside VR3, but official SR still checks it.
    assert metric.calculate_trajectory_length(
        states, ref, fake_model(), "whole_body"
    ) == (0.4, 2)


def test_actual_canonical_loop_runs_policy_through_failure_without_reset_zero_or_freeze(
    tmp_path, monkeypatch
):
    from humantracker.eval.backends import sim2real as official

    states, ref = history(first=3)
    count = len(states)

    class Data:
        def __init__(self, model):
            self.qpos = np.zeros(36)
            self.qvel = np.zeros(35)
            self.ctrl = np.zeros(29)
            self.actuator_force = np.zeros(29)
            self.xpos = np.zeros((14, 3))
            self.xmat = np.tile(np.eye(3), (14, 1, 1))
            self.site_xpos = np.zeros((2, 3))
            self.time = 0.0

    made = []

    def make_data(model):
        made.append(1)
        return Data(model)

    model = fake_model()

    class Policy:
        def __init__(self):
            self.state_processor = SimpleNamespace(
                root_pos_w=np.zeros(3),
                root_quat_w=np.array([1.0, 0.0, 0.0, 0.0]),
                root_lin_vel_w=np.zeros(3),
                root_ang_vel_b=np.zeros(3),
                joint_pos=np.zeros(29),
                joint_vel=np.zeros(29),
                joint_torque=np.zeros(29),
                low_state_tick=0,
            )
            self.state_dict = {"action": np.ones(29)}
            self.total_inference_cnt = 0
            self.counter = 0
            self.resets = 0

        def reset(self):
            self.resets += 1

        def step(self):
            self.counter += 1
            target = np.full(29, 0.25 + self.counter * 0.01)
            return target, np.zeros(29), np.zeros(29), np.ones(29), np.ones(29)

    policy = Policy()
    applied = []

    def synthetic_step(context, data, command):
        index = len(applied)
        applied.append(command[0].copy())
        state = states[index]
        for name in ("qpos", "qvel", "xpos", "xmat", "site_xpos"):
            setattr(data, name, state[name].copy())
        data.qpos[0] = index * 0.1
        data.qpos[7:] = index
        data.time += 0.02

    monkeypatch.setattr(official.mujoco, "MjData", make_data)
    monkeypatch.setattr(official.mujoco, "mj_forward", lambda *a: None)
    monkeypatch.setattr(official, "load_ref_traj", lambda path: ref)
    monkeypatch.setattr(official, "_apply_command", synthetic_step)
    monkeypatch.setattr(
        official, "calculate_joint_tracking_error", lambda *a: (0.0, 0.0)
    )
    monkeypatch.setattr(
        official, "calculate_kpt_mae_error", lambda *a: (0.0, 0.0)
    )
    monkeypatch.setattr(
        official, "calculate_root_tracking_error", lambda *a: (0.0, 0.0, 0.0)
    )
    monkeypatch.setattr(official, "extract_frame_fields", lambda *a: {})
    monkeypatch.setattr(
        official,
        "compute_smoothness_metrics",
        lambda *a, **kw: {"joint_jerk_mean": 0.0},
    )
    monkeypatch.setattr(
        official, "compute_contact_consistency_from_height", lambda *a: {}
    )
    monkeypatch.setattr(
        official,
        "sequence_features_from_history",
        lambda *a, **kw: (None, None),
    )
    monkeypatch.setattr(
        official,
        "score_reward_model",
        lambda *a: {"score": 0.5, "score_frames": count},
    )
    (tmp_path / "run_config.json").write_text(
        json.dumps(
            {
                "physics_profile": "humantracker",
                "physics_initialization": "zero_velocity",
            }
        )
    )
    motion = tmp_path / "motions" / "test.pkl"
    motion.parent.mkdir()
    motion.write_bytes(b"synthetic metadata only")
    args = SimpleNamespace(
        seed=0,
        g3_root=str(tmp_path),
        mocap_path=str(motion.parent),
        motion_view=str(tmp_path),
        sim_dt=0.005,
        termination_metric="whole_body",
        rollout_dir="",
        tracker="test",
    )
    context = dict(
        args=args,
        model=model,
        policy=policy,
        runtime_factory=lambda *a: policy,
        reward_model=None,
    )
    with adapter.capture_official_metric(official) as captured:
        result = official.evaluate(context, (0, str(motion), "Daily", ""))
    assert (
        result["length_ratio"] == 0.6
        and result["termination_step"] == 3
        and result["total_frames"] == 5
    )
    assert (
        policy.counter == 5
        and policy.total_inference_cnt == 5
        and policy.resets == 1
        and len(made) == 1
    )
    assert len(applied) == 5 and all(np.any(value != 0) for value in applied)
    assert (
        captured["states"][-1]["qpos"][0] > 0.2
        and captured["states"][-1]["qpos"][7] == 4
    )
    assert (
        captured["first_violation_step"] == 3 and len(captured["states"]) == 5
    )


def test_official_result_field_names_and_train_val_summary_contract():
    from humantracker.eval.core.summary import (
        compute_overall_summary,
        compute_category_summary,
    )

    records = [
        dict(
            length_ratio=1.0 if i % 4 != 3 else 0.6,
            total_frames=500,
            joint_pos_mae=0.1,
            joint_vel_mae=0.2,
            root_pos_err_mm=5.0,
            root_vel_err_mms=6.0,
            root_yaw_err=0.02,
            kpt_pos_mae=0.03,
            kpt_rot_mae=0.04,
            score=0.5,
            score_frames=500,
            joint_jerk_mean=1.0,
        )
        for i in range(8)
    ]
    overall = compute_overall_summary(records)
    assert (
        overall["total"] == 8
        and overall["valid"] == 8
        and overall["success_count"] == 6
        and overall["success_rate"] == 0.75
    )
    for split, subset in [("train", records[:4]), ("val", records[4:])]:
        summary = compute_category_summary(split, subset)
        assert (
            summary["category"] == split
            and summary["total"] == 4
            and summary["success_rate"] == 0.75
        )
        assert summary["MPJPE"] == pytest.approx(0.1) and summary[
            "score"
        ] == pytest.approx(0.5)
