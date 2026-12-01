"""No-action regression checks for the isolated SuperMimic adapters."""

import copy
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from holodeploy.core.config import expand_env, load_yaml
from holodeploy.core.types import CommandFrame, RobotState

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("fall_index", [None, 180, 225])
def test_simulation_separates_tracking_and_recovery_falls(fall_index):
    spec = importlib.util.spec_from_file_location(
        "simulate_supermimic", ROOT / "scripts/simulate_supermimic.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    samples = {
        "time": np.arange(250) / 50,
        "fsm": np.where(np.arange(250) < 225, "ACTIVE", "HOLD"),
        "height": np.full(250, 0.8),
        "tilt": np.zeros(250),
        "joint_error": np.full(250, 0.1),
    }
    if fall_index is not None:
        samples["height"][fall_index] = 0.3
    metrics = module.trajectory_metrics(samples, 1.0)
    assert metrics["active_coverage"] == 1.0
    assert metrics["fell_during_tracking"] == (fall_index == 180)
    assert metrics["fell_during_recovery"] == (fall_index == 225)
    assert metrics["first_fall_time_s"] == (
        fall_index / 50 if fall_index is not None else None
    )
    assert metrics["joint_rmse_active_rad"] == pytest.approx(0.1)


@pytest.mark.parametrize("kind", ["mlp", "transformer"])
def test_profiles_are_separate_simulation_entries(kind):
    config = expand_env(
        load_yaml(ROOT / f"configs/profiles/sim_supermimic_{kind}.yaml")
    )
    assert config["controller"]["kind"] == f"supermimic_{kind}"
    assert config["hal"]["kind"] == "mujoco"
    assert config["controller"]["require_pinned_sha256"] is True
    assert config["sources"]["clip"]["kind"] == "supermimic_clip"
    assert not config["sources"]["clip"]["loop"]
    assert config["controller"]["stand_blend_s"] == 1.0
    assert config["runtime"]["hold_prepare_s"] == 3.0
    assert config["guard"]["hold_torque_continuity"] is True
    original = expand_env(
        load_yaml(ROOT / "configs/profiles/sim_holomotion_v2.yaml")
    )
    assert original["controller"]["kind"] == "holomotion_link"
    assert original["sources"]["clip"]["kind"] == "holomotion_clip"


@pytest.fixture(params=["mlp", "transformer"])
def artifact(request):
    base = os.environ.get("SUPERMIMIC_ARTIFACTS")
    if not base:
        pytest.skip("set SUPERMIMIC_ARTIFACTS for exported-model checks")
    path = Path(base) / request.param
    manifest = json.loads((path / "manifest.json").read_text())
    return path, manifest


def configuration(path, manifest):
    return {
        "kind": manifest["kind"],
        "manifest": str(path / "manifest.json"),
        "model": str(path / "policy.onnx"),
        "providers": "cpu",
    }


def sample(path):
    fixture = next((path / "verification").glob("*.npz"))
    with np.load(fixture, allow_pickle=False) as data:
        proprio = data["proprio"][0]
        current = data["current_reference"][0]
        state = RobotState(
            stamp_ns=0,
            q=proprio[:29],
            dq=proprio[29:58],
            tau=np.zeros(29),
            base_quat_wxyz=proprio[61:65],
            base_gyro=proprio[58:61],
            base_acc=np.zeros(3),
        )
        frame = CommandFrame(
            joint_reference=current[7:].reshape(1, 29),
            root_reference=current[:7].reshape(1, 7),
            extras={"supermimic_reference_v1": data["reference"][0]},
        )
    return state, frame


def test_reset_and_invalid_reference(artifact):
    from holodeploy.rs import RustController

    path, manifest = artifact
    controller = RustController(
        str(ROOT / "configs/robots/unitree_g1.yaml"),
        configuration(path, manifest),
    )
    controller.load()
    state, frame = sample(path)
    try:
        controller.reset(state)
        first = controller.step(state, frame).q.copy()
        controller.step(state, frame)
        assert controller.telemetry()["step_idx"] == 2
        controller.reset(state)
        np.testing.assert_array_equal(controller.step(state, frame).q, first)
        with pytest.raises(Exception, match="missing supermimic_reference"):
            controller.step(state, CommandFrame())
        invalid = copy.deepcopy(frame)
        invalid.extras["supermimic_reference_v1"][0] = np.nan
        with pytest.raises(Exception, match="invalid SuperMimic reference"):
            controller.step(state, invalid)
        invalid = copy.deepcopy(frame)
        invalid.stamp_ns = -200_000_000
        with pytest.raises(Exception, match="stale"):
            controller.step(state, invalid)
        for stale_flag in ([1.0], [], [float("nan")], [0.0, 1.0]):
            invalid = copy.deepcopy(frame)
            invalid.extras["reference_stale"] = stale_flag
            with pytest.raises(Exception, match="stale/invalid SuperMimic"):
                controller.step(state, invalid)
    finally:
        controller.close()


def test_model_and_provider_contracts_reject_mismatch(artifact, tmp_path):
    from holodeploy.rs import RustController

    path, manifest = artifact
    config = configuration(path, manifest)
    config["providers"] = ["cpu"]
    with pytest.raises(Exception, match="providers"):
        RustController(str(ROOT / "configs/robots/unitree_g1.yaml"), config)
    config = configuration(path, manifest)
    config["sha256"] = "0" * 64
    with pytest.raises(Exception, match="SHA-256 mismatch"):
        RustController(str(ROOT / "configs/robots/unitree_g1.yaml"), config)
    changed = copy.deepcopy(manifest)
    changed["kp"][0] += 1
    modified = tmp_path / "manifest.json"
    modified.write_text(json.dumps(changed))
    config = configuration(path, manifest)
    config["manifest"] = str(modified)
    controller = RustController(
        str(ROOT / "configs/robots/unitree_g1.yaml"), config
    )
    with pytest.raises(Exception, match="manifests differ"):
        controller.load()


def test_activation_heading_invariance_with_tilt_and_memory(artifact):
    from holodeploy.core.math3d import quat_from_yaw, quat_mul
    from holodeploy.rs import RustController

    path, manifest = artifact
    controller = RustController(
        str(ROOT / "configs/robots/unitree_g1.yaml"),
        configuration(path, manifest),
    )
    controller.load()
    state, frame = sample(path)
    try:
        controller.reset(state)
        baseline = [controller.step(state, frame).q.copy() for _ in range(8)]
        for degrees in (-180, -90, -45, 45, 90, 180):
            rotated = copy.deepcopy(state)
            rotated.base_quat_wxyz = quat_mul(
                quat_from_yaw(np.deg2rad(degrees)), state.base_quat_wxyz
            )
            controller.reset(rotated)
            for expected in baseline:
                np.testing.assert_allclose(
                    controller.step(rotated, frame).q,
                    expected,
                    atol=1e-4,
                    rtol=0,
                )
    finally:
        controller.close()


@pytest.mark.parametrize("mode, passed", [("ACTIVE", True), ("HOLD", False)])
def test_live_simulation_requires_active_coverage(mode, passed):
    spec = importlib.util.spec_from_file_location(
        "simulate_supermimic_live",
        ROOT / "scripts/simulate_supermimic_live.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    samples = {
        "time": 3.9 + np.arange(50) / 50,
        "fsm": np.full(50, mode),
        "height": np.full(50, 0.8),
        "tilt": np.zeros(50),
        "joint_error": np.zeros(50),
    }
    assert (
        module.trajectory_metrics(samples, 1.0, None, "HOLD")["passed"]
        == passed
    )
    assert not module.trajectory_metrics(samples, 1.0, "failed", "HOLD")[
        "passed"
    ]
    assert not module.trajectory_metrics(samples, 1.0, None, "ACTIVE")[
        "passed"
    ]


def test_transformer_consumes_canonical_rotations_once(artifact):
    from holodeploy.core.math3d import quat_to_matrix, yaw_from_quat
    from holodeploy.rs import RustController

    path, manifest = artifact
    if manifest["kind"] != "supermimic_transformer":
        pytest.skip("Transformer-specific observation")
    fixture = json.loads(
        (
            ROOT
            / "rust/crates/hd-app/tests/fixtures"
            / "supermimic_live_reference.json"
        ).read_text()
    )
    controller = RustController(
        str(ROOT / "configs/robots/unitree_g1.yaml"),
        configuration(path, manifest),
    )
    controller.load()
    try:
        for sample in fixture["samples"]:
            current = np.asarray(fixture["qpos"][sample["index"]])
            state = RobotState(
                q=current[7:],
                dq=np.zeros(29),
                tau=np.zeros(29),
                base_quat_wxyz=current[3:7],
                base_gyro=np.zeros(3),
                base_acc=np.zeros(3),
                stamp_ns=1_000_000_000,
            )
            reference = np.asarray(sample["reference"])
            frame = CommandFrame(
                stamp_ns=state.stamp_ns,
                joint_reference=current[7:].reshape(1, 29),
                root_reference=current[:7].reshape(1, 7),
                extras={"supermimic_reference_v1": reference},
            )
            controller.reset(state)
            controller.step(state, frame)
            observation = np.asarray(controller.telemetry()["obs"])
            yaw_delta = np.arctan2(
                reference[769], reference[770]
            ) - yaw_from_quat(state.base_quat_wxyz)
            np.testing.assert_allclose(
                observation[39:41],
                [np.sin(yaw_delta), np.cos(yaw_delta)],
                atol=1e-5,
            )
            rotation = quat_to_matrix(state.base_quat_wxyz)
            expected = (
                rotation.T[None] @ reference[1274:].reshape(10, 3, 2)
            ).reshape(-1)
            np.testing.assert_allclose(observation[544:], expected, atol=1e-5)
    finally:
        controller.close()
