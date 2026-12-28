"""Public HumanTracker protocol, observation adapters, and policy bridge tests."""
from __future__ import annotations


# ============================================================================
# Merged from test_humantracker_protocol.py
# ============================================================================

"""Public HumanTracker protocol and sparse-mask contracts; no platform runtime."""

from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch

from holomotion.src.evaluation.humantracker import adapters, protocol
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.data.rollout.windows import MODES

NAMES = list(TrajectoryContract().link_names)


def protocol_spec():
    return dict(
        evaluation_protocol=protocol.PROTOCOL,
        physics_profile="humantracker",
        fixed_cases="pinned.json",
        students=[{"name": "latest"}],
        modes=["VR-3", "VR-5", "WholeBody-14"],
        humantracker=dict(
            physics_profile="humantracker",
            physics_initialization="zero_velocity",
            termination_metric="whole_body",
            control_hz=50,
            physics_hz=200,
            complete_rollout_after_first_violation=True,
        ),
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("physics_profile", "fixed_plane"),
        ("physics_initialization", "reference_pose_velocity"),
        ("termination_metric", "trunk"),
        ("control_hz", 25),
        ("complete_rollout_after_first_violation", False),
    ],
)
def test_explicit_canonical_contract_rejects_native_or_truncated_protocol(
    key, value
):
    spec = protocol_spec()
    assert protocol.validate_protocol(spec)
    spec["humantracker"][key] = value
    with pytest.raises(ValueError):
        protocol.validate_protocol(spec)


def sparse_protocol_spec(mode):
    return dict(
        evaluation_protocol=protocol.PROTOCOL,
        seed=0,
        fixed_cases="fixed",
        students=[{"name": "mlp"}],
        modes=[mode],
        save_trajectories=False,
        validation_dataset=dict(
            frame_policy="full_clip",
            split="val",
            manifest="original",
            manifest_sha256="a" * 64,
            expected_clips=1646,
        ),
        humantracker=dict(
            physics_profile="humantracker",
            physics_initialization="zero_velocity",
            termination_metric="whole_body",
            control_hz=50,
            physics_hz=200,
            complete_rollout_after_first_violation=True,
        ),
    )


@pytest.mark.parametrize("mode", ["random", "Pelvis-1"])
def test_unsupported_modes_are_rejected(mode):
    with pytest.raises(ValueError):
        protocol.validate_protocol(sparse_protocol_spec(mode))


@pytest.mark.parametrize("mode,count", [("VR-3", 3), ("VR-5", 5)])
def test_student_uses_actual_mask_and_hidden_reference_values_are_zero(
    mode, count
):
    mask = torch.zeros(1, 14)
    mask[:, MODES[mode]] = 1
    commands = torch.zeros(1, 5, 143)
    commands[..., 126:140] = mask[:, None]
    b = NS(
        atomic_observer=NS(command=NS(link_mask=mask)),
        last_commands=commands,
        contract=TrajectoryContract().shortened(5),
    )
    r = adapters.validate_mlp_command_mask(b)
    assert r["active_link_count"] == count and r[
        "active_link_names"
    ] == adapters.mode_link_names(NAMES, mode)
    commands[0, 0, 9] = 1  # hidden left-hip link
    with pytest.raises(ValueError, match="leaked"):
        adapters.validate_mlp_command_mask(b)
    commands[0, 0, 9] = 0
    commands[..., 126:140] = 1
    with pytest.raises(ValueError, match="mask differs"):
        adapters.validate_mlp_command_mask(b)


@pytest.mark.parametrize("mode,count", [("VR-3", 3), ("VR-5", 5)])
def test_teacher_checks_actual_packed_mask_and_hidden_features(mode, count):
    mask = np.zeros(14, np.float32)
    mask[MODES[mode]] = 1
    a = NS(
        link_names=NAMES,
        offsets=[1, 2, 3, 4, 5],
        requested_mask=torch.tensor(mask)[None],
        atomic={
            "actor_link_link_mask": mask.copy(),
            "actor_link_target_pos": np.zeros(5 * 14 * 3),
            "actor_link_target_rot6d": np.zeros(5 * 14 * 6),
        },
    )
    p = NS(
        native=NS(
            obs_builder=NS(link_adapter=a), dof_names_onnx=list(range(29))
        ),
        num_actions=29,
    )
    r = adapters.validate_teacher_command_mask(p, mode, packed=True)
    assert (
        r["active_link_count"] == count and r["hidden_reference_values_zero"]
    )
    a.atomic["actor_link_target_pos"][3] = 1
    with pytest.raises(ValueError, match="leaked"):
        adapters.validate_teacher_command_mask(p, mode, packed=True)
    a.atomic["actor_link_target_pos"][3] = 0
    a.atomic["actor_link_link_mask"] = np.ones(14)
    with pytest.raises(ValueError, match="packed command"):
        adapters.validate_teacher_command_mask(p, mode, packed=True)


def trace_protocol_spec():
    return dict(
        evaluation_protocol=protocol.PROTOCOL,
        fixed_cases="fixed",
        students=[{"name": "mlp"}],
        modes=["WholeBody-14"],
        save_trajectories=False,
        validation_dataset=dict(
            frame_policy="full_clip",
            split="val",
            manifest="same1646",
            manifest_sha256="a" * 64,
            expected_clips=1646,
        ),
        humantracker=dict(
            physics_profile="humantracker",
            physics_initialization="zero_velocity",
            termination_metric="whole_body",
            control_hz=50,
            physics_hz=200,
            complete_rollout_after_first_violation=True,
        ),
    )


def test_full_trace_output_needs_explicit_replay_identity():
    s = trace_protocol_spec()
    assert protocol.validate_protocol(s)
    s["save_trajectories"] = True
    with pytest.raises(ValueError):
        protocol.validate_protocol(s)
    s["visualization_replay"] = True
    assert protocol.validate_protocol(s)["termination_metric"] == "whole_body"
    s["save_trajectories"] = False
    with pytest.raises(ValueError):
        protocol.validate_protocol(s)

# ============================================================================
# Merged from test_humantracker_observations.py
# ============================================================================

"""Public reference/observation adapters using committed G1 metadata."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.utils import setup_globals
from omegaconf import OmegaConf

from holomotion.src.evaluation.humantracker import adapters as adapter
from holomotion.src.utils.config import setup_hydra_resolvers
from holomotion.tests.test_training_smoke import robot

ROOT = Path(__file__).resolve().parents[2]


def public_recipe():
    setup_globals()
    setup_hydra_resolvers()
    with initialize_config_dir(
        config_dir=str(ROOT / "holomotion/config"), version_base=None
    ):
        saved = compose(config_name="training/motion_tracking/ppo/isaaclab")
    OmegaConf.resolve(saved)
    return saved


def test_array_reference_clamps_future_with_validity_without_truncating_clip():
    pytest.importorskip("warp")
    arrays = {"ref_root_pos": torch.arange(12.0).reshape(4, 3)}
    command = adapter.ArrayReferenceCommand(
        arrays, (), torch.ones(1, 14), "cpu"
    )
    command.frame = 3
    values, valid = command.gather("root_pos", [0, 1, 2])
    assert values.shape == (1, 3, 3) and valid.tolist() == [
        [True, False, False]
    ]
    torch.testing.assert_close(values[0, 2], arrays["ref_root_pos"][-1])
    assert len(command.arrays["ref_root_pos"]) == 4


def test_public_recipe_observations_preserve_reference_frame_without_physics(
    monkeypatch,
):
    pytest.importorskip("warp")
    pytest.importorskip("pytorch_kinematics")
    from holomotion.src.core.representation.trajectory_contract import (
        TrajectoryContract,
    )
    from holomotion.src.env.mjlab.components.observation_snapshot import native_actor_inputs_from_snapshot

    saved = public_recipe()
    mujoco, model, _ = robot.__wrapped__()
    monkeypatch.setattr(mujoco.MjModel, "from_xml_path", lambda path: model)
    names = list(saved.robot.dof_names)
    count = 20
    qpos = np.zeros((count, 36), dtype=np.float32)
    qpos[:, 0] = 4.0
    qpos[:, 1] = -2.0
    qpos[:, 2] = 0.8
    qpos[:, 3] = np.cos(0.3)
    qpos[:, 6] = np.sin(0.3)
    qpos[:, 7:] = np.array(
        [saved.robot.init_state.default_joint_angles[n] for n in names]
    )
    reference = {"qpos": qpos, "qvel": np.zeros((count, 35))}
    contract = TrajectoryContract(
        joint_names=tuple(names),
        link_names=tuple(saved.link_observation.link_names),
    ).shortened(20)
    observer = adapter.NativeAtomicObserver(
        saved, reference, names, contract, "WholeBody-14", "cpu", ROOT
    )
    # Reference pelvis and body points must share the canonical coordinate frame.
    arrays = observer.command.arrays
    torch.testing.assert_close(
        arrays["ref_root_pos"],
        arrays["ref_rg_pos"][:, 0, :],
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        arrays["ref_root_rot"],
        arrays["ref_rb_rot"][:, 0, :],
        atol=1e-6,
        rtol=0,
    )
    state = SimpleNamespace(
        root_pos_w=qpos[0, :3],
        root_quat_w=qpos[0, 3:7],
        root_lin_vel_w=np.zeros(3),
        root_ang_vel_b=np.zeros(3),
        joint_pos=qpos[0, 7:],
        joint_vel=np.zeros(29),
    )
    first = observer(state, np.zeros(29), 0)
    env = SimpleNamespace(
        num_envs=1, lifecycle=SimpleNamespace(last_snapshot={"atomic": first})
    )
    proprio, command = native_actor_inputs_from_snapshot(env, contract)
    assert proprio.shape == (1, 93) and command.shape == (1, 5, 143)
    # A stationary reference pelvis has zero local future displacement,
    # even when the original clip starts away from the world origin.
    targets = first["actor_link_target_pos"].reshape(1, 5, 14, 3)
    torch.testing.assert_close(
        targets[:, :, 0], torch.zeros(1, 5, 3), atol=1e-6, rtol=0
    )
    assert torch.isfinite(proprio).all() and torch.isfinite(command).all()
    torch.testing.assert_close(
        proprio[:, :3], torch.tensor([[0.0, 0.0, -1.0]]), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        proprio[:, 6:35], torch.zeros(1, 29), atol=1e-6, rtol=0
    )
    last = observer(state, np.zeros(29), 19)
    assert not last["actor_link_time_valid"].any()
    with pytest.raises(RuntimeError, match="reference endpoint"):
        observer(state, np.zeros(29), 20)
    pd = adapter.source_pd(saved)
    assert all(
        value.shape == (29,) and np.isfinite(value).all()
        for value in pd.values()
    )


@pytest.mark.parametrize("mode", ["WholeBody-14", "VR-3", "VR-5"])
@pytest.mark.parametrize("count", [7, 20])
def test_actor_only_observer_preserves_inputs_without_full_body_or_critic(
    monkeypatch, mode, count
):
    pytest.importorskip("warp")
    pytest.importorskip("pytorch_kinematics")
    from holomotion.src.core.representation.trajectory_contract import (
        TrajectoryContract,
    )
    from holomotion.src.env.mjlab.components.observation_snapshot import native_actor_inputs_from_snapshot

    saved = public_recipe()
    mujoco, model, _ = robot.__wrapped__()
    monkeypatch.setattr(mujoco.MjModel, "from_xml_path", lambda path: model)
    source = list(saved.robot.dof_names)
    names = [source[(i * 11 + 3) % 29] for i in range(29)]
    contract = TrajectoryContract(
        joint_names=tuple(source),
        link_names=tuple(saved.link_observation.link_names),
    ).shortened(5)
    qpos = np.zeros((count, 36), dtype=np.float32)
    t = np.arange(count, dtype=np.float32)
    qpos[:, 0] = 4.0 + t * 0.013
    qpos[:, 1] = -2.0 + t * 0.009
    qpos[:, 2] = 0.8 + t * 0.001
    qpos[:, 3] = np.cos(0.3 + t * 0.02)
    qpos[:, 6] = np.sin(0.3 + t * 0.02)
    qpos[:, 7:] = (
        np.array(
            [saved.robot.init_state.default_joint_angles[n] for n in names]
        )
        + np.sin(t[:, None] * 0.15 + np.arange(29)[None]) * 0.03
    )
    reference = dict(qpos=qpos, qvel=np.zeros((count, 35)))
    full = adapter.NativeAtomicObserver(
        saved, reference, names, contract, mode, "cpu", ROOT
    )
    fast = adapter.NativeAtomicObserver(
        saved, reference, names, contract, mode, "cpu", ROOT, actor_only=True
    )
    assert not hasattr(fast, "state_fk")

    def forbidden(*args, **kwargs):
        raise AssertionError("Actor-only path read privileged reference state")

    fast.command.state = forbidden
    for step in sorted(set([0, 1, 2, count - 5, count - 2, count - 1])):
        state = SimpleNamespace(
            root_pos_w=qpos[step, :3],
            root_quat_w=qpos[step, 3:7],
            root_lin_vel_w=np.array([0.2, -0.1, 0.01]),
            root_ang_vel_b=np.array([0.03, -0.02, 0.1]),
            joint_pos=qpos[step, 7:],
            joint_vel=np.cos(np.arange(29) + step) * 0.1,
        )
        actions = np.sin(np.arange(29) + step).astype(np.float32) * 0.1
        rng = torch.random.get_rng_state()
        expected = full(state, actions, step)
        assert torch.equal(rng, torch.random.get_rng_state())
        actual = fast(state, actions, step)
        assert torch.equal(rng, torch.random.get_rng_state())
        keys = [k for k in expected if k.startswith("actor_")]
        assert sorted(actual) == sorted(keys) and not any(
            k.startswith("critic_") for k in actual
        )
        for name in keys:
            torch.testing.assert_close(
                actual[name], expected[name], rtol=0, atol=0
            )

        def packed(atomic):
            env = SimpleNamespace(
                num_envs=1,
                lifecycle=SimpleNamespace(last_snapshot={"atomic": atomic}),
            )
            return native_actor_inputs_from_snapshot(env, contract)

        for a, b in zip(packed(actual), packed(expected)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

# ============================================================================
# Merged from test_humantracker_policy_bridge.py
# ============================================================================

"""Policy bridge unit tests, without a benchmark runtime or private assets."""

import numpy as np
import torch
from holomotion.tests.conftest import bridge_fixture


def test_policy_bridge_decodes_source_order_actions_and_preserves_history():
    bridge, seen = bridge_fixture()
    with torch.inference_mode():
        for _ in range(16):
            target, velocity, torque, kp, kd = bridge.step()
            action = (
                bridge.last_unclipped_action[0]
                .clamp(-bridge.clip_actions, bridge.clip_actions)
                .cpu()
                .numpy()
            )
            np.testing.assert_array_equal(
                target,
                (bridge.default + bridge.scale * action)[bridge.to_official],
            )
            np.testing.assert_array_equal(kp, bridge.kp[bridge.to_official])
            np.testing.assert_array_equal(kd, bridge.kd[bridge.to_official])
            np.testing.assert_array_equal(velocity, np.zeros(29))
            np.testing.assert_array_equal(torque, np.zeros(29))
    assert bridge.history.shape == (1, 10, 93)
    assert bridge.last_commands.shape == (1, 5, 143)
    assert bridge.counter == len(seen) == 16
    assert any(np.any(action != 0) for _, action in seen[1:])


def test_policy_bridge_reset_repeats_initial_noise_without_advancing_global_rng():
    bridge, _ = bridge_fixture()
    rng = torch.random.get_rng_state().clone()
    with torch.inference_mode():
        bridge.step()
        noise = bridge.last_noise.clone()
        action = bridge.last_unclipped_action.clone()
        bridge.reset()
        bridge.step()
    torch.testing.assert_close(bridge.last_noise, noise, rtol=0, atol=0)
    torch.testing.assert_close(
        bridge.last_unclipped_action, action, rtol=0, atol=0
    )
    assert torch.equal(torch.random.get_rng_state(), rng)
