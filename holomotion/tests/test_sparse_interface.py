"""Dense and spatio-temporal sparse command interface, link observation packing, and control masks."""
from __future__ import annotations


# ============================================================================
# Merged from test_link_observation_contract.py
# ============================================================================

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from holomotion.src.core.representation.link_observation.link_observation import (
    DEFAULT_COMMAND_LINK_NAMES,
    DEFAULT_FUTURE_FRAME_OFFSETS,
    LINK_FEATURE_DIM,
    LinkObservation,
    _safe_quaternion,
    _safe_vector,
    quat_apply_wxyz,
    quat_multiply_wxyz,
    quat_to_rot6d_xz_wxyz,
)


def make_observation(*, with_errors=True):
    return LinkObservation(
        target_pos=torch.full((1, 2, 2, 3), 1.0),
        position_error=(
            torch.full((1, 2, 2, 3), 2.0) if with_errors else None
        ),
        target_rot6d=torch.full((1, 2, 2, 6), 3.0),
        rotation_error6d=(
            torch.full((1, 2, 2, 6), 4.0) if with_errors else None
        ),
        time_offsets=torch.tensor([[[5.0], [6.0]]]),
        link_mask=torch.tensor([[1.0, 0.0]]),
        time_valid=torch.tensor([[1.0, 1.0]]),
        reference_height=torch.tensor([[0.7]]),
        effective_mask=torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
    )


def test_link_contract_dimensions_and_term_major_order():
    obs = make_observation()

    assert len(DEFAULT_COMMAND_LINK_NAMES) == 14
    assert DEFAULT_FUTURE_FRAME_OFFSETS == (1, 2)
    assert LINK_FEATURE_DIM == 18
    assert obs.task.shape == (1, 2, 37)
    assert obs.reference_task.shape == (1, 2, 19)
    assert obs.flat_command.shape == (1, 79)
    assert obs.flat_reference_command.shape == (1, 43)
    torch.testing.assert_close(obs.task[0, 0, :6], torch.ones(6))
    torch.testing.assert_close(obs.task[0, 0, 6:12], torch.full((6,), 2.0))
    torch.testing.assert_close(obs.task[0, 0, 12:24], torch.full((12,), 3.0))
    torch.testing.assert_close(obs.task[0, 0, 24:36], torch.full((12,), 4.0))
    assert obs.task[0, :, -1].tolist() == [5.0, 6.0]


def test_reference_only_contract_and_partial_errors():
    obs = make_observation(with_errors=False)

    torch.testing.assert_close(obs.task, obs.reference_task)
    assert obs.task.shape == (1, 2, 19)
    with pytest.raises(ValueError, match="enabled together"):
        _ = replace(make_observation(), position_error=None).task


def test_wxyz_geometry_and_invalid_quaternion_fallback():
    yaw_90 = torch.tensor([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]])
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    vector = torch.tensor([[1.0, 0.0, 0.0]])

    torch.testing.assert_close(
        quat_apply_wxyz(yaw_90, vector),
        torch.tensor([[0.0, 1.0, 0.0]]),
        atol=1.0e-6,
        rtol=0.0,
    )
    torch.testing.assert_close(quat_multiply_wxyz(yaw_90, identity), yaw_90)
    torch.testing.assert_close(
        quat_to_rot6d_xz_wxyz(identity),
        torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]),
    )

    torch.testing.assert_close(
        quat_to_rot6d_xz_wxyz(yaw_90),
        torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]),
        atol=1.0e-6,
        rtol=0.0,
    )
    torch.testing.assert_close(
        quat_to_rot6d_xz_wxyz(torch.zeros_like(identity)),
        quat_to_rot6d_xz_wxyz(identity),
    )


def test_nonfinite_inputs_are_zeroed_with_invalidity_signal():
    vector, vector_valid = _safe_vector(
        torch.tensor([[float("nan"), 1.0, 2.0]])
    )
    quaternion, quaternion_valid = _safe_quaternion(
        torch.tensor([[float("inf"), 0.0, 0.0, 0.0]])
    )

    assert vector.tolist() == [[0.0, 0.0, 0.0]]
    assert vector_valid.tolist() == [False]
    assert quaternion.tolist() == [[1.0, 0.0, 0.0, 0.0]]
    assert quaternion_valid.tolist() == [False]


@pytest.mark.parametrize("with_errors", [False, True])
@pytest.mark.parametrize("future_mask", [False, True])
def test_link_adapter_matches_training_packing(
    monkeypatch, with_errors, future_mask
):
    import torch
    from omegaconf import OmegaConf

    from holomotion.src.deploy.inference import link_observation as mujoco_link_adapter
    from holomotion.src.deploy.inference.observations import PolicyObsBuilder
    from holomotion.src.core.representation.link_observation.actor_packing import (
        LINK_CURRENT_TERMS,
        link_actor_layout,
        pack_link_actor_observation,
    )
    from holomotion.src.core.representation.link_observation.link_observation import (
        LinkObservationInput,
        build_link_observation,
    )

    names = ["pelvis"] + [f"link{i}" for i in range(13)]
    link_cfg = dict(
        enabled=True,
        link_names=names,
        frame_offsets=[1, 3],
        include_error_terms=with_errors,
        include_future_link_mask=future_mask,
    )
    cfg = OmegaConf.create(
        {
            "link_observation": link_cfg,
            "robot": {
                "body_names": names,
                "motion": {"fk_robot_file_path": "fixture"},
            },
            "link_eval": {
                "mask_mode": "custom",
                "active_link_names": names[:3],
            },
        }
    )
    pos = np.arange(5 * 14 * 3, dtype=np.float32).reshape(5, 14, 3) / 100
    xyzw = np.zeros((5, 14, 4), dtype=np.float32)
    xyzw[..., 2:] = np.sqrt(0.5)  # Non-identity reference orientation.
    proprio = [
        np.arange(size, dtype=np.float32) / 100 for size in (3, 3, 29, 29, 29)
    ]
    local_pos = torch.arange(42, dtype=torch.float32).reshape(1, 14, 3) / 100
    local_quat = torch.zeros((1, 14, 4))
    local_quat[..., 0] = 1

    class FakeFK:
        body_names = names

        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, q):
            np.testing.assert_allclose(q.numpy()[0], proprio[2] + 0.1)
            return local_pos, local_quat

    monkeypatch.setattr(mujoco_link_adapter, "SharedLinkFK", FakeFK)
    ev = SimpleNamespace(
        config=cfg,
        num_actions=29,
        policy_dt=0.02,
        dof_names_onnx=[f"joint{i}" for i in range(29)],
        default_angles_onnx=np.full(29, 0.1, dtype=np.float32),
        n_motion_frames=5,
        motion_frame_idx=0,
        ref_global_translation=pos,
        ref_global_rotation_quat_xyzw=xyzw,
        _ref_to_sim_q_wxyz=np.array(
            [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], np.float32
        ),
        _ref_to_sim_t=np.array([2.0, 3.0, 0.0], np.float32),
        _ensure_ref_to_sim_transform_rigid=lambda: None,
        robot_global_bodylink_rot=local_quat.numpy()[0],
        root_body_idx=0,
    )
    for name, value in zip(LINK_CURRENT_TERMS[:5], proprio, strict=True):
        setattr(ev, f"_get_obs_{name}", lambda value=value: value.copy())
    layout = link_actor_layout(link_cfg)
    builder = PolicyObsBuilder(
        ev.dof_names_onnx,
        ev.default_angles_onnx,
        ev,
        {
            "atomic_obs_list": [
                {name: {"history_length": 1}}
                for name in layout["atomic_terms"]
            ]
        },
    )
    mask = torch.zeros((1, 14))
    mask[:, :3] = 1
    for current in (0, 3):
        ev.motion_frame_idx = current
        packed = builder.build_policy_obs()
        indices = np.minimum(current + np.array([1, 3]), 4)
        # Apply +90 degree alignment independently of adapter state.
        aligned = pos[..., [1, 0, 2]].copy()
        aligned[..., 0] *= -1
        aligned += ev._ref_to_sim_t
        target_quat = torch.zeros((1, 2, 14, 4))
        target_quat[..., 3] = 1
        command = build_link_observation(
            LinkObservationInput(
                reference_link_pos=torch.from_numpy(aligned[indices][None]),
                reference_link_quat_wxyz=target_quat,
                reference_root_pos=torch.from_numpy(aligned[current, 0][None]),
                robot_root_quat_wxyz=local_quat[:, 0],
                robot_link_pos_local=local_pos if with_errors else None,
                robot_link_quat_local_wxyz=local_quat if with_errors else None,
                frame_offsets=torch.tensor([1.0, 3.0]),
                link_mask=mask,
                time_valid=torch.tensor(
                    [[current + 1 < 5, current + 3 < 5]], dtype=torch.float32
                ),
                reference_root_height=torch.tensor([[pos[current, 0, 2]]]),
            ),
            root_link_index=0,
            include_error_terms=with_errors,
        )
        expected = pack_link_actor_observation(
            torch.from_numpy(np.concatenate(proprio)[None]),
            command,
            with_errors,
            future_mask,
        )[0].numpy()
        np.testing.assert_allclose(packed, expected, atol=2e-6, rtol=0)
        assert packed.shape == (layout["actor_dim"],)
    builder.reset()
    assert builder.link_adapter.atomic == {}
    ev.motion_frame_idx = 0
    again = builder.build_policy_obs()
    builder.link_adapter.validate_packed(again)
    with pytest.raises(ValueError, match="expected finite"):
        builder.link_adapter.validate_packed(again[:-1])
    again[0] = np.nan
    with pytest.raises(ValueError, match="expected finite"):
        builder.link_adapter.validate_packed(again)

# ============================================================================
# Merged from test_link_actor_packing_contract.py
# ============================================================================

from dataclasses import replace

import pytest
import torch

from holomotion.src.core.representation.link_observation.actor_packing import (
    LINK_CURRENT_TERMS,
    link_actor_layout,
    link_future_terms,
    pack_link_actor_current,
    pack_link_actor_future,
    pack_link_actor_observation,
)
from holomotion.src.core.representation.link_observation.link_observation import (
    DEFAULT_COMMAND_LINK_NAMES,
    LinkObservation,
)


def make_command() -> LinkObservation:
    target_pos = torch.arange(24, dtype=torch.float32).reshape(2, 2, 2, 3)
    target_rot6d = torch.arange(48, dtype=torch.float32).reshape(2, 2, 2, 6)
    link_mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    time_valid = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    return LinkObservation(
        target_pos=target_pos + 10.0,
        position_error=target_pos + 100.0,
        target_rot6d=target_rot6d + 200.0,
        rotation_error6d=target_rot6d + 300.0,
        time_offsets=torch.tensor([[[1.0], [2.0]], [[1.0], [2.0]]]),
        link_mask=link_mask,
        time_valid=time_valid,
        reference_height=torch.tensor([[0.8], [0.9]]),
        effective_mask=time_valid[:, :, None] * link_mask[:, None, :],
    )


def test_actor_packing_is_term_major_and_preserves_proprioception():
    command = make_command()
    proprioception = torch.arange(186, dtype=torch.float32).reshape(2, 93)
    current = pack_link_actor_current(proprioception, command)
    future = pack_link_actor_future(command)
    packed = pack_link_actor_observation(proprioception, command)

    expected_current = torch.cat(
        (
            proprioception,
            command.reference_height,
            command.link_mask,
            command.time_valid,
        ),
        dim=-1,
    )
    expected_future = torch.cat(
        (
            command.target_pos.flatten(start_dim=1),
            command.position_error.flatten(start_dim=1),
            command.target_rot6d.flatten(start_dim=1),
            command.rotation_error6d.flatten(start_dim=1),
            command.time_offsets.flatten(start_dim=1),
        ),
        dim=-1,
    )
    torch.testing.assert_close(current, expected_current)
    torch.testing.assert_close(future, expected_future)
    torch.testing.assert_close(
        packed, torch.cat((expected_current, expected_future), dim=-1)
    )
    assert current.shape == (2, 98)
    assert future.shape == (2, 74)
    assert packed.shape == (2, 172)
    assert future[0, 0] == command.target_pos[0, 0, 0, 0]
    assert future[0, 12] == command.position_error[0, 0, 0, 0]


def test_target_only_and_optional_future_mask_keep_explicit_schema():
    command = make_command()
    target_only = replace(command, position_error=None, rotation_error6d=None)
    target_future = pack_link_actor_future(
        target_only, include_error_terms=False
    )
    expected_target = torch.cat(
        (
            command.target_pos.flatten(start_dim=1),
            command.target_rot6d.flatten(start_dim=1),
            command.time_offsets.flatten(start_dim=1),
        ),
        dim=-1,
    )
    torch.testing.assert_close(target_future, expected_target)
    assert target_future.shape == (2, 38)

    with_mask = pack_link_actor_future(command, include_future_link_mask=True)
    expected_with_mask = torch.cat(
        (
            command.target_pos.flatten(start_dim=1),
            command.position_error.flatten(start_dim=1),
            command.target_rot6d.flatten(start_dim=1),
            command.rotation_error6d.flatten(start_dim=1),
            command.effective_mask.flatten(start_dim=1),
            command.time_offsets.flatten(start_dim=1),
        ),
        dim=-1,
    )
    torch.testing.assert_close(with_mask, expected_with_mask)
    assert with_mask.shape == (2, 78)
    assert link_future_terms(True, True)[-2:] == (
        "actor_link_effective_mask",
        "actor_link_time_offsets",
    )
    with pytest.raises(ValueError, match="Error-enabled"):
        pack_link_actor_future(target_only)


def test_layout_validates_saved_order_and_frame_offsets():
    config = {
        "link_names": ["pelvis", "left_wrist_yaw_link"],
        "frame_offsets": [1, 2],
        "include_error_terms": True,
    }
    layout = link_actor_layout(config)
    assert layout["current_dim"] == 98
    assert layout["future_dim"] == 74
    assert layout["actor_dim"] == 172
    schema = {
        "current": {
            "terms": [f"unified/{name}" for name in LINK_CURRENT_TERMS],
            "seq_len": 1,
        },
        "future": {
            "terms": [f"unified/{name}" for name in layout["future_terms"]],
            "seq_len": 2,
        },
    }
    assert link_actor_layout(config, schema)["actor_dim"] == 172
    wrong_schema = {
        **schema,
        "future": {
            **schema["future"],
            "terms": schema["future"]["terms"][::-1],
        },
    }
    with pytest.raises(ValueError, match="Saved actor schema order"):
        link_actor_layout(config, wrong_schema)
    with pytest.raises(ValueError, match="sequence lengths"):
        link_actor_layout(
            config, {**schema, "future": {**schema["future"], "seq_len": 3}}
        )
    with pytest.raises(ValueError, match="distinct positive"):
        link_actor_layout({**config, "frame_offsets": [1, 1]})

    full_layout = link_actor_layout(
        {**config, "link_names": DEFAULT_COMMAND_LINK_NAMES}
    )
    assert (
        full_layout["current_dim"],
        full_layout["future_dim"],
        full_layout["actor_dim"],
    ) == (110, 506, 616)


def test_packing_rejects_incompatible_proprioception():
    with pytest.raises(ValueError, match="proprioception"):
        pack_link_actor_current(torch.zeros(2, 92), make_command())

# ============================================================================
# Merged from test_link_mode_mask.py
# ============================================================================

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.core.representation.link_observation.control_mask import (
    ModeMaskLinkAdapter,
    ModeMaskSampler,
)

LINKS = ("pelvis", "left_wrist", "right_wrist")
MODES = {
    "Pelvis-1": ["pelvis"],
    "LeftWrist-1": ["left_wrist"],
    "WholeBody-3": list(LINKS),
}


def config(weights=None):
    return {
        "strategy": "modes",
        "mode_candidates": MODES,
        "mode_weights": weights,
    }


class FakeLinkAdapter:
    def __init__(self, num_envs=4):
        self.link_names = LINKS
        self.command = SimpleNamespace(
            num_envs=num_envs, device=torch.device("cpu")
        )
        self.link_mask = torch.ones(num_envs, len(LINKS))
        self.invalidations = 0
        self.delegated_property = "base adapter"

    def invalidate(self):
        self.invalidations += 1

    def set_link_mask(self, mask, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.command.num_envs)
        value = torch.as_tensor(mask, dtype=torch.float32).expand(
            len(env_ids), len(LINKS)
        )
        self.link_mask[env_ids] = value
        self.invalidate()


def test_named_modes_compile_to_ordered_binary_masks_and_sample_rows():
    sampler = ModeMaskSampler(LINKS, config())
    assert sampler.mode_names == tuple(MODES)
    torch.testing.assert_close(
        sampler.table,
        torch.tensor([[1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=torch.float32),
    )
    torch.testing.assert_close(sampler.probabilities, torch.full((3,), 1 / 3))
    assert sampler.description()["sampling"] == "uniform_mode"

    indices, masks = sampler.sample(32)
    assert indices.shape == (32,)
    torch.testing.assert_close(masks, sampler.table[indices])
    masks[0, 0] = -1
    assert (
        sampler.table[indices[0], 0] >= 0
    )  # Samples cannot mutate the table.
    empty_indices, empty_masks = sampler.sample(0)
    assert empty_indices.shape == (0,)
    assert empty_masks.shape == (0, len(LINKS))


def test_weighted_modes_respect_zero_weight_and_validate_mode_ids():
    sampler = ModeMaskSampler(
        LINKS,
        config({"Pelvis-1": 0, "LeftWrist-1": 4, "WholeBody-3": 0}),
    )
    indices, masks = sampler.sample(64)
    assert indices.tolist() == [1] * 64
    torch.testing.assert_close(masks, sampler.table[1].expand(64, -1))
    assert sampler.description()["sampling"] == "weighted_mode"
    assert sampler.mode_index("WholeBody-3") == 2
    assert sampler.mode_index(0) == 0
    with pytest.raises(ValueError, match="Unknown command mode"):
        sampler.mode_index("missing")
    with pytest.raises(ValueError, match="outside the configured table"):
        sampler.mode_index(3)
    with pytest.raises(TypeError, match="configured name or integer"):
        sampler.mode_index(True)


@pytest.mark.parametrize(
    ("links", "settings", "error"),
    [
        (("pelvis", "pelvis"), config(), "nonempty and unique"),
        (LINKS, {**config(), "strategy": "random"}, "mask.strategy=modes"),
        (LINKS, config() | {"mode_candidates": {}}, "nonempty name-to-links"),
        (
            LINKS,
            config() | {"mode_candidates": {"bad": ["pelvis", "pelvis"]}},
            "nonempty unique list",
        ),
        (
            LINKS,
            config() | {"mode_candidates": {"bad": ["unknown"]}},
            "unknown command links",
        ),
        (
            LINKS,
            config({"Pelvis-1": 1}),
            "name every configured mode exactly once",
        ),
        (
            LINKS,
            config(
                {"Pelvis-1": 1, "LeftWrist-1": float("nan"), "WholeBody-3": 1}
            ),
            "finite, nonnegative",
        ),
    ],
)
def test_invalid_mode_tables_are_rejected(links, settings, error):
    with pytest.raises(ValueError, match=error):
        ModeMaskSampler(links, settings)


def test_adapter_resamples_selected_envs_and_preserves_controls():
    base = FakeLinkAdapter()
    adapter = ModeMaskLinkAdapter(
        base,
        config({"Pelvis-1": 0, "LeftWrist-1": 1, "WholeBody-3": 0}),
    )
    assert adapter.delegated_property == "base adapter"
    assert base.invalidations == 1
    torch.testing.assert_close(
        base.link_mask, adapter.sampler.table[1].expand(4, -1)
    )
    assert adapter.sampled_mode_ids.tolist() == [1] * 4

    adapter.set_mode("Pelvis-1", env_ids=[1, 3])
    torch.testing.assert_close(
        base.link_mask[[1, 3]], adapter.sampler.table[0].expand(2, -1)
    )
    torch.testing.assert_close(
        base.link_mask[[0, 2]], adapter.sampler.table[1].expand(2, -1)
    )
    assert adapter.sampled_mode_ids.tolist() == [1, 0, 1, 0]

    adapter.set_link_mask([1, 0, 1], env_ids=[0])
    adapter.set_link_mask(adapter.sampler.table[2], env_ids=[2])
    assert adapter.sampled_mode_ids.tolist() == [-1, 0, 2, 0]
    assert adapter.statistics() == {
        "mode_names": list(MODES),
        "mode_counts": [2, 0, 1],
        "custom_count": 1,
        "num_envs": 4,
        "resample_calls": 1,
    }

    before = base.link_mask.clone()
    adapter.resample_mask([])
    assert base.invalidations == 4
    adapter.resample_mask([1, 3])
    torch.testing.assert_close(base.link_mask[[0, 2]], before[[0, 2]])
    torch.testing.assert_close(
        base.link_mask[[1, 3]], adapter.sampler.table[1].expand(2, -1)
    )
    assert adapter.sampled_mode_ids.tolist() == [-1, 1, 2, 1]
    assert adapter.statistics()["resample_calls"] == 2
    assert base.invalidations == 5

    with pytest.raises(ValueError, match="Unknown command mode"):
        adapter.set_mode("missing")
    with pytest.raises(ValueError, match="one-dimensional"):
        adapter.resample_mask([[0, 1]])


@pytest.mark.parametrize(
    "active", [["pelvis"], ["right_wrist", "pelvis"], list(LINKS)]
)
def test_training_modes_share_fixed_control_mask_resolution(active):
    from holomotion.src.core.representation.link_observation.control_mask import (
        resolve_control_links,
    )

    names, mask = resolve_control_links(
        LINKS, active_link_names=active, mask_mode="custom"
    )
    sampler = ModeMaskSampler(
        LINKS, {"strategy": "modes", "mode_candidates": {"fixed": active}}
    )
    assert names == [name for name in LINKS if name in active]
    assert sampler.table[0].bool().tolist() == mask
    assert all(resolve_control_links(LINKS)[1])

# ============================================================================
# Merged from test_time_sparse_training.py
# ============================================================================

"""Sparse V1 contracts against original data, Flow and takeover code."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from holomotion.tests.conftest import synthetic_episode

from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.data.rollout.windows import write_episode
from holomotion.src.models.policies.flow.dit import verify_flow_sampling_readback
from holomotion.src.models.policies.flow.factory import build_student
from holomotion.src.data.rollout.packed_data import (
    PackedRolloutWindows,
    pack_rollouts,
)
from holomotion.src.models.policies.flow.moe_flow.sparse import SparseFlowConfig
from holomotion.src.models.policies.flow.moe_flow.sparse import SparseMoEFlowTracker
from holomotion.src.models.policies.flow.moe_flow.sparse import kl_coefficient
from holomotion.src.core.representation.sparse_goals import SCHEMA
from holomotion.src.data.reference.temporal_goals import TemporalGoalPlan
from holomotion.src.core.representation.sparse_goals import sparse_field_shapes
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock


@pytest.fixture


def native_cpu_oracle(monkeypatch):
    monkeypatch.setattr(
        GroupedMoEBlock,
        "_compute_sparse_experts",
        GroupedMoEBlock._compute_with_topk_selection,
    )
    torch.set_num_threads(1)


def tiny_model():
    return SparseMoEFlowTracker(
        TrajectoryContract(horizon=5),
        SparseFlowConfig(
            num_fine_experts=4,
            d_model=16,
            n_heads=4,
            n_kv_heads=2,
            obs_embed_mlp_hidden=32,
            router_embed_mlp_hidden=32,
            rope_max_seq_len=64,
            encoder_token_dim=16,
            encoder_hidden_widths=(32, 32, 32),
            encoder_head_widths=(32, 16, 8),
            encoder_num_heads=4,
            encoder_num_layers=2,
            encoder_ff_size=64,
            command_dropout=0.0,
        ),
    )


def goals(batch=2):
    x = torch.randn(batch, 5, 142)
    x[..., 126:140] = 1
    x[..., -2] = torch.arange(1, 6)
    x[..., -1] = 1
    return x


def test_a_kl_cycle_restarts_after_peak():
    kwargs = {"schedule": "metatron_cyclic", "updates_per_epoch": 32}
    assert kl_coefficient(64031, **kwargs) == pytest.approx(.01)
    assert kl_coefficient(64032, **kwargs) == pytest.approx(.0001)

def test_profile_distribution_and_bounds():
    plan = TemporalGoalPlan(20000, seed=29)
    offsets, valid = plan.update(
        torch.zeros(20000, dtype=torch.long), torch.full((20000,), 200)
    )
    fractions = torch.bincount(plan.profiles, minlength=3).float() / 20000
    torch.testing.assert_close(
        fractions, torch.tensor([0.2, 0.6, 0.2]), atol=0.015, rtol=0
    )
    assert valid.all()
    for profile, low, high in [(0, 1, 1), (1, 2, 5), (2, 6, 10)]:
        selected = plan.profiles == profile
        assert (plan.gaps[selected] >= low).all() and (
            plan.gaps[selected] <= high
        ).all()
        torch.testing.assert_close(
            offsets[selected], plan.gaps[selected, None] * torch.arange(1, 6)
        )
    assert plan.visible[plan.profiles == 0].all()
    assert (plan.visible[plan.profiles == 2].sum(-1) == 1).all()
    assert (
        abs(plan.visible[plan.profiles == 1].float().mean().item() - 0.8)
        < 0.015
    )


def test_deadline_hold_hidden_first_slot_and_reset():
    plan = TemporalGoalPlan(1, seed=3)
    plan.update(torch.tensor([0]), torch.tensor([200]))
    plan.profiles[:] = 2
    plan.gaps[:] = 8
    plan.targets[:] = torch.tensor([[8, 16, 24, 32, 40]])
    plan.visible[:] = torch.tensor([[False, False, False, True, False]])
    before, noise = plan.targets.clone(), plan.noise.clone()
    for frame in (7, 8, 16, 31):
        plan.update(torch.tensor([frame]), torch.tensor([200]))
        assert torch.equal(plan.targets, before)
        assert torch.equal(plan.noise, noise)
    plan.update(torch.tensor([32]), torch.tensor([200]))
    assert plan.targets[0, 3] == 64
    plan.visible.zero_()
    plan.update(torch.tensor([40]), torch.tensor([200]))
    assert plan.targets[0, 0] == 48
    plan.clear([0])
    plan.update(torch.tensor([2]), torch.tensor([200]))
    assert not torch.equal(plan.noise, noise)


def test_sparse_loss_calls_original_flow_once_and_applies_regularizers(native_cpu_oracle):
    model = tiny_model().train()
    model.config.kl_schedule = "metatron_cyclic"
    args = (torch.randn(2, 5, 228), torch.randn(2, 10, 93), goals(), torch.ones(2, 5))
    with pytest.raises(ValueError, match="freshly captured"):
        model.flow_loss(*args)

    flow_calls, prior_outputs = [], []
    flow_hook = model.backbone.register_forward_hook(lambda *_: flow_calls.append(1))
    prior_hook = model.prior.register_forward_hook(lambda _, __, value: prior_outputs.append(value))
    loss = model.flow_loss(*args, prior_commands=goals(), kl_step=64031)
    flow_hook.remove()
    prior_hook.remove()
    assert len(flow_calls) == len(prior_outputs) == 1

    mu = prior_outputs[0][..., :64]
    norm = mu.norm(dim=-1, keepdim=True)
    penalty = loss["prior_mean_unit_norm_loss"]
    torch.testing.assert_close(penalty, .001 * (norm - 1).square().mean())
    torch.testing.assert_close(loss["loss"], loss["flow_loss"] + .01 * loss["kl_loss"] + penalty)
    grad = torch.autograd.grad(penalty, prior_outputs[0], retain_graph=True)[0]
    torch.testing.assert_close(grad[..., :64], .002 / len(mu) * (norm - 1) * mu / norm)
    assert not grad[..., 64:].count_nonzero()

    loss["loss"].backward()
    for module in (model.prior, model.posterior, model.backbone):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum() for g in gradients) > 0


def write_sparse_episode(root, name, split, round=0, profile=2):
    c = TrajectoryContract(horizon=5)
    data = synthetic_episode(c, length=45)
    data["post_qpos"] = data["qpos"].copy()
    data["post_qvel"] = data["qvel"].copy()
    data["post_state_valid"] = np.ones(45, dtype=bool)
    data["post_state_valid"][-1] = False
    rng = np.random.default_rng(23)
    for field, shape in sparse_field_shapes(c).items():
        data[field] = np.zeros((45, *shape), np.float32)
    for field in ("sparse_dense_values", "sparse_prior_values"):
        data[field][:] = rng.normal(size=data[field].shape)
    data["sparse_dense_valid"][:] = 1
    data["sparse_valid"][:] = 1
    data["sparse_visible"][:, 3] = 1
    data["sparse_offsets"][:] = np.arange(1, 6) * 8
    data["sparse_profile"][:] = profile
    if profile == 0:
        data["sparse_prior_values"][:] = data["sparse_dense_values"]
        data["sparse_offsets"][:] = np.arange(1, 6)
        data["sparse_visible"][:] = 1
    elif profile == 1:
        data["sparse_offsets"][:] = np.arange(1, 6) * 3
        data["sparse_visible"][:] = [1, 0, 1, 1, 0]
    data["sparse_noise"][:] = rng.normal(size=64)
    meta = dict(
        episode_id=name,
        source_id="baseline_amass",
        origin_motion_family_id=name,
        teacher_step=21000,
        teacher_sha256="a" * 64,
        dagger_round=round,
        sparse_condition_schema=SCHEMA,
    )
    path = write_episode(root, data, meta, c, split=split)
    row = json.loads(path.read_text())
    row["file"] = str(path.parent / row["file"])
    return row, data


def write_index(path, rows):
    path.write_text(
        json.dumps(
            dict(
                schema="joint_sa_fm_episode_index_v1",
                payload_validation="during_packing",
                contract=asdict(TrajectoryContract(horizon=5)),
                data_root=str(path.parent),
                episodes=rows,
                source_probabilities={"baseline_amass": 1.0},
            )
        )
    )
    return path


def test_packed_replay_preserves_episode_noise_and_rejects_old_cache(tmp_path):
    row, arrays = write_sparse_episode(tmp_path / "raw", "train", "train")
    index = write_index(tmp_path / "index.json", [row])
    pack_rollouts(index, tmp_path / "packed", include_sparse=True)
    kwargs = dict(
        time_sparse=True,
        deterministic_modes=True,
        mode_weights={"VR-3": 1.0},
        stride=2,
    )
    packed = PackedRolloutWindows(tmp_path / "packed", **kwargs)
    torch.testing.assert_close(
        packed[0]["latent_noise"], torch.from_numpy(arrays["sparse_noise"][9])
    )
    torch.testing.assert_close(packed[0]["latent_noise"], packed[1]["latent_noise"])
    pack_rollouts(index, tmp_path / "old_cache")
    with pytest.raises(ValueError, match="fresh actual-origin"):
        PackedRolloutWindows(tmp_path / "old_cache", **kwargs)
    with pytest.raises(ValueError, match="schema differs"):
        pack_rollouts(index, tmp_path / "old_cache", include_sparse=True)


@pytest.mark.parametrize("device_inputs", [False, True])
@pytest.mark.parametrize("posterior_full_body, conditioning", [
    (False, "posterior"), (True, "posterior"), (True, "prior"),
])
def test_takeover_controller_respects_student_conditioning(
    native_cpu_oracle, device_inputs, posterior_full_body, conditioning
):
    from holomotion.src.algo.distillation.dagger import TakeoverDAgger

    student = tiny_model().eval()
    student.config.posterior_uses_full_body = posterior_full_body
    controller = TakeoverDAgger(
        1,
        student.contract,
        student,
        prefix_min=2,
        prefix_max=2,
        solver_steps=5,
        teacher_future_steps=20,
        mode_weights={"VR-3": 1.0},
        student_conditioning=conditioning,
    )
    data = synthetic_episode(student.contract, length=45)
    for field, shape in sparse_field_shapes(student.contract).items():
        data[field] = np.zeros((45, *shape), np.float32)
    data["sparse_dense_valid"][:] = data["sparse_valid"][:] = 1
    data["sparse_visible"][:, 3] = 1
    data["sparse_offsets"][:] = np.arange(1, 6) * 8
    data["sparse_noise"][:] = np.arange(64) / 64
    calls = []
    original = student.sample

    def sample(history, dense, **kwargs):
        calls.append(
            {
                "dense": dense.clone(),
                **{key: value.clone() if torch.is_tensor(value) else value
                   for key, value in kwargs.items()},
            }
        )
        return original(history, dense, **kwargs)

    student.sample = sample
    branch = None
    for frame in range(45):
        current = {
            key: value[frame : frame + 1] for key, value in data.items()
        }
        device_current = (
            {
                key: torch.from_numpy(value.copy())
                for key, value in current.items()
            }
            if device_inputs
            else None
        )
        controller.plan(current, [True], device_current=device_current)
        record = {key: value[frame].copy() for key, value in data.items()}
        branch, _ = controller.append(0, record, ended=False)
        if branch is not None:
            break
    assert controller.total_student_steps == 2 and len(calls) == 2
    if conditioning == "prior":
        assert all(call["posterior"] is False and "prior_commands" not in call for call in calls)
        assert all("latent_noise" not in call for call in calls)
        prior = calls[0]["dense"]
    else:
        assert all(call["posterior"] is True for call in calls)
        torch.testing.assert_close(calls[0]["latent_noise"], calls[1]["latent_noise"], rtol=0, atol=0)
        assert calls[0]["dense"][0, 0, 126:140].sum().item() == (14 if posterior_full_body else 3)
        prior = calls[0]["prior_commands"]
    assert (prior[0, :3, 126:140] == 0).all()
    assert prior[0, 3, 126:140].sum().item() == 3
    assert branch is not None and len(branch) == 29
    assert branch[-1]["truncated"]

@pytest.mark.parametrize("mode,visible_links", [("VR-3", 3), ("VR-5", 5), ("WholeBody-14", 14)])
def test_spatial_mask_is_applied_only_to_prior_in_packed_replay(tmp_path, mode, visible_links):
    row, _ = write_sparse_episode(tmp_path / "raw", "train", "train")
    index = write_index(tmp_path / "index.json", [row])
    cache = tmp_path / "packed"
    pack_rollouts(index, cache, include_sparse=True)
    sample = PackedRolloutWindows(cache, time_sparse=True, mode_weights={mode: 1.0},
                                  posterior_uses_full_body=True)[0]
    assert sample["commands"][:, 126:140].sum(-1).tolist() == [14] * 5
    assert sample["prior_commands"][:, 126:140].sum(-1).tolist() == [0, 0, 0, visible_links, 0]


def test_prior_dimensions_are_independent_of_posterior_and_flow():
    original = tiny_model()
    cfg = original.configuration()["model"]
    assert "prior_encoder" not in cfg and "posterior_uses_full_body" not in cfg
    cfg["prior_encoder"] = {"encoder_token_dim": 8, "encoder_hidden_widths": [8, 8],
                            "encoder_ff_size": 16}
    cfg["posterior_uses_full_body"] = True
    updated = SparseMoEFlowTracker(original.contract, SparseFlowConfig(**cfg))
    assert updated.configuration()["model"] == cfg
    assert sum(p.numel() for p in updated.prior.parameters()) < sum(
        p.numel() for p in original.prior.parameters()
    )
    for module in ("posterior", "backbone"):
        before = getattr(original, module).state_dict()
        after = getattr(updated, module).state_dict()
        assert {key: value.shape for key, value in before.items()} == {
            key: value.shape for key, value in after.items()
        }

def test_sparse_inference_router_reuse_matches_five_step_sampler(native_cpu_oracle):
    actor = tiny_model().eval()
    history = torch.zeros(2, 10, 93)
    commands = goals()
    noise = torch.randn(2, actor.contract.horizon, actor.contract.token_dim)
    expected = actor.sample(history, commands, posterior=False, steps=5, noise=noise)
    actor.reuse_flow_router_encoding = True
    total = []
    hook = actor.backbone.router_obs_embed.register_forward_hook(lambda *_: total.append(1))
    actual = actor.sample(history, commands, posterior=False, steps=5, noise=noise)
    hook.remove()
    assert total == [1]
    torch.testing.assert_close(actual, expected)
