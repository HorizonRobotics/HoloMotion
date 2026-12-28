"""Checkpoint-to-ONNX export, attention/MoE ONNX graphs, metadata, and strict numerical parity tests."""
from __future__ import annotations


# ============================================================================
# Merged from test_checkpoint_onnx_parity.py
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

"""Small real network strict-load and recurrent ONNX parity."""

import numpy as np
import onnxruntime as ort
import pytest
import torch
from omegaconf import OmegaConf

from holomotion.src.deploy.export.checkpoint_parity import CheckpointOnnxParity
from holomotion.src.deploy.export.checkpoint_parity import actor_example_from_flat
from holomotion.src.deploy.export.checkpoint_parity import compare_arrays
from holomotion.src.models.checkpoints import construct_checkpoint_actor
from holomotion.src.models.checkpoints import load_actor_strict
from holomotion.src.core.representation.link_observation.actor_packing import (
    LINK_CURRENT_TERMS,
    link_actor_layout,
    link_future_terms,
)


def fixture_actor(include_error_terms=True, frames=2):
    cfg = {
        "type": "ReferenceRoutedGroupedMoETransformerPolicy",
        "num_fine_experts": 3,
        "num_shared_experts": 1,
        "top_k": 1,
        "routing_score_fn": "softmax",
        "routing_scale": 1.0,
        "use_dynamic_bias": False,
        "bias_update_rate": 0.001,
        "expert_bias_clip": 0.0,
        "obs_embed_mlp_hidden": 16,
        "router_embed_mlp_hidden": 16,
        "d_model": 8,
        "n_layers": 1,
        "n_heads": 2,
        "n_kv_heads": 1,
        "use_gated_attn": False,
        "ff_mult": 1.0,
        "ff_mult_dense": 2,
        "attn_dropout": 0.0,
        "mlp_dropout": 0.0,
        "max_ctx_len": 16,
        "rope_max_seq_len": 64,
        "obs_norm": {
            "enabled": True,
            "epsilon": 1e-8,
            "update_method": "ema",
            "ema_momentum": 0.0001,
            "enable_clipping": True,
            "clip_range": 10.0,
        },
        "output_dim": 29,
        "router_obs_terms": [
            "unified/actor_link_reference_height",
            "unified/actor_link_link_mask",
            "unified/actor_link_time_valid",
            "unified/actor_link_target_pos",
            "unified/actor_link_target_rot6d",
            "unified/actor_link_time_offsets",
        ],
        "obs_schema": {
            "flattened_obs": {
                "seq_len": 1,
                "terms": ["unified/" + key for key in LINK_CURRENT_TERMS],
            },
            "flattened_obs_fut": {
                "seq_len": frames,
                "terms": [
                    "unified/" + key
                    for key in link_future_terms(include_error_terms)
                ],
            },
        },
    }
    config = OmegaConf.create(
        {
            "link_observation": {
                "link_names": list(range(14)),
                "frame_offsets": list(range(1, frames + 1)),
                "include_error_terms": include_error_terms,
            },
            "algo": {
                "config": {
                    "module_dict": {"actor": cfg},
                    "init_noise_std": 0.3,
                    "noise_std_type": "log",
                    "min_sigma": 0.01,
                    "max_sigma": 1.2,
                }
            },
        }
    )
    dim = link_actor_layout(
        config.link_observation,
        config.algo.config.module_dict.actor.obs_schema,
    )["actor_dim"]
    example = actor_example_from_flat(torch.zeros(1, dim), config)
    actor = construct_checkpoint_actor(config, example)
    with torch.no_grad():
        actor.obs_normalizer._mean.fill_(0.2)
        actor.obs_normalizer._std.fill_(1.3)
        actor.obs_normalizer.count.fill_(11)
    return config, actor


@pytest.mark.parametrize("include_errors", [True, False])
@pytest.mark.parametrize("frames", [2, 5])
def test_actor_example_preserves_flat_term_order(include_errors, frames):
    config, actor = fixture_actor(include_errors, frames)
    flat = torch.arange(actor.flat_obs_dim, dtype=torch.float32)[None]
    torch.testing.assert_close(
        actor.assembler(actor_example_from_flat(flat, config)), flat
    )


def test_numeric_mismatch_and_nonfinite_never_pass():
    assert not compare_arrays(np.array([1.1]), np.array([1.0]), 1e-4, 1e-4)[
        "passed"
    ]
    assert not compare_arrays(np.array([np.nan]), np.array([1.0]), 1e-4, 1e-4)[
        "passed"
    ]
    assert not compare_arrays(np.zeros((1, 2)), np.zeros((2, 1)), 1e-4, 1e-4)[
        "passed"
    ]


def test_strict_checkpoint_load_preserves_normalizer_and_rejects_missing_key(
    tmp_path,
):
    config, actor = fixture_actor()
    directory = tmp_path / "model_8" / "actor"
    directory.mkdir(parents=True)
    torch.save(actor.state_dict(), directory / "pytorch_model.bin")
    loaded = construct_checkpoint_actor(
        config, actor_example_from_flat(torch.zeros(1, 616))
    )
    metadata = load_actor_strict(loaded, directory)
    assert metadata["strict_actor_state"] and metadata["normalizer_restored"]
    torch.testing.assert_close(
        loaded.obs_normalizer._mean, actor.obs_normalizer._mean
    )
    state = actor.state_dict()
    del state["obs_normalizer._mean"]
    torch.save(state, directory / "pytorch_model.bin")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_actor_strict(loaded, directory)


@pytest.mark.parametrize("include_errors", [True, False])
@pytest.mark.parametrize("frames", [2, 5])
def test_real_small_actor_continuous_cache_and_named_onnx_outputs(
    tmp_path, include_errors, frames
):
    torch.manual_seed(101)
    config, actor = fixture_actor(include_errors, frames)
    expected = 108 + frames + frames * (253 if include_errors else 127)
    assert actor.flat_obs_dim == expected
    directory = tmp_path / "checkpoint" / "actor"
    directory.mkdir(parents=True)
    torch.save(actor.state_dict(), directory / "pytorch_model.bin")
    loaded = construct_checkpoint_actor(
        config, actor_example_from_flat(torch.zeros(1, expected), config)
    )
    load_actor_strict(loaded, directory)
    path = tmp_path / "small.onnx"
    actor.export_onnx(path, use_kv_cache=True)
    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    names = {
        "obs": "obs",
        "past": "past_key_values",
        "step": "step_idx",
        "actions": "actions",
        "present": "present_key_values",
    }
    loaded.actor_module.register_buffer("routing_diagnostic", torch.zeros(1))
    checker = CheckpointOnnxParity(loaded, session, names)
    cache = np.zeros(
        actor.onnx_past_key_values_shape(batch_size=1), np.float32
    )
    generator = np.random.default_rng(19)
    for step in range(8):
        feed = {
            "obs": generator.normal(0, 0.1, (1, expected)).astype(np.float32),
            "past_key_values": cache,
            "step_idx": np.array([step], np.int64),
        }
        output_names = [
            "present_key_values",
            "actions",
        ]  # deliberately opposite order
        values = session.run(output_names, feed)
        mapped = dict(zip(output_names, values, strict=True))
        loaded.actor_module.routing_diagnostic.add_(1)
        checker.check_step(feed, mapped)
        cache = mapped["present_key_values"]
    report = checker.report()
    assert report["status"] == "passed", report
    assert report["checked_steps"] == 8 and report["normalizer_unchanged"]
    # Diagnostic updates are allowed, but changing normalization must fail.
    loaded.obs_normalizer._mean.add_(1)
    report = checker.report()
    assert report["status"] == "failed"
    assert not report["normalizer_unchanged"]


def test_conditional_actor_restores_separate_normalizers(tmp_path):
    config, _ = fixture_actor(include_error_terms=True, frames=5)
    config.algo.config.module_dict.actor.use_future_cross_attn = True
    dimension = link_actor_layout(config.link_observation,
        config.algo.config.module_dict.actor.obs_schema)["actor_dim"]
    example = actor_example_from_flat(torch.zeros(1, dimension), config)
    actor = construct_checkpoint_actor(config, example).eval()
    with torch.no_grad():
        actor.state_obs_normalizer._mean.fill_(0.2)
        actor.future_obs_normalizer._mean.fill_(0.4)
    directory = tmp_path / "actor"
    directory.mkdir()
    torch.save(actor.state_dict(), directory / "pytorch_model.bin")
    restored = construct_checkpoint_actor(config, example).eval()
    proof = load_actor_strict(restored, directory)
    assert proof["normalizer_restored"]
    torch.testing.assert_close(restored.state_obs_normalizer._mean,
                               actor.state_obs_normalizer._mean)
    torch.testing.assert_close(restored.future_obs_normalizer._mean,
                               actor.future_obs_normalizer._mean)
    before = restored.future_obs_normalizer._mean.clone()
    restored.reset_kv_cache(1, "cpu")
    with torch.no_grad():
        action = restored(example, mode="inference", update_obs_norm=False)["actions"]
    assert action.shape == (1, 29) and torch.isfinite(action).all()
    torch.testing.assert_close(restored.future_obs_normalizer._mean, before)

# ============================================================================
# Merged from test_onnx_export.py
# ============================================================================

import sys
from types import SimpleNamespace

from holomotion.src.deploy.export.ppo import attach_onnx_metadata_holomotion


class _FakeEntry:
    def __init__(self):
        self.key = ""
        self.value = ""


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def __getitem__(self, index):
        return _FakeTensor(self._values[index])

    def cpu(self):
        return self

    def tolist(self):
        return self._values


def test_attach_onnx_metadata_uses_default_joint_gains(monkeypatch):
    model = SimpleNamespace(metadata_props=[])
    fake_onnx = SimpleNamespace(
        load=lambda path: model,
        save=lambda loaded_model, path: None,
        StringStringEntryProto=_FakeEntry,
    )
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)

    robot_data = SimpleNamespace(
        joint_names=["joint_a", "joint_b"],
        joint_stiffness=_FakeTensor([[0.0, 0.0]]),
        joint_damping=_FakeTensor([[0.0, 0.0]]),
        default_joint_stiffness=_FakeTensor([[10.0, 20.0]]),
        default_joint_damping=_FakeTensor([[1.0, 2.0]]),
        default_joint_pos=_FakeTensor([[0.1, -0.2]]),
    )
    action_term = SimpleNamespace(
        _joint_names=["joint_b", "joint_a"],
        _scale=_FakeTensor([[0.25, 0.5]]),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=robot_data)},
        action_manager=SimpleNamespace(
            get_term=lambda name: action_term,
        ),
    )

    attach_onnx_metadata_holomotion(env, "dummy.onnx")

    metadata = {entry.key: entry.value for entry in model.metadata_props}
    assert metadata["joint_names"] == "joint_b,joint_a"
    assert metadata["joint_stiffness"] == "20.000,10.000"
    assert metadata["joint_damping"] == "2.000,1.000"
    assert metadata["default_joint_pos"] == "-0.200,0.100"
    assert metadata["action_scale"] == "0.250,0.500"

# ============================================================================
# Merged from test_onnx_attention_export.py
# ============================================================================

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from holomotion.src.models.layers.attention import export_safe_scaled_dot_product_attention


class _ExportAttentionModule(nn.Module):
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return export_safe_scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
        )


class _ExportCausalAttentionModule(nn.Module):
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        return export_safe_scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )


def _export_model(
    export_path: Path,
    module: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
) -> None:
    torch.onnx.export(
        module.eval(),
        inputs,
        str(export_path),
        opset_version=17,
        input_names=input_names,
        output_names=["out"],
        dynamo=False,
        verbose=False,
    )


def _export_op_types(
    module: nn.Module,
    *inputs: torch.Tensor,
    input_names: list[str],
) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        export_path = Path(tmp_dir) / "attention.onnx"
        _export_model(export_path, module, inputs, input_names)
        model = onnx.load(str(export_path))
    return [node.op_type for node in model.graph.node]


def _run_onnx(
    module: nn.Module,
    *inputs: torch.Tensor,
    input_names: list[str],
) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp_dir:
        export_path = Path(tmp_dir) / "attention.onnx"
        _export_model(export_path, module, inputs, input_names)
        session = onnxruntime.InferenceSession(
            str(export_path),
            providers=["CPUExecutionProvider"],
        )
        feed = {
            name: tensor.detach().cpu().numpy()
            for name, tensor in zip(input_names, inputs, strict=True)
        }
        outputs = session.run(["out"], feed)
    return outputs[0]


def test_export_safe_attention_uses_native_bool_mask_outside_export(
    monkeypatch,
):
    captured = {}
    original_sdpa = F.scaled_dot_product_attention

    def _spy_sdpa(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        captured["mask_dtype"] = None if attn_mask is None else attn_mask.dtype
        return original_sdpa(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )

    monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: False)
    monkeypatch.setattr(F, "scaled_dot_product_attention", _spy_sdpa)

    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn(1, 2, 5, 4)
    mask = torch.ones(1, 1, 3, 5, dtype=torch.bool)

    export_safe_scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    )

    assert captured["mask_dtype"] == torch.bool


def test_export_safe_attention_matches_sdpa_for_valid_masks():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 4, 5, 8)
    v = torch.randn(2, 4, 5, 8)
    mask = torch.tensor(
        [
            [[[True, True, False, False, False]]],
            [[[True, False, False, False, False]]],
        ],
        dtype=torch.bool,
    ).expand(2, 1, 3, 5)

    expected = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    )
    actual = export_safe_scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    )

    torch.testing.assert_close(actual, expected, atol=1.0e-6, rtol=1.0e-5)


def test_legacy_attention_export_avoids_isnan():
    torch.manual_seed(2)
    q = torch.randn(1, 4, 1, 8)
    k = torch.randn(1, 4, 16, 8)
    v = torch.randn(1, 4, 16, 8)
    mask = torch.ones(1, 1, 1, 16, dtype=torch.bool)

    op_types = _export_op_types(
        _ExportAttentionModule(),
        q,
        k,
        v,
        mask,
        input_names=["q", "k", "v", "mask"],
    )

    assert "IsNaN" not in op_types


def test_legacy_attention_export_ort_matches_pytorch_for_future_mask():
    torch.manual_seed(3)
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 4, 5, 8)
    v = torch.randn(2, 4, 5, 8)
    mask = torch.tensor(
        [
            [[[True, True, True, False, False]]],
            [[[True, False, False, False, False]]],
        ],
        dtype=torch.bool,
    ).expand(2, 1, 3, 5)

    expected = export_safe_scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    )
    actual = _run_onnx(
        _ExportAttentionModule(),
        q,
        k,
        v,
        mask,
        input_names=["q", "k", "v", "mask"],
    )

    np.testing.assert_allclose(
        actual, expected.detach().cpu().numpy(), atol=1.0e-6, rtol=1.0e-5
    )


def test_legacy_attention_export_ort_matches_pytorch_for_causal_path():
    torch.manual_seed(4)
    q = torch.randn(2, 4, 6, 8)
    k = torch.randn(2, 4, 6, 8)
    v = torch.randn(2, 4, 6, 8)

    expected = export_safe_scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=True,
    )
    actual = _run_onnx(
        _ExportCausalAttentionModule(),
        q,
        k,
        v,
        input_names=["q", "k", "v"],
    )

    np.testing.assert_allclose(
        actual, expected.detach().cpu().numpy(), atol=1.0e-6, rtol=1.0e-5
    )


def test_legacy_attention_export_ort_matches_pytorch_for_kv_mask():
    torch.manual_seed(5)
    q = torch.randn(2, 4, 1, 8)
    k = torch.randn(2, 4, 16, 8)
    v = torch.randn(2, 4, 16, 8)
    valid_lengths = torch.tensor([16, 5], dtype=torch.int64)
    mask = (
        torch.arange(16, dtype=torch.int64)[None, :] < valid_lengths[:, None]
    )
    mask = mask[:, None, None, :]

    expected = export_safe_scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    )
    actual = _run_onnx(
        _ExportAttentionModule(),
        q,
        k,
        v,
        mask,
        input_names=["q", "k", "v", "mask"],
    )

    np.testing.assert_allclose(
        actual, expected.detach().cpu().numpy(), atol=1.0e-6, rtol=1.0e-5
    )

# ============================================================================
# Merged from test_mjlab_export_metadata.py
# ============================================================================

"""Native export metadata must describe the nominal deployment robot, not DR."""

from types import SimpleNamespace

import onnx
import pytest
import torch
from onnx import TensorProto, helper

from holomotion.src.deploy.export import mjlab as mjlab_export


class _MetadataTestActor(torch.nn.Module):
    """Write a real minimal ONNX artifact without loading a trained policy."""

    def __init__(self):
        super().__init__()
        self.actor_module = SimpleNamespace(rope_max_seq_len=8)

    def export_onnx(self, *, onnx_path, opset_version):
        graph = helper.make_graph(
            [helper.make_node("Identity", ["obs"], ["actions"])],
            "metadata-regression",
            [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 3])],
            [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 3])],
        )
        onnx.save(
            helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", opset_version)]
            ),
            onnx_path,
        )
        return onnx_path


def _make_algo(monkeypatch, *, seed, training):
    names = ["right_ankle_roll_joint", "waist_pitch_joint", "left_hip_pitch_joint"]
    nominal = torch.tensor([0.125, 0.100, -0.200])
    nominal_batch = nominal.expand(3, -1).clone()
    generator = torch.Generator().manual_seed(seed)
    offsets = (torch.rand((3, 3), generator=generator) - 0.5) * 0.020
    runtime = SimpleNamespace(
        nominal_default=nominal_batch,
        default=nominal_batch + offsets,
        action_scale=torch.tensor([0.25, 0.25, 0.5]),
    )
    actor = _MetadataTestActor().train(training)
    algo = SimpleNamespace(
        config={},
        actor=actor,
        accelerator=SimpleNamespace(unwrap_model=lambda model, **kwargs: model),
        env=SimpleNamespace(
            composed=SimpleNamespace(robot=SimpleNamespace(dof_names=names)),
            runtime=runtime,
        ),
    )

    # Gain extraction requires native mjlab. Keep this test on the default-angle
    # boundary, using the real exporter and real ONNX metadata serialization.
    def nominal_gains(rt, ordered_names):
        assert rt is runtime
        assert ordered_names == names
        return [20.0, 40.0, 60.0], [0.5, 1.0, 1.5]

    monkeypatch.setattr(mjlab_export, "native_joint_gains", nominal_gains)
    return algo, nominal, names


@pytest.mark.parametrize("training", [False, True])
def test_export_uses_nominal_pose_across_randomized_environments(
    tmp_path, monkeypatch, training
):
    exports = []
    for seed in (7, 19):
        algo, nominal, names = _make_algo(monkeypatch, seed=seed, training=training)
        runtime = algo.env.runtime
        randomized_before = runtime.default.clone()
        nominal_before = runtime.nominal_default.clone()
        for env0 in (0, 2):
            # Changing which randomized environment is first must not change the
            # deployment contract. Runtime training values must remain intact.
            runtime.default = randomized_before.roll(env0, dims=0)
            before = runtime.default.clone()
            path = mjlab_export.export_mjlab_policy(
                algo, tmp_path / f"model_{seed}_{env0}.pt"
            )
            model = onnx.load(path)
            onnx.checker.check_model(model)
            metadata = {entry.key: entry.value for entry in model.metadata_props}
            values = [float(x) for x in metadata["default_joint_pos"].split(",")]
            assert values == pytest.approx(nominal.tolist(), abs=1e-6)
            assert metadata["joint_names"].split(",") == names
            assert metadata["joint_stiffness"] == "20.000,40.000,60.000"
            assert metadata["joint_damping"] == "0.500,1.000,1.500"
            assert metadata["action_scale"] == "0.250,0.250,0.500"
            torch.testing.assert_close(runtime.default, before, rtol=0, atol=0)
            torch.testing.assert_close(
                runtime.nominal_default, nominal_before, rtol=0, atol=0
            )
            assert algo.actor.training is training
            exports.append(metadata)
    assert all(metadata == exports[0] for metadata in exports)


def test_export_requires_nominal_pose_instead_of_falling_back_to_dr(
    tmp_path, monkeypatch
):
    algo, _, _ = _make_algo(monkeypatch, seed=7, training=True)
    del algo.env.runtime.nominal_default
    with pytest.raises(AttributeError, match="nominal_default"):
        mjlab_export.export_mjlab_policy(algo, tmp_path / "model.pt")
    assert algo.actor.training

# ============================================================================
# Merged from test_actor_export_config.py
# ============================================================================

import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from holomotion.src.models.layers.assembly import _clone_module_for_cpu_export
from holomotion.src.models.layers.attention import export_safe_scaled_dot_product_attention
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
from holomotion.src.models.policies.ppo.moe import GroupedMoETransformerPolicy
from holomotion.src.models.policies.ppo.reference_routing import (
    ReferenceRoutedGroupedMoETransformerPolicy,
    ReferenceRoutedGroupedMoETransformerPolicyV2,
    ReferenceRoutedGroupedMoETransformerPolicyV3,
)
from holomotion.src.models.policies.ppo.transformer import (
    PPOTFActor,
    PPOTFRefRouterActor,
    PPOTFRefRouterSeqActor,
    PPOTFRefRouterV3Actor,
)
from holomotion.src.deploy.export.ppo import export_policy_to_onnx
from tensordict import TensorDict

try:
    onnx = importlib.import_module("onnx")
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(
        f"Optional ONNX test dependency missing: {exc.name}"
    ) from exc


class _DummyTFModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_layers = 1
        self.max_ctx_len = 4
        self.n_kv_heads = 1
        self.head_dim = 2

    def forward(
        self,
        obs: torch.Tensor,
        past_key_values: torch.Tensor,
        current_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return obs[:, :2], past_key_values


class _DummyAttentionTFModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_layers = 1
        self.max_ctx_len = 4
        self.n_kv_heads = 1
        self.head_dim = 2

    def forward(
        self,
        obs: torch.Tensor,
        past_key_values: torch.Tensor,
        current_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = obs.shape[0]
        max_len = past_key_values.shape[3]
        valid_len = (current_pos + 1).clamp(max=max_len)
        pos_idx = torch.arange(max_len, device=obs.device, dtype=torch.int64)
        mask = (pos_idx[None, :] < valid_len[:, None])[:, None, None, :]

        q = obs[:, :2].reshape(batch_size, 1, 1, 2)
        k = torch.zeros(batch_size, 1, max_len, 2, device=obs.device)
        v = torch.ones(batch_size, 1, max_len, 2, device=obs.device)
        attn_out = export_safe_scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
        )
        actions = attn_out.reshape(batch_size, 2)
        return actions, past_key_values


class _RecordingDeviceModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.current_device = "cuda:0"
        self.to_calls = []

    def to(self, device):
        self.to_calls.append(str(device))
        self.current_device = str(device)
        return self


def _make_minimal_real_transformer_actor(
    *,
    n_layers: int = 1,
    routing_score_fn: str = "softmax",
    num_fine_experts: int = 1,
    top_k: int = 1,
    use_dynamic_bias: bool = False,
    dense_layer_at_last: bool = False,
    selected_expert_margin_to_unselected_enabled: bool = False,
    selected_expert_margin_to_unselected_target: float = 0.0,
) -> PPOTFActor:
    actor = PPOTFActor.__new__(PPOTFActor)
    nn.Module.__init__(actor)
    actor.actor_module = GroupedMoETransformerPolicy(
        input_dim=6,
        output_dim=2,
        module_config_dict={
            "type": "GroupedMoETransformerPolicy",
            "num_fine_experts": num_fine_experts,
            "num_shared_experts": 0,
            "top_k": top_k,
            "obs_embed_mlp_hidden": 8,
            "d_model": 8,
            "n_layers": n_layers,
            "n_heads": 2,
            "n_kv_heads": 1,
            "ff_mult": 1.0,
            "ff_mult_dense": 1,
            "attn_dropout": 0.0,
            "mlp_dropout": 0.0,
            "max_ctx_len": 4,
            "dense_layer_at_last": dense_layer_at_last,
            "use_gated_attn": False,
            "use_qk_norm": True,
            "routing_score_fn": routing_score_fn,
            "use_dynamic_bias": use_dynamic_bias,
            "selected_expert_margin_to_unselected": {
                "enabled": selected_expert_margin_to_unselected_enabled,
                "target": selected_expert_margin_to_unselected_target,
            },
        },
    )
    actor.obs_norm_enabled = False
    actor.obs_normalizer = nn.Identity()
    actor.obs_norm_clip = 0.0
    actor.assembler = SimpleNamespace(output_dim=6)
    return actor


def _capture_moe_router_outputs(
    monkeypatch,
    *,
    export_mode: bool,
    top_k: int,
    use_dynamic_bias: bool,
    x: torch.Tensor,
    router_weight: torch.Tensor,
    router_x: torch.Tensor | None = None,
    expert_bias: torch.Tensor | None = None,
):
    block = GroupedMoEBlock(
        d_model=x.shape[-1],
        n_heads=2,
        n_kv_heads=1,
        num_fine_experts=router_weight.shape[0],
        num_shared_experts=1,
        top_k=top_k,
        ff_mult=1.0,
        use_qk_norm=True,
        use_gated_attn=False,
        attn_dropout=0.0,
        mlp_dropout=0.0,
        use_dynamic_bias=use_dynamic_bias,
        routing_score_fn="softmax",
    )
    block.eval()

    with torch.no_grad():
        block.router.weight.copy_(router_weight)
        if expert_bias is not None:
            block.expert_bias.copy_(expert_bias)

    captured = {}

    def _fake_sparse_experts(
        x_input: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_scores: torch.Tensor,
    ) -> torch.Tensor:
        captured["topk_idx"] = topk_idx.detach().clone()
        captured["topk_scores"] = topk_scores.detach().clone()
        return torch.zeros_like(x_input)

    monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: export_mode)
    monkeypatch.setattr(block, "_compute_sparse_experts", _fake_sparse_experts)

    captured["output"] = block.compute_moe_ffn(x, router_x=router_x)
    return captured


def _make_minimal_ref_router_actor() -> PPOTFRefRouterActor:
    actor = PPOTFRefRouterActor.__new__(PPOTFRefRouterActor)
    nn.Module.__init__(actor)
    actor.actor_module = ReferenceRoutedGroupedMoETransformerPolicy(
        input_dim=8,
        output_dim=2,
        module_config_dict={
            "type": "ReferenceRoutedGroupedMoETransformerPolicy",
            "num_fine_experts": 4,
            "num_shared_experts": 0,
            "top_k": 2,
            "obs_embed_mlp_hidden": 8,
            "router_embed_mlp_hidden": 8,
            "router_input_dim": 4,
            "router_feature_indices": [0, 1, 4, 5],
            "d_model": 8,
            "n_layers": 2,
            "n_heads": 2,
            "n_kv_heads": 1,
            "ff_mult": 1.0,
            "ff_mult_dense": 1,
            "attn_dropout": 0.0,
            "mlp_dropout": 0.0,
            "max_ctx_len": 4,
            "use_gated_attn": False,
            "use_qk_norm": True,
            "routing_score_fn": "softmax",
            "use_dynamic_bias": False,
        },
    )
    actor.obs_norm_enabled = False
    actor.obs_normalizer = nn.Identity()
    actor.obs_norm_clip = 0.0
    actor.assembler = SimpleNamespace(output_dim=8)
    return actor


def _make_ref_router_v2_obs_schema() -> dict:
    return {
        "flattened_obs": {
            "seq_len": 1,
            "terms": [
                "unified/actor_ref_gravity_projection_cur",
                "unified/actor_ref_base_linvel_cur",
                "unified/actor_ref_base_angvel_cur",
                "unified/actor_ref_dof_pos_cur",
                "unified/actor_projected_gravity",
                "unified/actor_rel_robot_root_ang_vel",
                "unified/actor_dof_vel",
                "unified/actor_dof_pos",
                "unified/actor_ref_root_height_cur",
                "unified/actor_last_action",
            ],
        },
        "flattened_obs_fut": {
            "seq_len": 5,
            "terms": [
                "unified/actor_ref_gravity_projection_fut",
                "unified/actor_ref_base_linvel_fut",
                "unified/actor_ref_base_angvel_fut",
                "unified/actor_ref_dof_pos_fut",
                "unified/actor_ref_root_height_fut",
            ],
        },
    }


def _make_ref_router_v2_obs(batch_size: list[int]) -> TensorDict:
    shape = list(batch_size)
    actor_fut_shape = shape + [5]
    unified = TensorDict(
        {
            "actor_ref_gravity_projection_cur": torch.randn(*shape, 3),
            "actor_ref_base_linvel_cur": torch.randn(*shape, 3),
            "actor_ref_base_angvel_cur": torch.randn(*shape, 3),
            "actor_ref_dof_pos_cur": torch.randn(*shape, 2),
            "actor_projected_gravity": torch.randn(*shape, 3),
            "actor_rel_robot_root_ang_vel": torch.randn(*shape, 3),
            "actor_dof_vel": torch.randn(*shape, 3),
            "actor_dof_pos": torch.randn(*shape, 3),
            "actor_ref_root_height_cur": torch.randn(*shape, 1),
            "actor_last_action": torch.randn(*shape, 2),
            "actor_ref_gravity_projection_fut": torch.randn(
                *actor_fut_shape, 3
            ),
            "actor_ref_base_linvel_fut": torch.randn(*actor_fut_shape, 3),
            "actor_ref_base_angvel_fut": torch.randn(*actor_fut_shape, 3),
            "actor_ref_dof_pos_fut": torch.randn(*actor_fut_shape, 2),
            "actor_ref_root_height_fut": torch.randn(*actor_fut_shape, 1),
        },
        batch_size=shape,
    )
    return TensorDict({"unified": unified}, batch_size=shape)


def _make_minimal_ref_router_v2_actor() -> PPOTFRefRouterSeqActor:
    obs_schema = _make_ref_router_v2_obs_schema()
    obs_example = _make_ref_router_v2_obs([2])
    return PPOTFRefRouterSeqActor(
        obs_schema=obs_schema,
        module_config_dict={
            "type": "ReferenceRoutedGroupedMoETransformerPolicyV2",
            "num_fine_experts": 4,
            "num_shared_experts": 0,
            "top_k": 2,
            "obs_embed_mlp_hidden": 8,
            "d_model": 8,
            "n_layers": 2,
            "n_heads": 2,
            "n_kv_heads": 1,
            "ff_mult": 1.0,
            "ff_mult_dense": 1,
            "attn_dropout": 0.0,
            "mlp_dropout": 0.0,
            "max_ctx_len": 4,
            "use_gated_attn": False,
            "use_qk_norm": True,
            "routing_score_fn": "softmax",
            "use_dynamic_bias": False,
            "ref_hist_n_layers": 1,
            "ref_future_conv_channels": 8,
            "ref_future_conv_layers": 2,
            "ref_future_conv_kernel_size": 3,
            "ref_future_conv_stride": 2,
            "obs_norm": {"enabled": False},
            "output_dim": 2,
        },
        num_actions=2,
        init_noise_std=0.2,
        obs_example=obs_example,
    )


def _make_minimal_ref_router_v3_actor() -> PPOTFRefRouterV3Actor:
    obs_schema = _make_ref_router_v2_obs_schema()
    obs_example = _make_ref_router_v2_obs([2])
    return PPOTFRefRouterV3Actor(
        obs_schema=obs_schema,
        module_config_dict={
            "type": "ReferenceRoutedGroupedMoETransformerPolicyV3",
            "num_fine_experts": 4,
            "num_shared_experts": 0,
            "top_k": 2,
            "obs_embed_mlp_hidden": 8,
            "d_model": 8,
            "n_layers": 2,
            "n_heads": 2,
            "n_kv_heads": 1,
            "ff_mult": 1.0,
            "ff_mult_dense": 1,
            "attn_dropout": 0.0,
            "mlp_dropout": 0.0,
            "max_ctx_len": 4,
            "use_gated_attn": False,
            "use_qk_norm": True,
            "routing_score_fn": "softmax",
            "use_dynamic_bias": False,
            "ref_hist_n_layers": 1,
            "router_future_hidden_dim": 12,
            "router_layer_proj_hidden_dim": 10,
            "obs_norm": {"enabled": False},
            "output_dim": 2,
        },
        num_actions=2,
        init_noise_std=0.2,
        obs_example=obs_example,
    )


def test_export_policy_to_onnx_uses_opset_17(monkeypatch, tmp_path):
    captured = {}

    class _FakeActor:
        def eval(self):
            return self

        def export_onnx(
            self,
            *,
            onnx_path,
            opset_version,
            use_kv_cache=True,
        ):
            captured["onnx_path"] = onnx_path
            captured["opset_version"] = opset_version
            captured["use_kv_cache"] = use_kv_cache
            return str(onnx_path)

    actor = _FakeActor()
    algo = SimpleNamespace(
        actor=actor,
        critic=SimpleNamespace(eval=lambda: None),
        accelerator=SimpleNamespace(unwrap_model=lambda model: model),
        env=SimpleNamespace(_env=object()),
    )

    monkeypatch.setattr(
        "holomotion.src.deploy.export.ppo.attach_onnx_metadata_holomotion",
        lambda env, onnx_path: None,
    )

    checkpoint_path = tmp_path / "model.pt"
    checkpoint_path.write_bytes(b"")
    export_policy_to_onnx(algo, str(checkpoint_path), use_kv_cache=False)

    assert captured["opset_version"] == 17
    assert captured["use_kv_cache"] is False


def test_export_policy_to_onnx_restores_training_mode(monkeypatch, tmp_path):
    class _FakeActor:
        def __init__(self):
            self.training = True

        def eval(self):
            self.training = False
            return self

        def train(self, mode: bool = True):
            self.training = bool(mode)
            return self

        def export_onnx(
            self,
            *,
            onnx_path,
            opset_version,
            use_kv_cache=True,
        ):
            return str(onnx_path)

    class _FakeCritic:
        def __init__(self):
            self.training = True

        def eval(self):
            self.training = False
            return self

        def train(self, mode: bool = True):
            self.training = bool(mode)
            return self

    actor = _FakeActor()
    critic = _FakeCritic()
    algo = SimpleNamespace(
        actor=actor,
        critic=critic,
        accelerator=SimpleNamespace(unwrap_model=lambda model: model),
        env=SimpleNamespace(_env=object()),
    )

    monkeypatch.setattr(
        "holomotion.src.deploy.export.ppo.attach_onnx_metadata_holomotion",
        lambda env, onnx_path: None,
    )

    checkpoint_path = tmp_path / "model.pt"
    checkpoint_path.write_bytes(b"")
    export_policy_to_onnx(algo, str(checkpoint_path), use_kv_cache=False)

    assert actor.training is True
    assert critic.training is True


def test_clone_module_for_cpu_export_does_not_move_live_module(monkeypatch):
    module = _RecordingDeviceModule()

    monkeypatch.setattr(
        "holomotion.src.models.layers.assembly._module_device",
        lambda _: torch.device("cuda:0"),
    )

    cloned = _clone_module_for_cpu_export(module)

    assert module.to_calls == []
    assert module.current_device == "cuda:0"
    assert isinstance(cloned, _RecordingDeviceModule)
    assert cloned is not module


def test_ppotf_actor_export_uses_legacy_torchscript(monkeypatch, tmp_path):
    export_calls = []

    def _fake_export(*args, **kwargs):
        export_calls.append(kwargs)

    monkeypatch.setattr(torch.onnx, "export", _fake_export)

    actor = PPOTFActor.__new__(PPOTFActor)
    nn.Module.__init__(actor)
    actor.actor_module = _DummyTFModule()
    actor.obs_norm_enabled = False
    actor.obs_normalizer = nn.Identity()
    actor.obs_norm_clip = 0.0
    actor.assembler = SimpleNamespace(output_dim=6)

    out_path = tmp_path / "policy.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    assert len(export_calls) == 1
    assert export_calls[0]["opset_version"] == 17
    assert export_calls[0]["dynamo"] is False


def test_ppotf_actor_export_onnx_avoids_isnan(tmp_path):
    actor = PPOTFActor.__new__(PPOTFActor)
    nn.Module.__init__(actor)
    actor.actor_module = _DummyAttentionTFModule()
    actor.obs_norm_enabled = False
    actor.obs_normalizer = nn.Identity()
    actor.obs_norm_clip = 0.0
    actor.assembler = SimpleNamespace(output_dim=2)

    out_path = tmp_path / "policy.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    op_types = [node.op_type for node in model.graph.node]

    assert "IsNaN" not in op_types


def test_ppotf_real_transformer_export_onnx_avoids_isnan(tmp_path):
    actor = _make_minimal_real_transformer_actor()

    out_path = tmp_path / "policy_real_tf.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    op_types = [node.op_type for node in model.graph.node]

    assert "IsNaN" not in op_types


def test_ppotf_real_moe_transformer_export_reaches_router_ops(tmp_path):
    actor = _make_minimal_real_transformer_actor(
        n_layers=2,
        num_fine_experts=4,
        top_k=2,
        routing_score_fn="softmax",
    )

    out_path = tmp_path / "policy_real_moe_tf.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    op_types = [node.op_type for node in model.graph.node]

    assert "TopK" in op_types


def test_ppotf_real_moe_transformer_export_exposes_routing_outputs(tmp_path):
    actor = _make_minimal_real_transformer_actor(
        n_layers=3,
        num_fine_experts=4,
        top_k=2,
        routing_score_fn="softmax",
    )

    out_path = tmp_path / "policy_real_moe_tf_outputs.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    output_names = [value.name for value in model.graph.output]

    assert output_names == [
        "actions",
        "present_key_values",
        "moe_layer_1_expert_indices",
        "moe_layer_1_expert_logits",
        "moe_layer_2_expert_indices",
        "moe_layer_2_expert_logits",
    ]


def test_ppotf_real_moe_transformer_export_dense_last_uses_actual_moe_indices(
    tmp_path,
):
    actor = _make_minimal_real_transformer_actor(
        n_layers=4,
        num_fine_experts=4,
        top_k=2,
        routing_score_fn="softmax",
        dense_layer_at_last=True,
    )

    out_path = tmp_path / "policy_real_moe_tf_dense_last_outputs.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    output_names = [value.name for value in model.graph.output]

    assert output_names == [
        "actions",
        "present_key_values",
        "moe_layer_1_expert_indices",
        "moe_layer_1_expert_logits",
        "moe_layer_2_expert_indices",
        "moe_layer_2_expert_logits",
    ]


def test_ppotf_real_moe_transformer_export_avoids_reduce_log_sum_exp(
    tmp_path,
):
    actor = _make_minimal_real_transformer_actor(
        n_layers=2,
        num_fine_experts=4,
        top_k=2,
        routing_score_fn="softmax",
    )

    out_path = tmp_path / "policy_real_moe_tf_no_rlse.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    op_types = [node.op_type for node in model.graph.node]

    assert "ReduceLogSumExp" not in op_types


def test_export_safe_moe_router_matches_training_scores_for_topk1(monkeypatch):
    x = torch.tensor([[[1.0, -0.5, 0.25, 2.0]]], dtype=torch.float32)
    router_weight = torch.tensor(
        [
            [0.1, 0.3, -0.2, 0.5],
            [0.2, -0.4, 0.1, 0.7],
            [-0.3, 0.6, 0.2, -0.1],
            [0.4, 0.1, -0.5, 0.2],
        ],
        dtype=torch.float32,
    )

    eager = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=False,
        top_k=1,
        use_dynamic_bias=False,
        x=x,
        router_weight=router_weight,
    )
    export = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=True,
        top_k=1,
        use_dynamic_bias=False,
        x=x,
        router_weight=router_weight,
    )

    assert torch.equal(export["topk_idx"], eager["topk_idx"])
    torch.testing.assert_close(
        export["topk_scores"],
        eager["topk_scores"],
        atol=1.0e-6,
        rtol=1.0e-5,
    )


def test_export_safe_moe_router_matches_training_scores_with_dynamic_bias(
    monkeypatch,
):
    x = torch.tensor(
        [
            [[0.2, -1.0, 0.5, 1.1], [0.4, 0.3, -0.7, 0.9]],
            [[-0.6, 0.8, 1.0, -0.2], [0.1, -0.4, 0.6, 0.7]],
        ],
        dtype=torch.float32,
    )
    router_weight = torch.tensor(
        [
            [0.2, -0.1, 0.5, 0.3],
            [-0.4, 0.7, 0.2, 0.1],
            [0.6, 0.2, -0.3, 0.4],
            [0.1, 0.5, 0.4, -0.6],
        ],
        dtype=torch.float32,
    )
    expert_bias = torch.tensor([0.0, 0.4, -0.3, 0.2], dtype=torch.float32)

    eager = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=False,
        top_k=2,
        use_dynamic_bias=True,
        x=x,
        router_weight=router_weight,
        expert_bias=expert_bias,
    )
    export = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=True,
        top_k=2,
        use_dynamic_bias=True,
        x=x,
        router_weight=router_weight,
        expert_bias=expert_bias,
    )

    assert torch.equal(export["topk_idx"], eager["topk_idx"])
    torch.testing.assert_close(
        export["topk_scores"],
        eager["topk_scores"],
        atol=1.0e-6,
        rtol=1.0e-5,
    )


def test_grouped_moe_router_x_keeps_topk_when_main_input_changes(monkeypatch):
    router_weight = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    router_x = torch.tensor([[[4.0, 1.0, 0.0, 0.0]]], dtype=torch.float32)
    x_a = torch.tensor([[[0.0, 0.5, 1.0, 1.5]]], dtype=torch.float32)
    x_b = torch.tensor([[[3.0, -2.0, -1.0, 6.0]]], dtype=torch.float32)

    out_a = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=False,
        top_k=1,
        use_dynamic_bias=False,
        x=x_a,
        router_x=router_x,
        router_weight=router_weight,
    )
    out_b = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=False,
        top_k=1,
        use_dynamic_bias=False,
        x=x_b,
        router_x=router_x,
        router_weight=router_weight,
    )

    assert torch.equal(out_a["topk_idx"], out_b["topk_idx"])
    assert not torch.allclose(out_a["output"], out_b["output"])


def test_grouped_moe_router_x_changes_topk_when_router_input_changes(
    monkeypatch,
):
    router_weight = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    x = torch.tensor([[[0.1, 0.2, 0.3, 0.4]]], dtype=torch.float32)
    router_x_a = torch.tensor([[[3.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    router_x_b = torch.tensor([[[0.0, 5.0, 0.0, 0.0]]], dtype=torch.float32)

    out_a = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=False,
        top_k=1,
        use_dynamic_bias=False,
        x=x,
        router_x=router_x_a,
        router_weight=router_weight,
    )
    out_b = _capture_moe_router_outputs(
        monkeypatch,
        export_mode=False,
        top_k=1,
        use_dynamic_bias=False,
        x=x,
        router_x=router_x_b,
        router_weight=router_weight,
    )

    assert not torch.equal(out_a["topk_idx"], out_b["topk_idx"])


def test_ref_router_actor_export_keeps_single_obs_input_and_reaches_moe(
    tmp_path,
):
    actor = _make_minimal_ref_router_actor()

    out_path = tmp_path / "policy_ref_router.onnx"
    PPOTFActor.export_onnx(
        actor,
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    input_names = [value.name for value in model.graph.input]
    op_types = [node.op_type for node in model.graph.node]

    assert input_names == ["obs", "past_key_values", "step_idx"]
    assert "TopK" in op_types


def test_ref_router_v2_actor_export_keeps_single_obs_input_and_reaches_moe(
    tmp_path,
):
    actor = _make_minimal_ref_router_v2_actor()

    assert actor.onnx_past_key_values_shape(batch_size=1) == (
        3,
        2,
        1,
        4,
        1,
        4,
    )

    out_path = tmp_path / "policy_ref_router_v2.onnx"
    actor.export_onnx(
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    input_names = [value.name for value in model.graph.input]
    op_types = [node.op_type for node in model.graph.node]

    assert input_names == ["obs", "past_key_values", "step_idx"]
    assert "TopK" in op_types


def test_ref_router_v3_actor_export_keeps_single_obs_input_and_reaches_moe(
    tmp_path,
):
    actor = _make_minimal_ref_router_v3_actor()

    assert actor.onnx_past_key_values_shape(batch_size=1) == (
        3,
        2,
        1,
        4,
        1,
        4,
    )

    out_path = tmp_path / "policy_ref_router_v3.onnx"
    actor.export_onnx(
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    input_names = [value.name for value in model.graph.input]
    op_types = [node.op_type for node in model.graph.node]

    assert input_names == ["obs", "past_key_values", "step_idx"]
    assert "TopK" in op_types


def test_real_transformer_actor_export_supports_selected_expert_margin(
    tmp_path,
):
    actor = _make_minimal_real_transformer_actor(
        n_layers=2,
        num_fine_experts=4,
        top_k=2,
        selected_expert_margin_to_unselected_enabled=True,
        selected_expert_margin_to_unselected_target=0.4,
    )

    out_path = tmp_path / "policy_selected_expert_margin.onnx"
    actor.export_onnx(
        out_path,
        opset_version=17,
        use_kv_cache=True,
    )

    model = onnx.load(str(out_path))
    input_names = [value.name for value in model.graph.input]
    op_types = [node.op_type for node in model.graph.node]

    assert input_names == ["obs", "past_key_values", "step_idx"]
    assert "TopK" in op_types
