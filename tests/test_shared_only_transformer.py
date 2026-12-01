"""Shared-only ablation keeps expert width and recurrent attention semantics."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from holomotion.src.modules.network_modules import (
    GroupedMoETransformerPolicy,
    ModernTransformerBlock,
)


def _config(**overrides):
    return dict(
        num_fine_experts=0,
        num_shared_experts=1,
        top_k=0,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
        dense_layer_at_first=False,
        ff_mult=0.5,
        ff_mult_dense=4,
        obs_embed_mlp_hidden=32,
        max_ctx_len=8,
        rope_max_seq_len=32,
        **overrides,
    )


def _model(**overrides):
    return GroupedMoETransformerPolicy(7, 3, _config(**overrides))


def test_shared_only_config_preserves_original_expert_width_and_model_size():
    config_dir = Path(__file__).resolve().parents[1] / "holomotion/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(
            config_name="modules/motion_tracking/motion_tracking_tf-shared-only"
        )
    options = OmegaConf.to_container(cfg.modules.actor, resolve=False)
    assert (options["num_fine_experts"], options["top_k"]) == (0, 0)
    assert options["num_shared_experts"] == 1
    assert options["d_model"] == 512 and options["ff_mult"] == 0.5
    options.update(
        routing_score_fn="softmax",
        routing_scale=1.0,
        use_dynamic_bias=False,
        bias_update_rate=0.001,
        expert_bias_clip=0.0,
    )
    with torch.device("meta"):
        model = GroupedMoETransformerPolicy(604, 29, options)
    assert isinstance(model.layers[0], ModernTransformerBlock)
    assert sum(p.numel() for p in model.layers[0].mlp.parameters()) == 394240
    assert sum(p.numel() for p in model.parameters()) == 3752093
    assert not any("router" in name for name, _ in model.named_parameters())


@pytest.mark.parametrize(
    "overrides", [{"top_k": 2}, {"num_shared_experts": 0}]
)
def test_empty_or_inconsistent_shared_only_configuration_is_rejected(
    overrides,
):
    options = _config()
    options.update(overrides)
    with pytest.raises(ValueError, match="Shared-only"):
        GroupedMoETransformerPolicy(7, 3, options)


def test_sequence_and_reused_kv_outputs_match():
    torch.manual_seed(17)
    model = _model().eval()
    observations = torch.randn(2, 7, 7)
    with torch.no_grad():
        sequence = model.sequence_mu(observations)
        model.reset_kv_cache(2, "cpu")
        reused = torch.stack(
            [model.single_step_mu(observations[:, t]) for t in range(7)],
            dim=1,
        )
    torch.testing.assert_close(reused, sequence, rtol=1e-5, atol=1e-6)
    assert model._kv_cache_abs_pos.tolist() == [7, 7]


def test_wrapped_kv_matches_sliding_causal_attention():
    torch.manual_seed(29)
    options = _config()
    options["max_ctx_len"] = 4
    model = GroupedMoETransformerPolicy(7, 3, options).eval()
    observations = torch.randn(2, 11, 7)
    # A single layer's fresh sliding window is an independent reference:
    # RoPE attention depends on relative positions, so shifting the window
    # origin leaves the last token's output unchanged.
    with torch.no_grad():
        reference = torch.stack(
            [
                model.sequence_mu(observations[:, max(0, t - 3) : t + 1])[
                    :, -1
                ]
                for t in range(11)
            ],
            dim=1,
        )
        model.reset_kv_cache(2, "cpu")
        reused = torch.stack(
            [model.single_step_mu(observations[:, t]) for t in range(11)],
            dim=1,
        )
    torch.testing.assert_close(reused, reference, rtol=1e-5, atol=1e-6)
    assert model._kv_cache_len.tolist() == [4, 4]
    assert model._kv_cache_abs_pos.tolist() == [11, 11]


def test_reset_discards_only_the_selected_environment_history():
    torch.manual_seed(41)
    model = _model().eval()
    observations = torch.randn(2, 5, 7)
    with torch.no_grad():
        model.reset_kv_cache(2, "cpu")
        for t in range(4):
            model.single_step_mu(observations[:, t])
        model.clear_env_cache(torch.tensor([0]))
        mixed = model.single_step_mu(observations[:, 4])
        model.reset_kv_cache(1, "cpu")
        fresh = model.single_step_mu(observations[:1, 4])
    torch.testing.assert_close(mixed[:1], fresh, rtol=1e-5, atol=1e-6)


def test_shared_only_training_keeps_temporal_input_gradients():
    torch.manual_seed(53)
    model = _model().train()
    observations = torch.randn(2, 5, 7, requires_grad=True)
    model.sequence_mu(observations)[:, -1].square().sum().backward()
    assert observations.grad[:, :-1].abs().sum() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_functional_kv_reuse_preserves_prior_memory_and_temporal_gradients():
    torch.manual_seed(67)
    model = _model().train()
    observations = torch.randn(2, 5, 7, requires_grad=True)
    cache = torch.zeros(1, 2, 2, 8, 2, 4)
    position = torch.zeros(2, dtype=torch.long)
    saved = []
    for t in range(5):
        previous = cache
        untouched = previous.detach().clone()
        action, cache = model._forward_inference_onnx(
            observations[:, t], cache, position, functional_cache=True
        )
        torch.testing.assert_close(previous, untouched, rtol=0, atol=0)
        saved.append(action)
        position = position + 1
    saved[-1].square().sum().backward()
    assert observations.grad[:, :-1].abs().sum() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_functional_and_inference_cache_match_through_wraparound():
    torch.manual_seed(79)
    model = _model().eval()
    observations = torch.randn(2, 13, 7)
    cache = torch.zeros(1, 2, 2, 8, 2, 4)
    position = torch.zeros(2, dtype=torch.long)
    model.reset_kv_cache(2, "cpu")
    with torch.no_grad():
        for t in range(13):
            reference = model.single_step_mu(observations[:, t])
            action, cache = model._forward_inference_onnx(
                observations[:, t], cache, position, functional_cache=True
            )
            torch.testing.assert_close(action, reference, rtol=1e-5, atol=1e-6)
            position = position + 1
