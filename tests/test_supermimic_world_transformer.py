"""Dynamics interface, conditioning gradients and controlled initialization."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.learner import ReferenceLearner
from holomotion.src.algo.supermimic.networks import WorldModel
from holomotion.src.algo.supermimic.world_transformer import (
    DenseTransformerWorldModel,
)
from holomotion.src.env.reference_tracking.mdp import INV_DIM, NUM_J, XI_DIM


def test_dense_world_initialization_is_independent_of_actor_architecture():
    models = []
    for actor in ("mlp", "shared_transformer"):
        torch.manual_seed(13)
        args = SimpleNamespace(
            device="cpu",
            goal_frames=10,
            hist=10,
            horizon=24,
            lr=4e-4,
            compile=False,
            actor=actor,
            kv_reuse=False,
            actor_input="supermimic",
            world_model="dense_transformer",
        )
        models.append(
            ReferenceLearner(args, None, SimpleNamespace(obs_dim=93), None).wm
        )
    for key, value in models[0].state_dict().items():
        torch.testing.assert_close(
            value, models[1].state_dict()[key], rtol=0, atol=0
        )


def test_zero_head_preserves_existing_state_increment_contract():
    torch.manual_seed(31)
    reference, candidate = WorldModel(), DenseTransformerWorldModel()
    candidate.out_norm.load_state_dict(reference.out_norm.state_dict())
    delta = torch.linspace(-0.01, 0.01, 70)
    reference.out_norm.mean.copy_(delta)
    candidate.out_norm.mean.copy_(delta)
    state = (
        torch.randn(2, 3),
        torch.eye(3).expand(2, 3, 3),
        torch.randn(2, 3),
        torch.randn(2, 3),
        torch.randn(2, 29),
        torch.randn(2, 29),
    )
    action, context = torch.randn(2, 29), torch.randn(2, 33)
    expected = reference.step(state, action, context)
    actual = candidate.step(state, action, context)
    for before, after in zip(expected, actual):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert after.dtype == torch.float32


def test_attention_conditions_on_state_action_and_context_with_leading_dimensions():
    torch.manual_seed(19)
    model = DenseTransformerWorldModel()
    # The zero output head intentionally blocks upstream gradients at init.
    # Exercise its learned regime to detect an accidental causal mask that
    # would hide actions and context from the state-token readout.
    torch.nn.init.normal_(model.net.head.weight, std=0.02)
    inputs = torch.randn(2, 3, model.in_dim, requires_grad=True)
    output = model.net(inputs)
    assert output.shape == (2, 3, 70)
    output.square().mean().backward()
    for gradient in inputs.grad.split((INV_DIM, NUM_J, XI_DIM), dim=-1):
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


@pytest.mark.parametrize("actor", ["mlp", "shared_transformer"])
def test_changing_only_world_model_preserves_actor_critic_and_outer_rng(actor):
    args = SimpleNamespace(
        device="cpu",
        goal_frames=10,
        hist=10 if actor == "mlp" else 32,
        horizon=24,
        lr=4e-4,
        compile=False,
        actor=actor,
        kv_reuse=actor != "mlp",
        actor_input="supermimic" if actor == "mlp" else "original_moe",
        world_model="mlp",
    )
    mdp = SimpleNamespace(obs_dim=93 if actor == "mlp" else 604)
    torch.manual_seed(47)
    baseline = ReferenceLearner(args, None, mdp, None)
    outer_rng = torch.random.get_rng_state().clone()
    torch.manual_seed(47)
    args.world_model = "dense_transformer"
    candidate = ReferenceLearner(args, None, mdp, None)
    assert isinstance(candidate.wm, DenseTransformerWorldModel)
    for name in ("pi", "critic"):
        before, after = (
            getattr(baseline, name).state_dict(),
            getattr(candidate, name).state_dict(),
        )
        assert before.keys() == after.keys()
        for key in before:
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    torch.testing.assert_close(
        torch.random.get_rng_state(), outer_rng, rtol=0, atol=0
    )
