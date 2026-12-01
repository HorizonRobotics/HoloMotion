from types import SimpleNamespace
import pytest
import torch
from holomotion.src.algo.supermimic.critic_transformer import (
    DenseTransformerCritic,
)
from holomotion.src.algo.supermimic.learner import ReferenceLearner


def test_value_shape_and_state_goal_gradients():
    torch.manual_seed(11)
    critic = DenseTransformerCritic(184, 730)
    x = torch.randn(2, 3, 914, requires_grad=True)
    value = critic(x)
    assert value.shape == (2, 3)
    value.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[..., :184].abs().sum() > 0
    assert x.grad[..., 184:].abs().sum() > 0
    # Actor updates freeze critic weights but still require state gradients.
    critic.requires_grad_(False)
    z = x.detach().requires_grad_()
    critic(z).sum().backward()
    assert z.grad.abs().sum() > 0


@pytest.mark.parametrize("actor", ["mlp", "shared_transformer"])
def test_critic_switch_preserves_actor_world_initialization_and_rng(actor):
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
        world_model="mlp",
        critic_model="mlp",
    )
    torch.manual_seed(7)
    baseline = ReferenceLearner(args, None, SimpleNamespace(obs_dim=93), None)
    rng = torch.random.get_rng_state().clone()
    args.critic_model = "dense_transformer"
    torch.manual_seed(7)
    candidate = ReferenceLearner(args, None, SimpleNamespace(obs_dim=93), None)
    assert isinstance(candidate.critic, DenseTransformerCritic)
    for name in ("pi", "wm"):
        for key, value in getattr(baseline, name).state_dict().items():
            torch.testing.assert_close(
                value,
                getattr(candidate, name).state_dict()[key],
                rtol=0,
                atol=0,
            )
    torch.testing.assert_close(
        rng, torch.random.get_rng_state(), rtol=0, atol=0
    )


def test_value_fitting_reduces_loss():
    torch.manual_seed(19)
    critic = DenseTransformerCritic(184, 730)
    x = torch.randn(8, 914)
    target = torch.linspace(-1, 1, 8)
    opt = torch.optim.Adam(critic.parameters(), lr=1e-4)
    before = (critic(x) - target).square().mean().detach()
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        loss = (critic(x) - target).square().mean()
        loss.backward()
        opt.step()
    assert (critic(x) - target).square().mean() < before
