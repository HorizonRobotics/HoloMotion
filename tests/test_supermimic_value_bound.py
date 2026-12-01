"""Value-ceiling semantics and frozen-critic input derivatives."""

import numpy as np
import pytest
import torch

from holomotion.src.algo.supermimic.value_bound import (
    jax_lambda_returns,
    jax_upper_bound,
    torch_lambda_returns,
    torch_upper_bound,
)


def test_disabled_bound_preserves_identity_and_unbounded_returns():
    value = torch.tensor([-4.0, 10.0, 20.0], requires_grad=True)
    assert torch_upper_bound(value, None) is value
    rewards = torch.tensor([[-8.0], [0.0]])
    dones = torch.zeros_like(rewards)
    values = torch.tensor([[0.0], [40.0], [40.0]])
    actual = torch_lambda_returns(rewards, dones, values, 0.5, 0.5)
    torch.testing.assert_close(
        actual, torch.tensor([[7.0], [20.0]]), rtol=0, atol=0
    )


def test_completed_targets_are_clipped_without_clipping_v_or_carry():
    rewards = torch.tensor([[-8.0, -8.0], [0.0, 0.0]])
    dones = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    values = torch.tensor([[0.0, 0.0], [40.0, 40.0], [40.0, 40.0]])
    actual = torch_lambda_returns(rewards, dones, values, 0.5, 0.5, 10.0)
    # Clipping V or carry inside recursion would change the leading 7.0.
    expected = torch.tensor([[7.0, -8.0], [10.0, 10.0]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_frozen_critic_preserves_state_and_survival_gradients():
    critic = torch.nn.Linear(1, 1, bias=False)
    critic.weight.data.fill_(2)
    critic.requires_grad_(False)
    state = torch.tensor([[-1.0], [2.0], [3.5]], requires_grad=True)
    survival = torch.tensor([0.2, 0.4, 0.6], requires_grad=True)
    bootstrap = torch_upper_bound(critic(state).squeeze(-1), 4.0)
    (survival * bootstrap).sum().backward()
    torch.testing.assert_close(state.grad[:, 0], torch.tensor([0.4, 0.8, 0.0]))
    torch.testing.assert_close(survival.grad, torch.tensor([-2.0, 4.0, 4.0]))
    assert critic.weight.grad is None


@pytest.mark.parametrize("upper", [None, 10.0])
def test_jitted_jax_returns_match_torch_with_soft_and_hard_done(upper):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    rewards = np.array([[-8.0, -8.0, 0.1], [0.0, 0.0, 0.1]], dtype=np.float32)
    dones = np.array([[0.0, 1.0, 0.25], [0.0, 0.0, 0.5]], dtype=np.float32)
    values = np.array(
        [[0.0, 0.0, 10.0], [40.0, 40.0, 30.0], [40.0, 40.0, -2.0]],
        dtype=np.float32,
    )
    reference = torch_lambda_returns(
        *map(torch.from_numpy, (rewards, dones, values)), 0.5, 0.5, upper
    )
    actual = jax.jit(
        lambda r, d, v: jax_lambda_returns(r, d, v, 0.5, 0.5, upper)
    )(*map(jnp.asarray, (rewards, dones, values)))
    np.testing.assert_allclose(
        np.asarray(actual), reference.numpy(), rtol=1e-6, atol=1e-6
    )


def test_jitted_jax_matches_torch_gradient_at_ceiling_and_both_sides():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    values = np.array([-4.0, 9.999, 10.0, 10.001, 20.0], dtype=np.float32)
    reference = torch.tensor(values, requires_grad=True)
    clipped = torch_upper_bound(reference, 10.0)
    clipped.sum().backward()
    result, grad = jax.jit(
        jax.value_and_grad(lambda v: jax_upper_bound(v, 10.0).sum())
    )(jnp.asarray(values))
    np.testing.assert_allclose(
        np.asarray(result), clipped.detach().sum().numpy(), rtol=0, atol=0
    )
    np.testing.assert_array_equal(np.asarray(grad), reference.grad.numpy())


def test_value_ceiling_cli_is_opt_in(tmp_path):
    from holomotion.scripts.training.holomotion_1_5_runner import build_parser
    from holomotion.src.algo.supermimic.config import SuperMimicConfig

    manifest, robot = tmp_path / "manifest.json", tmp_path / "robot.urdf"
    manifest.write_text("{}")
    robot.write_text("<robot/>")
    argv = [
        "--manifest",
        str(manifest),
        "--robot-urdf",
        str(robot),
        "--output",
        str(tmp_path / "out"),
    ]
    for flag, enabled in (
        ([], False),
        (["--value-upper-bound"], True),
        (["--no-value-upper-bound"], False),
    ):
        config = SuperMimicConfig.from_mapping(
            vars(build_parser().parse_args(argv + flag))
        )
        assert config.value_upper_bound is enabled


def test_clip_observations_are_detached_and_count_only_strict_exceedance():
    from holomotion.src.algo.supermimic.value_bound import torch_bound_stats

    values = torch.tensor([-2.0, 10.0, 11.0, 20.0], requires_grad=True)
    stats = torch_bound_stats(values, 10.0, "bootstrap")
    assert int(stats["bootstrap_above_count"]) == 2
    assert stats["bootstrap_sample_count"] == 4
    assert float(stats["bootstrap_clipped_fraction"]) == 0.5
    assert float(stats["bootstrap_raw_max"]) == 20.0
    assert all(
        not value.requires_grad
        for value in stats.values()
        if isinstance(value, torch.Tensor)
    )
    assert values.grad is None
