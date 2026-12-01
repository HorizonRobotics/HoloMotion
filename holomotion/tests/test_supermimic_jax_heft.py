"""Optional CPU checks for the pinned JAX/XLA native-task adapter.

The external XMimic source must be the pinned release in xmimic_upstream.json.
GPU BF16 and complete native-task qualification remain experiment artifacts.
"""

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("xmimic.rot")

from holomotion.src.algo.supermimic import jax_heft as h  # noqa: E402
from holomotion.src.algo.supermimic.transformer import (  # noqa: E402
    SharedTransformerPolicy,
)


def arrays(model):
    return {
        n: jnp.array(p.detach().cpu().numpy())
        for n, p in model.named_parameters()
    }


@pytest.fixture(autouse=True)
def precision():
    h.set_compute_dtype(None)
    yield
    h.set_compute_dtype(None)


@pytest.mark.parametrize("experts", [0, 2])
def test_shared_routed_sequence_and_ring(experts):
    torch.manual_seed(811)
    actor = SharedTransformerPolicy(
        383,
        292,
        hist=8,
        kv_reuse=True,
        input_representation="heft_style",
        options={"num_fine_experts": experts, "top_k": experts},
    )
    x = torch.randn(2, 8, 383, requires_grad=True)
    y = actor.net.sequence_mu(x)
    weights = torch.linspace(0.1, 1.0, y.numel()).reshape(y.shape)
    (y * weights).mean().backward()
    p = arrays(actor)

    def loss(p, x):
        value = h.actor_sequence(p, x, top_k=experts)
        return (value * jnp.array(weights.numpy())).mean(), value

    (_, actual), (g, gx) = jax.jit(
        jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    )(p, jnp.array(x.detach().numpy()))
    np.testing.assert_allclose(
        actual, y.detach().numpy(), atol=2e-6, rtol=2e-5
    )
    np.testing.assert_allclose(gx, x.grad.numpy(), atol=2e-6, rtol=2e-5)
    for name, par in actor.named_parameters():
        np.testing.assert_allclose(
            g[name], par.grad.numpy(), atol=2e-6, rtol=2e-5
        )
    # Two wraparounds, with an independent row reset inside the sequence.
    seq = torch.randn(2, 21, 383)
    fresh = torch.zeros(21, 2, dtype=torch.bool)
    fresh[9, 1] = True
    actor.begin_rollout()
    expected = (
        torch.stack(
            [
                actor.rollout_action(seq[:, i], torch.zeros(2, 292), fresh[i])
                for i in range(21)
            ]
        )
        .detach()
        .numpy()
    )

    def body(cache, item):
        action, cache = h.actor_stream_step(
            p, item[0] / np.sqrt(1.0001), cache, top_k=experts, fresh=item[1]
        )
        return cache, action

    actual = jax.jit(
        lambda: jax.lax.scan(
            body,
            h.actor_empty(2, 8),
            (jnp.array(seq.numpy()).swapaxes(0, 1), jnp.array(fresh.numpy())),
        )[1]
    )()
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("step", [0, 7])
@pytest.mark.parametrize("beta2", [0.999, 0.95])
def test_adam_identical_supplied_gradient(step, beta2):
    torch.manual_seed(17)
    p = torch.nn.Parameter(torch.randn(1003))
    g = torch.randn_like(p) * 0.01
    g[:100] *= 1e-8
    m = torch.randn_like(p) * 0.003 if step else torch.zeros_like(p)
    v = torch.rand_like(p) * 0.001 if step else torch.zeros_like(p)
    opt = torch.optim.Adam([p], lr=4e-4, betas=(0.9, beta2), eps=1e-8)
    opt.state[p].update(
        step=torch.tensor(float(step)), exp_avg=m.clone(), exp_avg_sq=v.clone()
    )
    args = tuple(jnp.array(x.detach().numpy()) for x in (p, g, m, v))
    p.grad = g
    opt.step()
    actual, am, av, count = h.adam_step(*args, step, 4e-4, beta2=beta2)
    np.testing.assert_allclose(
        actual, p.detach().numpy(), atol=2e-6, rtol=2e-5
    )
    np.testing.assert_allclose(
        am, opt.state[p]["exp_avg"].numpy(), atol=2e-6, rtol=2e-5
    )
    np.testing.assert_allclose(
        av, opt.state[p]["exp_avg_sq"].numpy(), atol=2e-6, rtol=2e-5
    )
    assert int(count) == step + 1


def test_portable_numpy_rng_state():
    from holomotion.src.algo.supermimic.checkpoint import (
        portable_numpy_rng_state,
    )

    old = np.random.get_state()
    try:
        np.random.seed(141)
        state = portable_numpy_rng_state()
        expected = np.random.random(11)
        assert isinstance(state[1], list)
        np.random.set_state(state)
        np.testing.assert_array_equal(np.random.random(11), expected)
    finally:
        np.random.set_state(old)


def test_critic_mixed_compute_returns_float32():
    from holomotion.src.algo.supermimic.critic_transformer import (
        DenseTransformerCritic,
    )

    critic = DenseTransformerCritic(185, 292)
    h.set_compute_dtype(jnp.bfloat16)
    b = {n: jnp.array(x.numpy()) for n, x in critic.named_buffers()}
    result = h.critic(arrays(critic), b, jnp.zeros((2, 477)), 185, 292)
    assert result.dtype == jnp.float32


def test_deferred_masked_world_loss_and_all_gradients():
    from types import SimpleNamespace

    from holomotion.src.algo.supermimic.jax_learner import (
        JaxNativeLearner,
        buffers,
        parameters,
        to_jax,
    )
    from holomotion.src.algo.supermimic.networks import WorldModel

    torch.manual_seed(119)
    learner = JaxNativeLearner.__new__(JaxNativeLearner)
    learner.args = SimpleNamespace(wm_window=3, wm_loss_reduction="mean")
    learner.wm = WorldModel(hidden=(32, 32, 32), context_extra=1)
    learner.ERR_FLOOR = torch.full((70,), 0.1)
    with torch.no_grad():
        learner.wm.net[-1].weight.normal_(0, 0.002)
    s = torch.randn(2, 4, 71) * 0.05
    s[..., 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    w = dict(
        s=s[:, :3],
        s1=s[:, 1:],
        a=torch.randn(2, 3, 29) * 0.1,
        xi=torch.randn(2, 3, 34) * 0.01,
        mask=torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]),
    )
    expected, _ = learner._world_loss(
        w["s"], w["a"], w["xi"], w["s1"], w["mask"]
    )
    expected.backward()
    (actual, _), g = jax.jit(learner._jax_deferred_world_grad)(
        parameters(learner.wm), buffers(learner.wm), jax.tree.map(to_jax, w)
    )
    np.testing.assert_allclose(
        actual, expected.detach().numpy(), atol=2e-6, rtol=2e-5
    )
    for name, p in learner.wm.named_parameters():
        np.testing.assert_allclose(
            g[name], p.grad.numpy(), atol=2e-6, rtol=2e-5
        )


def test_stage3_closed_gate_preserves_shared_action_and_can_open():
    key = jax.random.key(44)
    x = jax.random.normal(key, (2, 1, 8))
    ref = jax.random.normal(jax.random.fold_in(key, 1), (2, 1, 144))
    rng = np.random.default_rng(44)
    p = {
        "ffn.shared_experts.gate_up_proj.weight": jnp.ones((16, 8)),
        "ffn.shared_experts.down_proj.weight": jnp.ones((8, 8)),
        "ffn.gate_up_proj": jnp.asarray(
            rng.normal(size=(1024, 8, 16)), dtype=jnp.float32
        ),
        "ffn.down_proj": jnp.asarray(
            rng.normal(size=(1024, 8, 8)), dtype=jnp.float32
        ),
        "ffn.residual_gate.weight": jnp.zeros((1, 144)),
    }
    router = jnp.zeros((1024, 144))

    def forward(bias, router_weights):
        weights = dict(p)
        weights["ffn.residual_gate.bias"] = jnp.asarray([bias])
        weights["ffn.router.weight"] = router_weights
        return h.ffn(weights, "ffn", x, 1024, router_x=ref)

    shared = h.swiglu(p, "ffn.shared_experts", x)
    np.testing.assert_array_equal(forward(-3.0, router), shared)
    residual = forward(3.0, router) - shared

    def loss(bias, router_weights):
        return -(forward(bias, router_weights) * residual).sum()

    gate_grad, router_grad = jax.grad(loss, (0, 1))(-3.0, router)
    assert gate_grad < 0.0
    np.testing.assert_array_equal(router_grad, jnp.zeros_like(router))
    _, router_grad = jax.grad(loss, (0, 1))(-3.0 - 0.01 * gate_grad, router)
    assert jnp.linalg.norm(router_grad) > 0.0
    np.testing.assert_array_equal(forward(-9.0, router), shared)
    np.testing.assert_array_equal(forward(9.0, router), forward(3.0, router))
