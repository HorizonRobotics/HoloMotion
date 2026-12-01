"""Regression coverage for Stage 3 routing and density-adaptive gradients."""

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from holomotion.src.algo.supermimic.stage2_entmax import jax_entmax_route  # noqa: E402
from holomotion.src.algo.supermimic.stage3 import jax_dense  # noqa: E402
from holomotion.src.algo.supermimic.stage3_experts import (  # noqa: E402
    _eligible,
    jax_adaptive_mix,
)


@pytest.mark.parametrize(
    ("progress", "outlier", "sparse"),
    [(0.0, False, False), (0.66, False, True), (0.66, True, False)],
)
def test_adaptive_mix_preserves_router_and_expert_gradients(
    progress, outlier, sparse
):
    rng = np.random.default_rng(481)
    tokens = jnp.asarray(rng.normal(0, 0.2, size=(545, 1, 8)), jnp.float32)
    first = jnp.asarray(rng.normal(0, 0.1, size=(64, 8, 8)), jnp.float32)
    down = jnp.asarray(rng.normal(0, 0.1, size=(64, 4, 8)), jnp.float32)
    logits = (
        jnp.full((545, 1, 64), -9.0).at[..., :2].set(jnp.array([4.0, 3.0]))
    )
    # Force fallback via per-token capacity with a sparse average.
    if outlier:
        logits = logits.at[0].set(0)
    assert bool(_eligible(jax_entmax_route(logits, progress, 2))) == sparse
    cotangent = jnp.asarray(
        rng.uniform(-0.5, 0.5, size=tokens.shape), jnp.float32
    )

    def evaluate(kernel):
        def objective(x, up, down, scores):
            value = kernel(x, up, down, jax_entmax_route(scores, progress, 2))
            return jnp.sum(cotangent * value), value

        fn = jax.jit(
            jax.value_and_grad(objective, argnums=(0, 1, 2, 3), has_aux=True)
        )
        return fn(tokens, first, down, logits)

    actual = evaluate(jax_adaptive_mix)
    expected = evaluate(jax_dense)
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(left, right, atol=2e-6, rtol=4e-4)


def test_stream_router_ignores_state_and_history(monkeypatch):
    pytest.importorskip("xmimic.rot")
    from holomotion.src.algo.supermimic import jax_heft as h
    from holomotion.src.algo.supermimic.reference_router import (
        reference_motion_indices,
    )
    from holomotion.src.algo.supermimic.transformer import (
        SharedTransformerPolicy,
    )

    torch.manual_seed(57)
    actor = SharedTransformerPolicy(
        383,
        292,
        hist=8,
        kv_reuse=True,
        input_representation="heft_style",
        options={"num_fine_experts": 2, "top_k": 2},
    )
    p = {
        name: jnp.asarray(value.detach().numpy())
        for name, value in actor.named_parameters()
    }
    ref = reference_motion_indices("heft_style", 383)
    assert len(ref) == 144
    rng = np.random.default_rng(571)
    first, second = jnp.asarray(rng.normal(size=(2, 1, 383)), jnp.float32)
    second = second.at[:, jnp.asarray(ref)].set(first[:, jnp.asarray(ref)])
    histories = jnp.asarray(rng.normal(size=(2, 1, 7, 383)), jnp.float32)
    indices = jnp.asarray(ref)
    second_history = (
        histories[1].at[..., indices].set(histories[0][..., indices])
    )
    histories = histories.at[1].set(second_history)
    original = h.linear
    observed = []

    def capture(parameters, prefix, value):
        output = original(parameters, prefix, value)
        if prefix == "net.layers.0.router":
            observed.append(np.asarray(output))
        return output

    monkeypatch.setattr(h, "linear", capture)
    for token, history in zip((first, second), histories, strict=True):
        h.actor_stream_step(p, token, h.actor_prefill(p, history, 8), top_k=2)
    assert len(observed) == 2
    np.testing.assert_array_equal(*observed)


def test_trainable_stage3_ffn_uses_adaptive_mixture(monkeypatch):
    pytest.importorskip("xmimic.rot")
    from holomotion.src.algo.supermimic import jax_heft

    rng = np.random.default_rng(127)
    tensors = {
        "block.shared_experts.gate_up_proj.weight": (8, 8),
        "block.shared_experts.down_proj.weight": (8, 4),
        "block.router.weight": (1024, 144),
        "block.gate_up_proj": (1024, 8, 8),
        "block.down_proj": (1024, 4, 8),
    }
    p = {
        name: jnp.asarray(rng.normal(0, 0.1, size=shape), jnp.float32)
        for name, shape in tensors.items()
    }
    p["block.router.weight"] = p["block.router.weight"].at[:, 0].set(-9.0)
    p["block.router.weight"] = (
        p["block.router.weight"].at[:2, 0].set(jnp.array([4.0, 3.0]))
    )
    x = jnp.asarray(rng.normal(0, 0.2, size=(32, 1, 8)), jnp.float32)
    reference = jnp.zeros((32, 1, 144), dtype=jnp.float32).at[..., 0].set(1)

    def evaluate(trainable):
        def objective(weights):
            y = jax_heft.ffn(
                weights,
                "block",
                x,
                1024,
                router_x=reference,
                entmax_progress=0.66,
                entmax_k=2,
                trainable_experts=trainable,
            )
            return y.sum(), y

        return jax.jit(jax.value_and_grad(objective, has_aux=True))(p)

    actual = evaluate(True)
    from holomotion.src.algo.supermimic import stage3_experts

    monkeypatch.setattr(stage3_experts, "jax_adaptive_mix", jax_dense)
    expected = evaluate(True)
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(left, right, atol=2e-6, rtol=4e-4)


def test_learned_stage3_gate_preserves_router_and_reaches_shared():
    torch = pytest.importorskip("torch")
    pytest.importorskip("xmimic.rot")
    from holomotion.src.algo.supermimic import jax_heft as h
    from holomotion.src.algo.supermimic.stage3 import (
        add_residual_gate,
        residual_gate_ramp,
        torch_ffn,
        torch_residual_scale,
    )

    rng = np.random.default_rng(241)
    layer = torch.nn.Module()
    layer.router = torch.nn.Linear(144, 1024, bias=False)
    layer.router.requires_grad_(False)
    add_residual_gate(layer)
    layer.shared_experts = torch.nn.Identity()
    layer.mlp_dropout = torch.nn.Identity()
    layer.top_k = 2
    layer._compute_sparse_experts = lambda x, ids, weights: x * 2.0
    x = torch.asarray(rng.normal(size=(3, 1, 8)), dtype=torch.float32)
    reference = torch.zeros(3, 1, 144)
    with torch.no_grad():
        layer.residual_gate.weight[0, 0] = 6
    reference[:, 0, 0] = torch.tensor([-1.0, 0.0, 1.0])
    y, ids, logits = torch_ffn(layer, x, reference, return_routing_debug=True)
    _, other_ids, other_logits = torch_ffn(
        layer, -x, reference, return_routing_debug=True
    )
    scaled = torch_residual_scale(layer.residual_gate, reference)
    torch.testing.assert_close(scaled[:, 0, 0], torch.tensor([0.0, 0.1, 1.0]))
    torch.testing.assert_close(y, x * (1 + 2 * scaled))
    torch.testing.assert_close(y[0], x[0], rtol=0, atol=0)
    assert torch.equal(ids, other_ids)
    torch.testing.assert_close(logits, other_logits, rtol=0, atol=0)
    y.square().sum().backward()
    assert layer.residual_gate.bias.grad.abs().item() > 0
    assert layer.router.weight.grad is None

    assert residual_gate_ramp(0.0, "warmstart") == (1.0, 1.0)
    assert residual_gate_ramp(0.0, "fresh") == (1.0, 0.0)
    assert residual_gate_ramp(1.0, "fresh") == (1.0, 1.0)

    p = {
        "block.shared_experts.gate_up_proj.weight": jnp.zeros((8, 8)),
        "block.shared_experts.down_proj.weight": jnp.zeros((8, 4)),
        "block.router.weight": jnp.asarray(layer.router.weight.detach().numpy()),
        "block.gate_up_proj": jnp.ones((1024, 8, 8)),
        "block.down_proj": jnp.ones((1024, 4, 8)),
        "block.residual_gate.weight": jnp.asarray(layer.residual_gate.weight.detach().numpy()),
        "block.residual_gate.bias": jnp.asarray(layer.residual_gate.bias.detach().numpy()),
    }
    xj = jnp.asarray(x.numpy())
    rj = jnp.asarray(reference.numpy())
    base = h.ffn({k: v for k, v in p.items() if "residual_gate" not in k}, "block", xj, 2, router_x=rj)
    result = h.ffn(p, "block", xj, 2, router_x=rj)
    np.testing.assert_allclose(result, base * scaled.detach().numpy(), atol=1e-6, rtol=1e-6)

    def objective(bias):
        params = dict(p, **{"block.residual_gate.bias": bias})
        return h.ffn(params, "block", xj, 2, router_x=rj).sum()

    assert abs(float(jax.grad(objective)(p["block.residual_gate.bias"])[0])) > 0


@pytest.mark.parametrize("progress", [0.1, 0.75])
def test_frozen_stage3_dispatch_matches_dense_action_and_gradients(progress):
    from holomotion.src.algo.supermimic.stage3_experts import (
        _eligible,
        jax_adaptive_frozen_mix,
    )

    rng = np.random.default_rng(161)
    x = jnp.asarray(rng.normal(size=(11, 1, 8)) * 0.3, jnp.float32)
    first = jnp.asarray(rng.normal(size=(1024, 8, 8)) * 0.1, jnp.float32)
    down = jnp.asarray(rng.normal(size=(1024, 4, 8)) * 0.1, jnp.float32)
    scores = jnp.asarray(rng.normal(size=(11, 1, 1024)) * 1.0, jnp.float32)
    top = np.arange(len(x)) % 4
    scores = scores.at[jnp.arange(len(x)), 0, top].add(3.0)
    downstream = jnp.asarray(rng.normal(size=x.shape), jnp.float32)
    assert bool(_eligible(jax_entmax_route(scores, progress, 2))) == (progress == 0.75)

    def run(mix):
        def objective(input, logits, scale):
            weights = jax_entmax_route(logits, progress, 2)
            output = mix(input, first, down, weights) * scale
            return jnp.sum(output * downstream), output

        return jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2), has_aux=True))(
            x, scores, jnp.asarray(0.125)
        )

    ref, got = run(jax_dense), run(jax_adaptive_frozen_mix)
    for expected, actual in zip(jax.tree.leaves(ref), jax.tree.leaves(got), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-7)

    def objective(projection):
        weights = jax_entmax_route(scores, progress, 2)
        return jax_adaptive_frozen_mix(x, projection, down, weights).sum()

    assert not np.any(np.asarray(jax.grad(objective)(first)))
