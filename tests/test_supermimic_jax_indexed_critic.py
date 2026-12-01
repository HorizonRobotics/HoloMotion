"""Indexed critic gradients preserve the separately gathered logical batch."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("xmimic")

from holomotion.src.algo.supermimic import jax_heft as h  # noqa: E402
from holomotion.src.algo.supermimic.critic_transformer import (  # noqa: E402
    DenseTransformerCritic,
)
from holomotion.src.algo.supermimic.jax_bridge import (  # noqa: E402
    buffers,
    parameters,
    to_jax,
)
from holomotion.src.algo.supermimic.jax_learner import (  # noqa: E402
    JaxNativeLearner,
)


@pytest.mark.parametrize("dtype", [None, jnp.bfloat16])
@pytest.mark.parametrize("repeated", [False, True])
def test_indexed_critic_loss_and_gradients_match(dtype, repeated, monkeypatch):
    monkeypatch.setattr(h, "COMPUTE_DTYPE", dtype)
    device = "cuda" if jax.default_backend() == "gpu" else "cpu"
    torch.manual_seed(1803)
    model = DenseTransformerCritic(16, 12).to(device)
    learner = JaxNativeLearner.__new__(JaxNativeLearner)
    learner.critic = SimpleNamespace(feature_dims=(16, 12))
    x = to_jax(torch.randn(64, 28, device=device) * 0.1)
    y = to_jax(torch.randn(64, device=device) * 0.1)
    ids = torch.randperm(64, device=device)[:32]
    if repeated:
        ids[16:] = ids[:16].clone()
    ids = to_jax(ids)
    p, b = parameters(model), buffers(model)
    plain = jax.jit(jax.value_and_grad(learner._jax_critic_loss))
    indexed = jax.jit(jax.value_and_grad(learner._jax_indexed_critic_loss))
    actual = indexed(p, b, x, y, ids)
    expected = plain(p, b, x[ids], y[ids])
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, e in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_array_equal(jax.device_get(a), jax.device_get(e))
