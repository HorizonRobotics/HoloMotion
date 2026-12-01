"""Return-target caching preserves values, state and execution ownership."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from holomotion.src.algo.supermimic.jax_learner import JaxNativeLearner  # noqa: E402
from holomotion.src.algo.supermimic.value_bound import jax_lambda_returns  # noqa: E402


@pytest.mark.parametrize("horizon,batch", [(1, 3), (24, 4096)])
@pytest.mark.parametrize("lam", [0.0, 0.95, 1.0])
def test_cached_scan_is_bit_identical(horizon, batch, lam):
    rng = np.random.default_rng(1221)
    r = jnp.asarray(rng.normal(0.1, 0.1, (horizon, batch)).astype("float32"))
    d = jnp.asarray((rng.random((horizon, batch)) < 0.2).astype("float32"))
    v = jnp.asarray(rng.normal(1, 0.5, (horizon + 1, batch)).astype("float32"))
    fn = jax.jit(lambda r, d, v: jax_lambda_returns(r, d, v, 0.99, lam))
    for scale in [0.0, 1.0, -2.0]:
        a = jax_lambda_returns(r * scale, d, v, 0.99, lam)
        b = fn(r * scale, d, v)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_target_call_cache_and_rng(tmp_path):
    learner = JaxNativeLearner.__new__(JaxNativeLearner)
    learner._execution_leases = []
    learner._executables = {}
    learner._compile_records = []
    learner.clock = None
    learner.args = SimpleNamespace(output=tmp_path)
    fn = jax.jit(lambda r, d, v: jax_lambda_returns(r, d, v, 0.99, 0.95))
    r = jnp.ones((24, 3), jnp.float32)
    d = jnp.zeros_like(r)
    v = jnp.ones((25, 3), jnp.float32)
    cpu = torch.get_rng_state().clone()
    gpu = (
        torch.cuda.get_rng_state().clone()
        if torch.cuda.is_available()
        else None
    )
    for i in range(3):
        actual = learner._call("lambda_targets", fn, r * i, d, v)
        expected = jax_lambda_returns(r * i, d, v, 0.99, 0.95)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert len(learner._executables) == 1
    assert len(learner._compile_records) == 1
    assert torch.equal(cpu, torch.get_rng_state())
    if gpu is not None:
        torch.cuda.synchronize()
        assert torch.equal(gpu, torch.cuda.get_rng_state())
    assert all(x.ready() for x in learner._execution_leases)
