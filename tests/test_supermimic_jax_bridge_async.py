"""Ownership and stream ordering checks for the host-barrier-free bridge."""

import gc
import importlib

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
bridge = importlib.import_module("holomotion.src.algo.supermimic.jax_bridge")


def test_packed_snapshots_preserve_odd_noncontiguous_and_mixed_parameters():
    model = torch.nn.Module()
    model.register_parameter(
        "odd", torch.nn.Parameter(torch.arange(15.0).reshape(3, 5).t())
    )
    model.register_parameter(
        "scalar", torch.nn.Parameter(torch.tensor(3.0, dtype=torch.float64))
    )
    model.register_parameter("empty", torch.nn.Parameter(torch.empty(0)))
    snapshot = bridge.parameters(model)
    before = {
        k: p.detach().numpy().copy() for k, p in model.named_parameters()
    }
    with torch.no_grad():
        for p in model.parameters():
            p.add_(17)
    del model
    gc.collect()
    for name, x in snapshot.items():
        np.testing.assert_array_equal(np.asarray(x), before[name])


def test_gradient_storage_reused_and_invalidated_for_parameter_changes():
    m = torch.nn.Linear(3, 2)
    g = {k: jnp.ones(p.shape) for k, p in m.named_parameters()}
    bridge.attach_owned_gradients(m, g)
    first = m.weight.grad.data_ptr()
    m.zero_grad(set_to_none=True)
    bridge.attach_owned_gradients(m, g)
    assert m.weight.grad.data_ptr() == first
    m.weight = torch.nn.Parameter(m.weight.detach().clone())
    m.zero_grad(set_to_none=True)
    bridge.attach_owned_gradients(m, g)
    assert m.weight.grad.data_ptr() != first
    assert all(
        p.grad.data_ptr() != bridge.to_torch(g[k]).data_ptr()
        for k, p in m.named_parameters()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_nondefault_stream_snapshot_and_release_after_model_deletion():
    if jax.default_backend() != "gpu":
        pytest.skip("JAX GPU required")
    stream = torch.cuda.Stream()
    for _ in range(32):
        with torch.cuda.stream(stream):
            m = torch.nn.Linear(127, 65, device="cuda")
            with torch.no_grad():
                m.weight.fill_(0.125)
                m.bias.fill_(0.25)
            p = bridge.parameters(m)
            with torch.no_grad():
                m.weight.fill_(17)
                m.bias.fill_(18)
        del m
        gc.collect()
        np.testing.assert_array_equal(
            np.asarray(p["weight"]), np.full((65, 127), 0.125, np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(p["bias"]), np.full((65,), 0.25, np.float32)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_async_gradient_producer_retained_when_caller_and_model_release_it():
    if jax.default_backend() != "gpu":
        pytest.skip("JAX GPU required")
    evaluate = jax.jit(
        lambda x: {
            "weight": jnp.sin(
                jnp.matmul(x, x.T, precision=jax.lax.Precision.HIGHEST)
            ),
            "bias": jnp.ones((64,)),
        }
    )
    held = []
    for i in range(64):
        m = torch.nn.Linear(64, 64, device="cuda")
        g = evaluate(jnp.full((64, 64), 0.001 * (i + 1)))
        bridge.attach_owned_gradients(m, g)
        held.append((m.weight.grad, m.bias.grad, i))
        del g, m
    gc.collect()
    torch.cuda.synchronize()
    bridge._reap_transfers()
    assert not bridge._pending_transfers
    for weight, bias, i in held:
        expected = np.sin(np.float32(64) * np.float32(0.001 * (i + 1)) ** 2)
        np.testing.assert_allclose(
            weight.cpu().numpy(), expected, rtol=5e-5, atol=2e-6
        )
        torch.testing.assert_close(bias, torch.ones_like(bias))
