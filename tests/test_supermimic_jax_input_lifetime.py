"""Keep temporary Torch inputs alive through asynchronous dispatch."""

from contextlib import nullcontext

import pytest
import torch

jax = pytest.importorskip("jax")
pytest.importorskip("xmimic")
jnp = pytest.importorskip("jax.numpy")

from holomotion.src.algo.supermimic.jax_bridge import (  # noqa: E402
    attach_owned_gradients,
    parameters,
)
from holomotion.src.algo.supermimic.jax_learner import (  # noqa: E402
    JaxNativeLearner,
)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA DLPack lifetime"
)
@pytest.mark.parametrize("nondefault_stream", (False, True))
def test_temporary_inputs_survive_allocator_pressure(
    tmp_path, nondefault_stream
):
    if jax.default_backend() != "gpu":
        pytest.skip("JAX GPU required")
    context = (
        torch.cuda.stream(torch.cuda.Stream())
        if nondefault_stream
        else nullcontext()
    )
    with context:
        from types import SimpleNamespace

        learner = JaxNativeLearner.__new__(JaxNativeLearner)
        learner._execution_leases = []
        learner._executables = {}
        learner._compile_records = []
        learner.clock = None
        learner.args = SimpleNamespace(output=tmp_path)
        model = torch.nn.Linear(512, 512, bias=False, device="cuda")
        with torch.no_grad():
            model.weight.fill_(0.25)

        def loss(p):
            x = p["weight"]
            x = jax.lax.fori_loop(
                0, 16, lambda i, value: jnp.sin(value) + 0.01, x
            )
            return jnp.square(x).sum()

        fn = jax.jit(jax.value_and_grad(loss))
        retained = parameters(model)
        _, expected = fn(retained)
        expected = torch.utils.dlpack.from_dlpack(expected["weight"]).clone()
        for _ in range(32):
            # The caller retains no argument tree after _call returns.
            _, gradient = learner._call(
                "temporary_inputs", fn, parameters(model)
            )
            pressure = [
                torch.empty_like(model.weight).fill_(float("nan"))
                for _ in range(4)
            ]
            attach_owned_gradients(model, gradient)
            torch.testing.assert_close(
                model.weight.grad, expected, rtol=0, atol=0
            )
            del pressure
        for lease in learner._execution_leases:
            jax.block_until_ready(lease.outputs)
        learner._call("temporary_inputs", fn, parameters(model))
        assert len(learner._execution_leases) == 1


def test_execution_lease_waits_for_every_device_event():
    from holomotion.src.algo.supermimic.jax_bridge import ExecutionLease

    class Event:
        completed = False

        def query(self):
            return self.completed

    first, second = Event(), Event()
    lease = ExecutionLease((), object())
    lease.events = (first, second)
    first.completed = True
    assert not lease.ready()
    second.completed = True
    assert lease.ready()


def test_partial_execution_lease_uses_all_array_readiness():
    from holomotion.src.algo.supermimic.jax_bridge import ExecutionLease

    class Pending:
        completed = False

        def is_ready(self):
            return self.completed

    first, second = Pending(), Pending()
    lease = ExecutionLease((), object())
    lease.arrays = (first, second)
    first.completed = True
    assert not lease.ready()
    second.completed = True
    assert lease.ready()
