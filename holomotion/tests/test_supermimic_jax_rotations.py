"""Rotation-log boundary parity with the pinned native Torch baseline."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("xmimic.rot")

from holomotion.src.algo.supermimic import jax_heft as h  # noqa: E402
from holomotion.src.algo.supermimic.jax_learner import (  # noqa: E402
    JaxNativeLearner,
    buffers,
    parameters,
    to_jax,
)
from holomotion.src.algo.supermimic.jax_rotations import (  # noqa: E402
    so3_log,
)
from holomotion.src.algo.supermimic.networks import WorldModel  # noqa: E402
from holomotion.src.env.reference_tracking.rotations import (  # noqa: E402
    so3_exp as torch_so3_exp,
    so3_log as torch_so3_log,
)


@pytest.mark.parametrize(
    "angle", [0.0, 1e-12, 1e-9, 1e-7, 1e-6, 2e-6, 1e-4, 0.1, 3.13]
)
def test_rotation_log_value_and_jacobian_match_torch(angle):
    axis = torch.tensor([0.3, -0.4, 0.8660254])
    rotation = torch_so3_exp(axis * angle).requires_grad_()
    expected = torch_so3_log(rotation)
    expected_jacobian = torch.autograd.functional.jacobian(
        torch_so3_log, rotation, vectorize=True
    )
    value = jnp.array(rotation.detach().numpy())
    actual = jax.jit(so3_log)(value)
    jacobian = jax.jit(jax.jacrev(so3_log))(value)
    assert np.isfinite(jacobian).all()
    assert torch.isfinite(expected_jacobian).all()
    np.testing.assert_allclose(
        actual, expected.detach().numpy(), atol=2e-6, rtol=2e-5
    )
    np.testing.assert_allclose(
        jacobian, expected_jacobian.numpy(), atol=2e-6, rtol=2e-5
    )


@pytest.mark.parametrize("deferred", [False, True])
def test_perfect_world_prediction_has_zero_finite_gradients(deferred):
    h.set_compute_dtype(None)
    learner = JaxNativeLearner.__new__(JaxNativeLearner)
    learner.args = SimpleNamespace(wm_window=3, wm_loss_reduction="mean")
    learner.wm = WorldModel(hidden=(32, 32, 32), context_extra=1)
    learner.ERR_FLOOR = torch.full((70,), 0.1)
    state = torch.zeros(2, 4, 71)
    state[..., 3] = 1.0
    windows = dict(
        s=state[:, :3],
        s1=state[:, 1:],
        a=torch.zeros(2, 3, 29),
        xi=torch.zeros(2, 3, 34),
        mask=torch.ones(2, 3),
    )
    expected, _ = learner._world_loss(
        windows["s"],
        windows["a"],
        windows["xi"],
        windows["s1"],
        windows["mask"],
    )
    expected.backward()
    fn = (
        learner._jax_deferred_world_grad
        if deferred
        else jax.value_and_grad(learner._jax_world_loss, has_aux=True)
    )
    (actual, _), gradient = jax.jit(fn)(
        parameters(learner.wm),
        buffers(learner.wm),
        jax.tree.map(to_jax, windows),
    )
    assert float(expected.detach()) == 0.0
    assert float(actual) == 0.0
    for name, parameter in learner.wm.named_parameters():
        assert torch.isfinite(parameter.grad).all()
        assert np.isfinite(gradient[name]).all()
        np.testing.assert_array_equal(gradient[name], parameter.grad.numpy())
