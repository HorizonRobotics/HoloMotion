"""Execution choices belong to each world model, never to the process."""
from holomotion.src.algo.mbrl.world_model.losses import heading_state_error
from copy import deepcopy
import pytest
import torch
from holomotion.src.algo.mbrl.runtime.rotation_execution import configure_rotation_execution
from holomotion.src.models.world_model.rotation_ops import mm3
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig
from holomotion.src.core.math.quaternion_wxyz import quat_exp
from holomotion.src.models.world_model import heading_so3_dynamics as rotations


def test_two_world_models_keep_independent_rotation_modes(monkeypatch):
    torch.manual_seed(72)
    model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(32,), reference_semantics=True, context_dim=33))
    other = deepcopy(model)
    keys = set(model.state_dict())
    configure_rotation_execution(model, True, compile_backend="eager")
    configure_rotation_execution(other, False, compile_backend="eager")
    assert model._rotation_execution.enabled and model._rotation_elementwise
    assert not other._rotation_execution.enabled and not other._rotation_elementwise
    assert set(model.state_dict()) == keys
    observed = []
    original = rotations.invariant_features
    def track(state, *, elementwise=False):
        observed.append(elementwise)
        return original(state, elementwise=elementwise)
    monkeypatch.setattr(rotations, "invariant_features", track)
    state = torch.zeros(2, 71)
    state[:, 3] = 1
    action, history, context = torch.zeros(2, 29), torch.zeros(2, 2, 29), torch.zeros(2, 33)
    model.features(state, action, history, context)
    other.features(state, action, history, context)
    assert observed == [True, False]
    configure_rotation_execution(other, True, compile_backend="eager")
    configure_rotation_execution(model, False, compile_backend="eager")
    assert other._rotation_elementwise and not model._rotation_elementwise


@pytest.mark.parametrize("operation", ["invariant_features", "targets", "integrate", "state_error"])
def test_rotation_modes_preserve_values_and_gradients(operation):
    torch.manual_seed(119)
    state = torch.randn(8, 71, dtype=torch.float64) * .1
    state[:, 3:7] = quat_exp(torch.randn(8, 3, dtype=torch.float64) * .3)
    next_state = state + torch.randn_like(state) * .01
    next_state[:, 3:7] = quat_exp(torch.randn(8, 3, dtype=torch.float64) * .3)
    extra = torch.randn(8, 70, dtype=torch.float64) * .01 if operation == "integrate" else next_state
    results = []
    for enabled in [False, True]:
        value = state.clone().requires_grad_()
        fn = heading_state_error if operation == "state_error" else getattr(rotations, operation)
        output = fn(value, elementwise=enabled) if operation == "invariant_features" else fn(value, extra, elementwise=enabled)
        gradient, = torch.autograd.grad(output.square().sum(), value)
        results.append((output, gradient))
    for expected, actual in zip(*results):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
