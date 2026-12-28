from copy import deepcopy
import pytest
import torch
from holomotion.src.algo.mbrl.runtime import rotation_execution as execution
from holomotion.src.models.world_model import rotation_ops
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig
from holomotion.src.algo.mbrl.world_model.training import _sequence_loss


@pytest.fixture(autouse=True)
def reset_execution():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('operation', ['mm3', 'mv3'])
def test_small_rotations_preserve_output_and_gradients(operation):
    torch.manual_seed(801)
    a = torch.randn(13, 3, 3, requires_grad=True)
    b = torch.randn((13, 3, 3) if operation == 'mm3' else (13, 3), requires_grad=True)
    results = []
    for enabled in (False, True):
        value = getattr(rotation_ops, operation)(a, b, elementwise=enabled)
        results.append((value, torch.autograd.grad(value.square().sum(), (a, b))))
    torch.testing.assert_close(results[1][0], results[0][0])
    for actual, expected in zip(results[1][1], results[0][1]):
        torch.testing.assert_close(actual, expected)


def world_model_and_batch():
    torch.manual_seed(802)
    model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16, 16),
        reference_semantics=True, context_dim=33, prediction_mode='official_gencoord',
        action_history_steps=0, simulation_decimation=4))
    torch.nn.init.normal_(model.dynamics[-1].weight, std=.002)
    states = torch.randn(4, 5, 71) * .01
    states[..., 2] += .8
    states[..., 3] += 1
    states[..., 3:7] = torch.nn.functional.normalize(states[..., 3:7], dim=-1)
    context = torch.zeros(4, 4, 33)
    context[..., 0] = .75
    valid = torch.ones(4, 4, dtype=torch.bool)
    terminated = torch.zeros_like(valid)
    truncated = torch.zeros_like(valid)
    terminated[1, 1] = True
    valid[2, 3] = False
    truncated[3, 2] = True
    return model, dict(states=states, actions=torch.randn(4, 4, 29) * .01,
        initial_history=torch.empty(4, 0, 29), contexts=context, valid=valid,
        terminated=terminated, truncated=truncated)


def test_compiled_wrapper_preserves_official_fitting_gradients_rng_and_checkpoint():
    model, batch = world_model_and_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002)
    before = deepcopy(model.state_dict())
    optimizer_before = deepcopy(optimizer.state_dict())
    rng = torch.random.get_rng_state().clone()
    execution.configure_rotation_execution(model, compile_backend='eager')
    proof = execution.verify_world_model_fit(model, batch, _sequence_loss)
    assert proof['passed'] and proof['optimizer_steps'] == 0
    assert model._rotation_execution.enabled
    assert model.state_dict().keys() == before.keys()
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    assert optimizer.state_dict() == optimizer_before
    assert all(p.grad is None for p in model.parameters())
    torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)


def test_execution_can_be_disabled_without_changing_world_model_parameters():
    model, batch = world_model_and_batch()
    expected = _sequence_loss(model, batch)['loss']
    execution.configure_rotation_execution(model, compile_backend='eager')
    execution.configure_rotation_execution(model, False)
    actual = _sequence_loss(model, batch)['loss']
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not model._rotation_elementwise
