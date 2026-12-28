"""Physical invariants of the official GenCoord output and loss contract."""

from holomotion.src.algo.mbrl.world_model.losses import world_model_sequence_loss
from holomotion.src.algo.mbrl.world_model.normalization import fit_world_model_normalizers
import math

import pytest
import torch

from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig
from holomotion.src.core.math.quaternion_wxyz import (
    quat_exp,
    quat_rotate,
)
from holomotion.src.models.world_model.gencoord_dynamics import integrate
from holomotion.src.algo.mbrl.world_model.losses import scaled_gencoord_state_error as scaled_state_error
from holomotion.src.algo.mbrl.runner import build_world_model_config


def state(batch=3, dtype=torch.float64):
    value = torch.randn(batch, 71, dtype=dtype) * .1
    value[:, 3:7] = quat_exp(torch.randn(batch, 3, dtype=dtype) * .3)
    return value


def model():
    return DifferentiableWorldModel(WorldModelConfig(
        context_dim=33, reference_semantics=True, hidden_dims=(16, 16),
        prediction_mode="official_gencoord", simulation_decimation=4)).double()


def test_zero_acceleration_keeps_velocity_and_advances_pose():
    s = state()
    s[:, 10:13] = 0
    result = integrate(s, torch.zeros(3, 35, dtype=s.dtype), dt=.02, decimation=4)
    torch.testing.assert_close(result[:, :3], s[:, :3] + s[:, 7:10] * .02)
    torch.testing.assert_close(result[:, 3:13], s[:, 3:13])
    torch.testing.assert_close(result[:, 13:42], s[:, 13:42] + s[:, 42:71] * .02)
    torch.testing.assert_close(result[:, 42:71], s[:, 42:71])


@pytest.mark.parametrize("decimation", [1, 4, 8])
def test_acceleration_respects_simulator_substep_composition(decimation):
    s = state()
    s[:, 10:13] = 0
    prediction = torch.randn(3, 35, dtype=s.dtype) * .2
    prediction[:, 3:6] = 0
    result = integrate(s, prediction, dt=.02, decimation=decimation)
    coeff = (decimation + 1) / (2 * decimation)
    world_dv = quat_rotate(s[:, 3:7], prediction[:, :3])
    torch.testing.assert_close(result[:, 7:10], s[:, 7:10] + world_dv)
    torch.testing.assert_close(result[:, :3],
                               s[:, :3] + (s[:, 7:10] + coeff * world_dv) * .02)
    torch.testing.assert_close(result[:, 13:42],
                               s[:, 13:42] + (s[:, 42:71] + coeff * prediction[:, 6:]) * .02)
    torch.testing.assert_close(result[:, 42:71], s[:, 42:71] + prediction[:, 6:])


def test_loss_has_fixed_physical_scales_and_no_root_velocity_penalty():
    s = state(1)
    target = s.clone()
    target[:, 0] += .01
    target[:, 13] += .1
    target[:, 42] += 3.14
    target[:, 7:13] += 100
    error = scaled_state_error(s, target)
    assert error.shape == (1, 70)
    torch.testing.assert_close(error.square().mean(), s.new_tensor(3 / 70))
    signed = target.clone()
    signed[:, 3:7] *= -1
    torch.testing.assert_close(error, scaled_state_error(s, signed))
    rotated = s.clone()
    rotated[:, 3:7] = torch.tensor([math.cos(.1), 0, 0, math.sin(.1)], dtype=s.dtype)
    identity = rotated.clone()
    identity[:, 3:7] = torch.tensor([1., 0., 0., 0.], dtype=s.dtype)
    expected = 2 * (1 - math.cos(.2)) / .02**2 / 70
    torch.testing.assert_close(scaled_state_error(rotated, identity).square().mean(),
                               s.new_tensor(expected))


@pytest.mark.parametrize("steps", [1, 4])
def test_loss_averages_time_and_excludes_post_reset_nan(steps):
    m = model()
    states = torch.zeros(2, steps + 1, 71, dtype=torch.float64)
    states[..., 3] = 1
    states[:, 1:, 0] = .01
    terminated = torch.zeros(2, steps, dtype=torch.bool)
    terminated[1, 0] = True
    states[1, 2:] = float("nan")
    values = world_model_sequence_loss(m,states, torch.zeros(2, steps, 29, dtype=states.dtype),
                             torch.zeros(2, 2, 29, dtype=states.dtype),
                             contexts=torch.zeros(2, steps, 33, dtype=states.dtype),
                             terminated=terminated, predictor=lambda s, *args: s)
    torch.testing.assert_close(values["loss"], states.new_tensor(1 / 70))
    assert values["valid_transitions"] == steps + 1


def test_output_is_physical_and_input_normalization_does_not_fit_output():
    m = model()
    assert m.residual_dim == m.dynamics[-1].out_features == 35
    s = state(8)
    action = torch.randn(8, 29, dtype=s.dtype)
    history = torch.zeros(8, 2, 29, dtype=s.dtype)
    context = torch.zeros(8, 33, dtype=s.dtype)
    prediction = torch.randn(35, dtype=s.dtype) * .1
    with torch.no_grad():
        m.dynamics[-1].bias.copy_(prediction)
        m.delta_mean.fill_(17)
        m.delta_scale.fill_(9)
    fit_world_model_normalizers(m,s, action, s, history, context)
    assert m.normalizer_count == 8
    assert (m.delta_mean == 17).all() and (m.delta_scale == 9).all()
    torch.testing.assert_close(m(s, action, history, context),
                               integrate(s, prediction.expand(8, -1), dt=.02, decimation=4))
    fit_world_model_normalizers(m,s, action, s, history, context)
    assert m.normalizer_count == 16


def test_full_imagined_horizon_has_finite_action_gradients():
    torch.manual_seed(4)
    m = model()
    with torch.no_grad():
        m.dynamics[-1].weight.normal_(std=.01)
    m.requires_grad_(False)
    s = state(2)
    history = torch.zeros(2, 2, 29, dtype=s.dtype)
    context = torch.zeros(2, 33, dtype=s.dtype)
    actions = (torch.randn(2, 32, 29, dtype=s.dtype) * .1).requires_grad_()
    for k in range(32):
        s = m(s, actions[:, k], history, context)
        history = m.advance_history(history, actions[:, k])
    s.square().mean().backward()
    assert torch.isfinite(s).all() and torch.isfinite(actions.grad).all()
    assert actions.grad.norm() > 0


def test_native_requires_actual_simulation_decimation_and_honors_legacy_profile():
    spec = dict(wm_reference_semantics=True, wm_prediction_mode="official_gencoord")
    with pytest.raises(ValueError, match="actual native"):
        build_world_model_config(spec)
    config = build_world_model_config(spec, simulation_decimation=4)
    assert config.prediction_mode == "official_gencoord" and config.simulation_decimation == 4
    old = build_world_model_config(dict(wm_prediction_mode='state_residual', wm_reference_semantics=True), simulation_decimation=4)
    assert old.prediction_mode == "state_residual" and old.simulation_decimation == 1
    with pytest.raises(ValueError, match="prediction_mode"):
        WorldModelConfig(prediction_mode="typo")
