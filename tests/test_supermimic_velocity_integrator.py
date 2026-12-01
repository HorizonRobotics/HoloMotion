"""Velocity-level WM integration with unchanged loss scales."""

import numpy as np
import pytest
import torch

from holomotion.src.algo.supermimic.networks import (
    WorldModel,
    integrate_velocity_delta,
)
from holomotion.src.env.reference_tracking.rotations import so3_exp


def state(batch=3, dtype=torch.float64):
    generator = torch.Generator().manual_seed(17)

    def normal(n):
        return torch.randn(batch, n, generator=generator, dtype=dtype)

    return (
        normal(3),
        so3_exp(normal(3) * 0.3),
        normal(3),
        normal(3),
        normal(29),
        normal(29),
    )


def test_matched_initialization_and_unchanged_statistics():
    torch.manual_seed(123)
    baseline = WorldModel(hidden=(16, 16, 16), context_extra=1)
    after_baseline = torch.get_rng_state().clone()
    torch.manual_seed(123)
    candidate = WorldModel(
        hidden=(16, 16, 16),
        context_extra=1,
        prediction_mode="velocity_integrator",
    )
    assert torch.equal(torch.get_rng_state(), after_baseline)
    assert candidate.net[-1].out_features == 35
    assert candidate.out_norm.mean.shape == (70,)
    for key, value in baseline.state_dict().items():
        if not key.startswith("net.9."):
            assert torch.equal(value, candidate.state_dict()[key]), key
    # Thus subsequent same-seed Actor/Critic construction consumes identical
    # RNG.


def test_constant_acceleration_matches_four_semimplicit_substeps():
    dt, n = 0.02, 4
    s = state()
    s = (s[0], s[1], s[2], torch.zeros_like(s[3]), s[4], s[5])
    delta = torch.randn(3, 35, dtype=torch.float64) * 0.1
    delta[:, 3:6] = 0
    pred = integrate_velocity_delta(s, delta, dt, (n + 1) / (2 * n))
    p, rotation, v, w, q, qd = [x.clone() for x in s]
    dv = (rotation @ delta[:, :3, None]).squeeze(-1)
    for _ in range(n):
        v = v + dv / n
        qd = qd + delta[:, 6:] / n
        p = p + v * dt / n
        q = q + qd * dt / n
    torch.testing.assert_close(pred[0], p)
    torch.testing.assert_close(pred[2], v)
    torch.testing.assert_close(pred[4], q)
    torch.testing.assert_close(pred[5], qd)


def test_rotation_is_world_axis_angle_and_full_velocity_delta():
    s = state()
    d = torch.randn(3, 35, dtype=torch.float64) * 0.1
    out = integrate_velocity_delta(s, d, 0.02, 0.625)
    angular_world = s[3] + 0.625 * (s[1] @ d[:, 3:6, None]).squeeze(-1)
    # Independent world-frame exponential equals right multiplication in body
    # frame.
    expected = so3_exp(angular_world * 0.02) @ s[1]
    torch.testing.assert_close(out[1], expected, atol=2e-9, rtol=2e-9)
    torch.testing.assert_close(
        out[3], s[3] + (s[1] @ d[:, 3:6, None]).squeeze(-1)
    )


def test_free_joint_linear_velocity_is_origin_not_com():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        (
            "<mujoco>"
            "<worldbody>"
            '<body pos="1 2 3">'
            "<freejoint/>"
            '<inertial pos=".13 -.07 .09" mass="2" diaginertia=".1 .2 .3"/>'
            '<geom type="sphere" size=".1"/>'
            "</body>"
            "</worldbody>"
            "</mujoco>"
        )
    )
    data = mujoco.MjData(model)
    data.qpos[3:7] = [np.cos(0.4), 0, 0, np.sin(0.4)]
    data.qvel[:] = [0.7, -0.2, 0.5, 0.4, -0.8, 0.9]
    mujoco.mj_forward(model, data)
    origin = data.xpos[1].copy()
    before = data.qpos.copy()
    eps = 1e-7
    mujoco.mj_integratePos(model, data.qpos, data.qvel, eps)
    mujoco.mj_forward(model, data)
    finite_difference = (data.xpos[1] - origin) / eps
    np.testing.assert_allclose(finite_difference, data.qvel[:3], atol=2e-8)
    data.qpos[:] = before
    mujoco.mj_forward(model, data)
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_BODY, 1, velocity, 0
    )
    # mj_objectVelocity gives the body's COM velocity; shifted back matches
    # origin.
    r = data.xipos[1] - data.xpos[1]
    np.testing.assert_allclose(
        velocity[3:] - np.cross(velocity[:3], r), data.qvel[:3], atol=1e-12
    )


def test_torch_jax_one_step_multistep_and_delta_jacobian():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from holomotion.src.algo.supermimic import jax_heft as h

    s = state()
    d = torch.randn(3, 35, dtype=torch.float64) * 0.1
    sj = tuple(jnp.asarray(x.numpy()) for x in s)
    dj = jnp.asarray(d.numpy())
    for _ in range(24):
        s = integrate_velocity_delta(s, d, 0.02, 0.625)
        sj = h.integrate_velocity_delta(sj, dj, 0.02, 0.625)
    for a, b in zip(s, sj, strict=True):
        np.testing.assert_allclose(
            a.numpy(), np.asarray(b), atol=2e-8, rtol=2e-8
        )
    s0 = state(batch=1)
    one = d[0].clone().requires_grad_()

    def tf(x):
        return torch.cat(
            [
                y.reshape(-1)
                for y in integrate_velocity_delta(s0, x[None], 0.02, 0.625)
            ]
        )

    def jf(x):
        return jnp.concatenate(
            [
                y.reshape(-1)
                for y in h.integrate_velocity_delta(
                    tuple(jnp.asarray(v.numpy()) for v in s0),
                    x[None],
                    0.02,
                    0.625,
                )
            ]
        )

    jt = torch.autograd.functional.jacobian(tf, one).numpy()
    jj = np.asarray(jax.jacfwd(jf)(jnp.asarray(one.detach().numpy())))
    np.testing.assert_allclose(jt, jj, atol=1e-7, rtol=1e-6)
    assert torch.autograd.gradcheck(tf, (one,), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("activation", ["silu", "gelu"])
def test_small_world_model_torch_jax_forward_and_input_gradients(activation):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from holomotion.src.algo.supermimic import jax_heft as h

    h.set_compute_dtype(None)
    torch.manual_seed(23)
    wm = WorldModel(
        hidden=(16, 16, 16),
        context_extra=1,
        prediction_mode="velocity_integrator",
        activation=activation,
    )
    torch.nn.init.normal_(wm.net[-1].weight, std=0.02)
    wm.out_norm.mean.copy_(torch.randn(70) * 0.01)
    wm.out_norm.var.copy_(torch.rand(70) + 0.2)
    s = state(dtype=torch.float32)
    a = torch.randn(3, 29, requires_grad=True)
    xi = torch.randn(3, 34)
    p = {n: jnp.asarray(v.detach().numpy()) for n, v in wm.named_parameters()}
    b = {n: jnp.asarray(v.detach().numpy()) for n, v in wm.named_buffers()}
    st = wm.step(s, a, xi)
    js = tuple(jnp.asarray(v.numpy()) for v in s)

    def jf(action):
        out = h.wm_step(
            p,
            b,
            js,
            action,
            jnp.asarray(xi.numpy()),
            prediction_mode="velocity_integrator",
        activation=activation,
        )
        return sum(jnp.sum(v**2) for v in out)

    sj = h.wm_step(
        p,
        b,
        js,
        jnp.asarray(a.detach().numpy()),
        jnp.asarray(xi.numpy()),
        prediction_mode="velocity_integrator",
        activation=activation,
    )
    for x, y in zip(st, sj, strict=True):
        np.testing.assert_allclose(
            x.detach().numpy(), np.asarray(y), atol=4e-6, rtol=4e-6
        )
    gt = torch.autograd.grad(sum(v.square().sum() for v in st), a)[0]
    gj = jax.grad(jf)(jnp.asarray(a.detach().numpy()))
    np.testing.assert_allclose(
        gt.numpy(), np.asarray(gj), atol=2e-6, rtol=3e-4
    )


@pytest.mark.parametrize(
    "dt,steps",
    [
        (float("nan"), 4),
        (float("inf"), 4),
        (0, 4),
        (0.02, 0),
        (0.02, 2.5),
        (0.02, True),
    ],
)
def test_reject_invalid_timing(dt, steps):
    with pytest.raises(ValueError):
        WorldModel(
            hidden=(8, 8, 8),
            prediction_mode="velocity_integrator",
            control_dt=dt,
            control_substeps=steps,
        )


def test_checkpoint_preserves_prediction_mode_and_seventy_statistics(tmp_path):
    from dataclasses import asdict

    from holomotion.src.algo.supermimic.config import SuperMimicConfig

    config = SuperMimicConfig(
        tmp_path / "manifest",
        tmp_path / "robot",
        tmp_path / "output",
        wm_prediction="velocity_integrator",
    )
    model = WorldModel(hidden=(8, 8, 8), prediction_mode=config.wm_prediction)
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": asdict(config), "world": model.state_dict()}, path)
    loaded = torch.load(path, weights_only=False)
    recovered = SuperMimicConfig(**loaded["config"])
    restored = WorldModel(
        hidden=(8, 8, 8), prediction_mode=recovered.wm_prediction
    )
    restored.load_state_dict(loaded["world"], strict=True)
    assert restored.net[-1].weight.shape == (35, 8)
    assert restored.out_norm.mean.numel() == 70


@pytest.mark.parametrize("activation", ["silu", "gelu"])
def test_deferred_world_gradient_matches_direct_gradient(activation):
    jax = pytest.importorskip("jax")
    from types import SimpleNamespace

    import jax.numpy as jnp

    from holomotion.src.algo.supermimic import jax_heft as h
    from holomotion.src.algo.supermimic.jax_learner import JaxNativeLearner
    from holomotion.src.env.reference_tracking.mdp import flatten_state

    h.set_compute_dtype(None)
    torch.manual_seed(96)
    wm = WorldModel(
        hidden=(8, 8, 8),
        context_extra=1,
        prediction_mode="velocity_integrator",
        activation=activation,
    )
    torch.nn.init.normal_(wm.net[-1].weight, std=0.02)
    learner = JaxNativeLearner.__new__(JaxNativeLearner)
    learner.wm = wm
    learner.args = SimpleNamespace(wm_window=8, wm_loss_reduction="mean")
    learner.ERR_FLOOR = torch.full((70,), 0.1)
    s = state(batch=2, dtype=torch.float32)
    flat = flatten_state(s)
    context = torch.zeros(2, 8, 34)
    context[:, :, 0] = 0.75
    data = {
        "s": flat[:, None].expand(-1, 8, -1).clone(),
        "s1": flat[:, None].expand(-1, 8, -1).clone(),
        "a": torch.randn(2, 8, 29) * 0.05,
        "xi": context,
        "mask": torch.ones(2, 8),
    }
    w = {k: jnp.asarray(v.numpy()) for k, v in data.items()}
    p = {n: jnp.asarray(v.detach().numpy()) for n, v in wm.named_parameters()}
    b = {n: jnp.asarray(v.detach().numpy()) for n, v in wm.named_buffers()}
    expected = jax.value_and_grad(learner._jax_world_loss, has_aux=True)(
        p, b, w
    )
    actual = learner._jax_deferred_world_grad(p, b, w)
    for x, y in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        assert np.isfinite(np.asarray(y)).all()
        np.testing.assert_allclose(
            np.asarray(x), np.asarray(y), atol=2e-5, rtol=2e-4
        )
