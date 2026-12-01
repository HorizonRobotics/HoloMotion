"""Official normalized-max survival without changing native failure rules."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from holomotion.src.env.reference_tracking.mdp import MDP, RewardCfg


def heads(mode="normalized_max", height=True, tilt=True):
    mdp = MDP.__new__(MDP)
    mdp.cfg = RewardCfg(
        term_height=0.4,
        term_tilt=0.8,
        terminate_height=height,
        terminate_tilt=tilt,
        soft_termination_mode=mode,
    )
    mdp.motion = SimpleNamespace(
        root_p=torch.zeros(5, 3),
        root_R=torch.eye(3).repeat(5, 1, 1),
    )
    p = torch.zeros(5, 3)
    p[:, 2] = torch.tensor([0, 0.2, 0.4, 0.6, 0.4])
    r = torch.eye(3).repeat(5, 1, 1)
    r[:, 2, 2] = 1 - torch.tensor([0, 0.7, 0.8, 0.1, 1.0])
    return mdp, p, r, torch.arange(5)


@pytest.mark.parametrize(
    "height,tilt", [(True, True), (True, False), (False, True), (False, False)]
)
def test_product_default_is_unchanged(height, tilt):
    m, p, r, f = heads("product", height, tilt)
    a = (
        1 - torch.sigmoid((p[:, 2].abs() - 0.4) / 0.02)
        if height
        else torch.ones(5)
    )
    b = (
        1 - torch.sigmoid(((1 - r[:, 2, 2]).abs() - 0.8) / 0.04)
        if tilt
        else torch.ones(5)
    )
    assert torch.equal(m.soft_termination((p, r), f), 1 - a * b)
    assert RewardCfg().soft_termination_mode == "product"


def test_normalized_boundary_and_native_failure_unchanged():
    m, p, r, f = heads()
    actual = m.soft_termination((p, r), f)
    assert actual[2].item() == 0.5
    old = heads("product")[0]
    assert old.soft_termination((p, r), f)[2].item() == 0.75
    assert torch.equal(m.termination((p, r), f), old.termination((p, r), f))
    assert torch.equal(
        m.termination((p, r), f),
        torch.tensor([False, False, False, True, True]),
    )


@pytest.mark.parametrize(
    "height,tilt", [(True, True), (True, False), (False, True), (False, False)]
)
def test_jax_torch_value_gradient_parity(height, tilt):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("xmimic.rot")
    from holomotion.src.algo.supermimic.jax_task import soft_termination

    m, p, r, f = heads(height=height, tilt=tilt)
    p.requires_grad_()
    r.requires_grad_()
    actual = m.soft_termination((p, r), f)
    jm = {
        "root_p": jnp.asarray(m.motion.root_p.numpy()),
        "root_R": jnp.asarray(m.motion.root_R.numpy()),
    }

    def objective(p, r):
        result = soft_termination(jm, m.cfg, (p, r), jnp.arange(5))
        return result.sum(), result

    (_, result), gradients = jax.jit(
        jax.value_and_grad(objective, (0, 1), has_aux=True)
    )(jnp.asarray(p.detach().numpy()), jnp.asarray(r.detach().numpy()))
    np.testing.assert_allclose(
        result, actual.detach().numpy(), atol=2e-7, rtol=2e-6
    )
    if height or tilt:
        actual.sum().backward()
        for value, variable in zip(gradients, (p, r), strict=True):
            expected = (
                variable.grad
                if variable.grad is not None
                else torch.zeros_like(variable)
            )
            assert torch.isfinite(expected).all()
            np.testing.assert_allclose(
                value, expected.numpy(), atol=2e-6, rtol=2e-6
            )
    else:
        assert torch.equal(actual, torch.zeros(5))
        assert all(
            np.isfinite(value).all() and np.equal(value, 0).all()
            for value in gradients
        )


def test_cli_option_and_rejected_config():
    from holomotion.scripts.training.holomotion_1_5_runner import build_parser
    from holomotion.src.algo.supermimic.config import SuperMimicConfig

    parser = build_parser()
    flags = [
        "--manifest",
        "m.json",
        "--robot-urdf",
        "r.urdf",
        "--output",
        "out",
    ]
    assert parser.parse_args(flags).soft_termination_mode == "product"
    assert (
        parser.parse_args(
            flags + ["--soft-termination-mode", "normalized_max"]
        ).soft_termination_mode
        == "normalized_max"
    )
    with pytest.raises(ValueError, match="Unknown soft_termination_mode"):
        SuperMimicConfig.from_mapping(
            dict(
                manifest="m.json",
                robot_urdf="r.urdf",
                output="out",
                soft_termination_mode="invalid",
            )
        )
