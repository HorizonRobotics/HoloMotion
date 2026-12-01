import pytest
import torch

from holomotion.src.env.reference_tracking.reset_velocity_guard import (
    ResetVelocityGuard,
)


def state(v, w, qd):
    n = len(v)
    return (
        torch.zeros(n, 3),
        torch.eye(3).expand(n, 3, 3).clone(),
        v.clone(),
        w.clone(),
        torch.zeros(n, 29),
        qd.clone(),
    )


def test_velocity_limits_preserve_normal_and_bound_extreme_reference_state():
    g = ResetVelocityGuard("cpu")
    v = torch.tensor([[1.0, 2.0, 0.0], [30.0, 40.0, 0.0], [1e20, 1e20, 1e20]])
    w = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 80.0], [0.0, 0.0, 100.0]])
    qd = torch.zeros(3, 29)
    qd[1:] = 10000
    s = state(v, w, qd)
    g.apply(s)
    assert torch.equal(s[2][0], v[0]) and torch.equal(s[3][0], w[0])
    assert float(s[2].norm(dim=-1).max()) <= 10.00001
    assert float(s[3].norm(dim=-1).max()) <= 20.00001
    assert (s[5].abs() <= g.joint_limits).all()
    assert s[2][1].tolist() == pytest.approx([6.0, 8.0, 0.0])
    assert float(s[2][2].norm()) == pytest.approx(10.0, abs=1e-5)
    assert g.summary()["candidate_resets"] == 3
    assert g.summary()["root_angular_clipped_candidates"] == 2


def test_invalid_reference_velocity_is_not_silently_sanitized():
    g = ResetVelocityGuard("cpu")
    s = state(
        torch.tensor([[float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0]]),
        torch.zeros(2, 3),
        torch.zeros(2, 29),
    )
    g.apply(s)
    assert torch.isnan(s[2][0, 0]) and torch.isinf(s[2][1, 0])
