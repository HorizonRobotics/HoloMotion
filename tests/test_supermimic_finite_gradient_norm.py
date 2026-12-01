"""Finite gradients must survive FP32 norm overflow; NaN remains fatal."""

import pytest
import torch

pytest.importorskip("jax")
pytest.importorskip("xmimic")
from holomotion.src.algo.supermimic import jax_learner


@pytest.fixture
def apply(monkeypatch):
    def attach(model, gradients):
        for name, parameter in model.named_parameters():
            parameter.grad = gradients[name].clone()

    monkeypatch.setattr(jax_learner, "attach_owned_gradients", attach)
    return jax_learner.JaxNativeLearner._apply


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("magnitude", [1e20, 1e29, 3e38])
def test_finite_norm_overflow_is_clipped(apply, device, magnitude):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = torch.nn.Linear(2, 1, device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    gradients = {
        n: torch.full_like(p, magnitude) for n, p in model.named_parameters()
    }
    norm = apply(model, optimizer, gradients)
    actual = torch.cat([p.grad.flatten() for p in model.parameters()])
    assert torch.isfinite(norm)
    torch.testing.assert_close(
        actual, torch.full_like(actual, 3**-0.5), rtol=1e-6, atol=0
    )
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_actual_nonfinite_gradient_stays_fatal(apply, value):
    model = torch.nn.Linear(2, 1)
    previous = {n: p.clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(RuntimeError, match="non-finite"):
        apply(
            model,
            optimizer,
            {
                n: torch.full_like(p, value)
                for n, p in model.named_parameters()
            },
        )
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, previous[name], rtol=0, atol=0)
