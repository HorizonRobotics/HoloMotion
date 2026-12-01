"""Check native Muon updates with compiled gradients and the mixed recipe."""

import copy

import pytest
import torch
from torch import nn

jax = pytest.importorskip("jax")
pytest.importorskip("xmimic.rot")

from holomotion.src.algo.supermimic.frozen_moe import (  # noqa: E402
    configure_frozen_actor,
)
from holomotion.src.algo.supermimic.jax_learner import (  # noqa: E402
    JaxNativeLearner,
    to_jax,
)
from holomotion.src.algo.supermimic.joint_optimizer import (  # noqa: E402
    make_muon_optimizer,
)
from holomotion.src.algo.supermimic.networks import WorldModel  # noqa: E402
from holomotion.src.algo.supermimic.reproducibility import (  # noqa: E402
    numerical_digest,
)
from holomotion.src.algo.supermimic.transformer import (  # noqa: E402
    SharedTransformerPolicy,
)


@pytest.mark.parametrize("kind", ["world", "shared_actor", "routed_actor"])
def test_compiled_gradients_feed_native_muon_and_resume(kind):
    """Compare actual adapter updates to native supplied-gradient updates."""
    torch.manual_seed(137)
    if kind == "world":
        model = WorldModel(hidden=(32, 32, 32), context_extra=1)
    else:
        experts = 2 if kind == "routed_actor" else 0
        model = SharedTransformerPolicy(
            383,
            292,
            hist=8,
            kv_reuse=True,
            input_representation="heft_style",
            options={"num_fine_experts": experts, "top_k": experts},
        )
        if experts:
            configure_frozen_actor(model)
    reference = copy.deepcopy(model)
    frozen = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if not p.requires_grad
    }
    betas = (0.9, 0.999 if kind == "world" else 0.95)
    opt = make_muon_optimizer(model, lr=4e-4, betas=betas)
    expected_opt = make_muon_optimizer(reference, lr=4e-4, betas=betas)
    # Compile the supplied gradients, independently of optimizer selection.
    gradients = {
        n: to_jax(torch.randn_like(p) * 0.1)
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    gradients = jax.jit(lambda g: jax.tree.map(lambda x: x * 0.5, g))(
        gradients
    )
    supplied = {
        n: torch.utils.dlpack.from_dlpack(g).clone()
        for n, g in gradients.items()
    }

    def fresh_gradients():
        return {n: to_jax(g.clone()) for n, g in supplied.items()}

    expected_opt.zero_grad(set_to_none=True)
    for name, p in reference.named_parameters():
        if p.requires_grad:
            p.grad = supplied[name].clone()
    nn.utils.clip_grad_norm_(
        (p for p in reference.parameters() if p.requires_grad),
        1.0,
        error_if_nonfinite=True,
    )
    if kind != "world":
        nn.utils.clip_grad_value_(
            (p for p in reference.parameters() if p.requires_grad), 0.1
        )
    expected_opt.step()
    JaxNativeLearner._apply(
        model, opt, fresh_gradients(), clip_value=kind != "world"
    )
    assert numerical_digest(model.state_dict()) == numerical_digest(
        reference.state_dict()
    )
    assert numerical_digest(opt.state_dict()) == numerical_digest(
        expected_opt.state_dict()
    )
    for name, p in model.named_parameters():
        if name in frozen:
            assert torch.equal(p, frozen[name])
    restored = copy.deepcopy(model)
    resumed_opt = make_muon_optimizer(restored, lr=4e-4, betas=betas)
    resumed_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    JaxNativeLearner._apply(
        model, opt, fresh_gradients(), clip_value=kind != "world"
    )
    JaxNativeLearner._apply(
        restored, resumed_opt, fresh_gradients(), clip_value=kind != "world"
    )
    assert numerical_digest(model.state_dict()) == numerical_digest(
        restored.state_dict()
    )
    assert numerical_digest(opt.state_dict()) == numerical_digest(
        resumed_opt.state_dict()
    )
