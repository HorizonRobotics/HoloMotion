import gc

import numpy as np
import pytest
import torch

jax = pytest.importorskip('jax')
import jax.numpy as jnp

from holomotion.src.algo.supermimic.jax_bridge import (
    attach_owned_gradients, parameters, to_torch,
)


def test_parameter_snapshot_survives_inplace_optimizer_update():
    model = torch.nn.Linear(3, 2)
    snapshot = parameters(model)
    original = {k: np.asarray(v).copy() for k,v in snapshot.items()}
    with torch.no_grad():
        for p in model.parameters():p.add_(17)
    for k,v in snapshot.items():np.testing.assert_array_equal(np.asarray(v), original[k])


def test_clipping_preserves_jax_gradients_and_matches_torch_optimizer():
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 2)
    reference = torch.nn.Linear(3, 2); reference.load_state_dict(model.state_dict())
    gradients = {k: jnp.full(p.shape, 3.0) for k,p in model.named_parameters()}
    before = {k: np.asarray(v).copy() for k,v in gradients.items()}
    attach_owned_gradients(model, gradients)
    for k,p in reference.named_parameters():p.grad = torch.full_like(p, 3.)
    for k,p in model.named_parameters():assert p.grad.data_ptr() != to_torch(gradients[k]).data_ptr()
    for m in (model, reference):
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        torch.nn.utils.clip_grad_value_(m.parameters(), .1)
        torch.optim.Adam(m.parameters(), lr=.001).step()
    for k,v in gradients.items():np.testing.assert_array_equal(np.asarray(v), before[k])
    for p,q in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(p,q,rtol=0,atol=0)


def test_owned_gradients_survive_producer_release_and_frozen_parameters():
    model = torch.nn.Linear(3,2); model.bias.requires_grad_(False)
    gradients = {'weight':jnp.ones((2,3))}
    attach_owned_gradients(model, gradients)
    del gradients; gc.collect()
    assert model.bias.grad is None
    torch.testing.assert_close(model.weight.grad,torch.ones_like(model.weight))
    with pytest.raises(ValueError,match='Gradient shape'):
        attach_owned_gradients(model,{'weight':jnp.ones((3,2))})


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU boundary regression runs in formal worker')
def test_async_gpu_ownership_and_repeated_adam_updates():
    if jax.default_backend() != 'gpu':pytest.skip('JAX GPU required')
    model = torch.nn.Linear(128,64,device='cuda')
    optimizer = torch.optim.Adam(model.parameters(),lr=.0004)
    evaluate = jax.jit(jax.value_and_grad(lambda p:sum(jnp.square(x).sum() for x in p.values())))
    for _ in range(256):
        snapshot = parameters(model)
        _, gradient = evaluate(snapshot)
        before = {k:np.asarray(v).copy() for k,v in gradient.items()}
        optimizer.zero_grad(set_to_none=True)
        attach_owned_gradients(model,gradient)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        for k,v in gradient.items():np.testing.assert_array_equal(np.asarray(v),before[k])
        del snapshot,gradient
    torch.cuda.synchronize()
    assert all(torch.isfinite(p).all() for p in model.parameters())
