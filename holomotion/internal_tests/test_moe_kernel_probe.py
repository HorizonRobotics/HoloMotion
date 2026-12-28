import pytest
import torch
from holomotion.src.algo.mbrl.runtime.moe_kernel_probe import verify_grouped_mm

def oracle(x,w,**kwargs):return torch.cat((x[:2]@w[1],x[2:]@w[511]),0)

def test_production_requires_cuda():
    with pytest.raises(ValueError,match='allocated CUDA'):verify_grouped_mm('cpu')

def test_synthetic_oracle_and_rng_unchanged():
    before=torch.random.get_rng_state().clone()
    result=verify_grouped_mm('cpu',linear=oracle,require_cuda=False)
    assert result['status']=='passed' and result['actual_native_grouped_mm'] is False
    assert torch.equal(before,torch.random.get_rng_state())

def test_wrong_empty_expert_gradient_is_rejected():
    def wrong(x,w,**kwargs):
        def corrupt(g):
            out=g.clone();out[0]=1.;return out
        w.register_hook(corrupt)
        return oracle(x,w)
    with pytest.raises(AssertionError):verify_grouped_mm('cpu',linear=wrong,require_cuda=False)
