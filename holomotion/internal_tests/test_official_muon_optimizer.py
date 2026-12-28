"""Official optimizer partition, update and complete optimizer recovery."""
from copy import deepcopy
import pytest
import torch
from torch import nn
from holomotion.src.algo.mbrl.optimizers import OfficialMuonAdam
from holomotion.src.algo.mbrl.runner import build_mbrl_config


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4,8),nn.LayerNorm(8),nn.SiLU(),
                               nn.Linear(8,8),nn.SiLU(),nn.Linear(8,2))
        self.experts=nn.Parameter(torch.randn(3,4,4))


def test_official_partition_keeps_experts_biases_norm_and_first_last_in_adam():
    m=Model()
    opt=OfficialMuonAdam(m,2e-4,betas=(.9,.95))
    assert opt.partition["muon_parameter_names"]==["net.3.weight"]
    assert opt.partition["muon_tensors"]==1
    assert opt.partition["muon_parameters"]==64
    assert sum(p.numel()for g in opt.param_groups for p in g["params"])==sum(p.numel()for p in m.parameters())
    assert not opt.partition["moebanks_reshaped"]


def test_step_and_resume_match_independent_torch_optimizers():
    torch.manual_seed(12)
    a=Model();b=deepcopy(a)
    opt=OfficialMuonAdam(a,2e-4,betas=(.9,.95))
    # Exact upstream partition for this known three-Linear Sequential.
    hidden=[b.net[3].weight]
    rest=[p for p in b.parameters()if p is not hidden[0]]
    adam=torch.optim.Adam(rest,lr=torch.tensor(2e-4),betas=(.9,.95),fused=False,capturable=False)
    muon=torch.optim.Muon(hidden,lr=2e-4,adjust_lr_fn="match_rms_adamw")
    for pa,pb in zip(a.parameters(),b.parameters(),strict=True):
        grad=torch.randn_like(pa);pa.grad=grad.clone();pb.grad=grad.clone()
    opt.step();adam.step();muon.step()
    for pa,pb in zip(a.parameters(),b.parameters(),strict=True):
        torch.testing.assert_close(pa,pb,rtol=0,atol=0)
    c=deepcopy(a);recovered=OfficialMuonAdam(c,2e-4,betas=(.9,.95))
    recovered.load_state_dict(deepcopy(opt.state_dict()))
    for pa,pc in zip(a.parameters(),c.parameters(),strict=True):
        grad=torch.randn_like(pa);pa.grad=grad.clone();pc.grad=grad.clone()
    opt.step();recovered.step()
    for pa,pc in zip(a.parameters(),c.parameters(),strict=True):
        torch.testing.assert_close(pa,pc,rtol=0,atol=0)


def test_native_configuration_selects_only_explicit_official_backend():
    spec=dict(optimizer_backend="official_muon_adam",actor_lr=2e-4,critic_lr=2e-4)
    cfg=build_mbrl_config(spec,clip_actions=100.)
    assert cfg.optimizer_backend=="official_muon_adam"
    assert build_mbrl_config({},clip_actions=100.).optimizer_backend=="adam"
