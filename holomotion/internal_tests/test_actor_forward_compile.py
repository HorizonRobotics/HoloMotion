"""Compile integration gates use only synthetic states and original rollouts."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest
import torch

from holomotion.src.algo.mbrl.runtime.actor_compile import verify_actor_forward_compile
from holomotion.src.models.policies.flow.baselines.mlp import MLPTracker
from holomotion.src.models.policies.flow.baselines.mlp import MLPConfig
from holomotion.src.algo.mbrl.policy.trainer import MBRLTrainer


def setup():
    spec=importlib.util.spec_from_file_location("accumulation_fixture",Path(__file__).with_name("_mbrl_accumulation_fixture.py"))
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    base=fixture.make_trainer(accumulation=3, horizon=2)
    actor=MLPTracker(base.actor.contract,MLPConfig(width=16,depth=2))
    with torch.no_grad():actor.output_projection.weight.normal_(0,.002)
    trainer=MBRLTrainer(actor,base.world_model,base.tracking,base.config,distributed=fixture.NoDistributed())
    batch=fixture.make_batch(trainer,count=3)
    batches=[fixture.subset(batch,slice(i,i+1)) for i in range(3)]
    return trainer,batches


def test_standard_compile_preserves_full_accumulated_gradients_state_and_rng():
    trainer,batches=setup();before=deepcopy(trainer.actor.state_dict());rng=torch.random.get_rng_state().clone()
    report=verify_actor_forward_compile(trainer,batches,backend="eager",require_cuda=False)
    assert report["passed"] and report["microbatches"]==3 and report["actor_optimizer_steps"]==0
    assert len(report["checks"])==6 and all(row["passed"] for row in report["checks"])
    assert report["manual_cuda_graph"] is False and report["automatic_cuda_graph"] is False
    assert trainer.actor._compiled_call_impl is not None and trainer.updates==0
    assert torch.equal(rng,torch.random.get_rng_state())
    for key,value in before.items():torch.testing.assert_close(value,trainer.actor.state_dict()[key],atol=0,rtol=0)
    assert all(p.grad is None for p in trainer.actor.parameters())


def test_bad_compiled_backward_is_rejected_and_eager_path_restored(monkeypatch):
    trainer,batches=setup();events=[]
    class Wrong(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return x.clone()
        @staticmethod
        def backward(ctx,g):return g*1000
    def compile_bad(module,*args,**kwargs):
        original=module._call_impl
        module._compiled_call_impl=lambda *a,**kw:Wrong.apply(original(*a,**kw))
    monkeypatch.setattr(torch.nn.Module,"compile",compile_bad)
    with pytest.raises(AssertionError):
        verify_actor_forward_compile(trainer,batches,backend="eager",require_cuda=False,
            progress=lambda stage,**values:events.append((stage,values)))
    assert trainer.actor._compiled_call_impl is None and trainer.anchor_actor is None
    assert trainer.updates==0 and any(stage=="checked" and not row["passed"] for stage,row in events)
    assert all(p.grad is None for p in trainer.actor.parameters())
