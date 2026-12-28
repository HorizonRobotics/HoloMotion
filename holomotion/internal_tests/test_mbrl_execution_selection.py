"""Choose only globally verified paths; rejected kernels cannot block good training."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.mbrl.runtime import rollout_batching as native
from holomotion.internal_tests._mbrl_accumulation_fixture import make_batch
from holomotion.internal_tests._mbrl_fk_reuse_fixture import setup_trainer


def configured():
    t=setup_trainer();t.config=replace(t.config,reuse_rollout_fk=True,compile_rollout_fk=True)
    return t


def test_failed_compiler_falls_back_without_changing_optimizer_result(monkeypatch):
    t=configured();baseline=deepcopy(t);baseline.config=replace(baseline.config,batched_rollout_values=False,reuse_rollout_fk=False,compile_rollout_fk=False)
    class Wrong(torch.autograd.Function):
        @staticmethod
        def forward(ctx,value):return value.clone()
        @staticmethod
        def backward(ctx,gradient):return gradient*1000
    monkeypatch.setattr(torch,'compile',lambda function,**options:lambda module,*args,**kwargs:tuple(Wrong.apply(v) for v in function(module,*args,**kwargs)))
    batch=make_batch(t);state=deepcopy(t.actor.state_dict());rng=torch.random.get_rng_state().clone()
    report=native.select_verified_rollout_execution(t,batch)
    assert report['selected_path_passed'] and not report['all_requested_paths_passed']
    assert report['selected_mode']!='compiled_fk' and not t.config.compile_rollout_fk
    assert report['actor_optimizer_steps']==0 and report['persistent_actor_updates']==0 and t.updates==0
    assert 'compiled_fk_cold failed Actor gradient' in report['rejected_candidate_error']
    for name,value in state.items():torch.testing.assert_close(value,t.actor.state_dict()[name],atol=0,rtol=0)
    torch.testing.assert_close(torch.random.get_rng_state(),rng,atol=0,rtol=0)
    for trainer in (baseline,t):
        torch.manual_seed(808);trainer.update(deepcopy(batch))
    for name in ('actor','critic','target_critic'):
        a,b=getattr(baseline,name),getattr(t,name)
        if a is not None:
            for key,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],atol=2e-6,rtol=2e-5)


def emit_passed(trainer,batch,*,seed,progress):
    for name,seconds in [('legacy',10.),('batched',9.),('fk_reuse',6.),('compiled_fk_cold',120.),('compiled_fk_warm',3.)]:
        progress('checked',execution_path=name,passed=True,path_seconds=seconds)
    return dict(passed=True)


def test_fastest_fully_verified_path_is_selected(monkeypatch):
    t=configured();monkeypatch.setattr(native,'verify_rollout_batching',emit_passed)
    report=native.select_verified_rollout_execution(t,make_batch(t))
    assert report['selected_mode']=='compiled_fk' and t.config.compile_rollout_fk
    assert report['all_requested_paths_passed'] and report['state_preserved']


def test_other_rank_rejection_and_slow_rank_time_control_selection(monkeypatch):
    t=configured();monkeypatch.setattr(native,'verify_rollout_batching',emit_passed)
    class Distributed:
        ReduceOp=SimpleNamespace(MIN='MIN',MAX='MAX')
        is_available=staticmethod(lambda:True)
        is_initialized=staticmethod(lambda:True)
        get_world_size=staticmethod(lambda:2)
        calls=[]
        @classmethod
        def all_reduce(cls,tensor,op):
            cls.calls.append(op)
            other=tensor.new_tensor([1,1,1,0] if op=='MIN' else [12.,10.,12.,float('inf')])
            tensor.copy_(torch.minimum(tensor,other) if op=='MIN' else torch.maximum(tensor,other))
    t.distributed=Distributed
    report=native.select_verified_rollout_execution(t,make_batch(t))
    assert report['selected_mode']=='batched' and not t.config.reuse_rollout_fk
    assert not report['globally_accepted']['compiled_fk'] and report['ranks']==2
    assert Distributed.calls==['MIN','MAX']


@pytest.mark.parametrize('target',['parameter','buffer'])
def test_mutated_state_is_not_hidden_by_fallback(monkeypatch,target):
    t=configured()
    def mutate(trainer,batch,*,seed,progress):
        with torch.no_grad():
            if target=='buffer':trainer.tracking.fk.body_pos.add_(.01)
            else:next(trainer.actor.parameters()).add_(.01)
        return emit_passed(trainer,batch,seed=seed,progress=progress)
    monkeypatch.setattr(native,'verify_rollout_batching',mutate)
    with pytest.raises(RuntimeError,match='mutated training'):
        native.select_verified_rollout_execution(t,make_batch(t))
