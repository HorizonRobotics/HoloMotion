"""Replay real uniform/randn interleaving; no real weights or physics steps."""
from copy import deepcopy
import pytest
import torch
from holomotion.src.algo.mbrl.runtime.actor_compile import (
    verify_actor_forward_compile,_rng_snapshot,_restore_rng_snapshot,_same_rng_snapshot,
)
from holomotion.internal_tests.test_actor_forward_compile import setup


def noisy_setup():
    torch.set_num_threads(1)
    trainer,batches=setup()
    # The generic accumulation fixture pins Flow noise. This oracle exercises
    # normal training, which draws implicit latents between observation draws.
    batches=[{key:value for key,value in batch.items() if key!='noise'} for batch in batches]
    trainer.tracking.configure_actor_observation_noise(dict(proprio_noise={
        name:dict(n_min=-.02,n_max=.02) for name in ('projected_gravity','root_ang_vel','dof_pos','dof_vel')}))
    return trainer,batches


def compile_identity(module,*args,**kwargs):
    module._compiled_call_impl=module._call_impl


def test_complete_rollouts_keep_uniform_randn_order_across_cold_and_warm_runs(monkeypatch):
    trainer,batches=noisy_setup();traces=[];draws=[]
    original_uniform=torch.Tensor.uniform_;original_normal=torch.randn
    def uniform(value,*args,**kwargs):
        result=original_uniform(value,*args,**kwargs);draws.append(('uniform',result.detach().clone()));return result
    def normal(*args,**kwargs):
        result=original_normal(*args,**kwargs);draws.append(('randn',result.detach().clone()));return result
    monkeypatch.setattr(torch.Tensor,'uniform_',uniform);monkeypatch.setattr(torch,'randn',normal)
    original=trainer._rollout_for_update
    def observe(*args,**kwargs):
        start=len(draws);rng=torch.random.get_rng_state().clone();result=original(*args,**kwargs)
        traces.append(dict(start=rng,end=torch.random.get_rng_state().clone(),draws=draws[start:]));return result
    trainer._rollout_for_update=observe
    monkeypatch.setattr(torch.nn.Module,'compile',compile_identity)
    torch.manual_seed(4411);outside=torch.random.get_rng_state().clone()
    report=verify_actor_forward_compile(trainer,batches,backend='eager',require_cuda=False)
    assert report['passed'] and report['rng_restored'] and report['changed_rng_state_differs']
    assert report['prefetched_flow_noise'] is False and len(traces)==30  # 10 complete accumulations ×3 microbatches.
    original_complete=traces[:3]
    for group in range(8):  # Original,3 eager repeats,cold compile,3 compiled warmups.
        for index,reference in enumerate(original_complete):
            actual=traces[group*3+index]
            assert torch.equal(actual['start'],reference['start']) and torch.equal(actual['end'],reference['end'])
            assert [kind for kind,_ in actual['draws']]==[kind for kind,_ in reference['draws']]
            assert all(torch.equal(a,b) for (_,a),(_,b) in zip(actual['draws'],reference['draws']))
    kinds=[kind for row in original_complete for kind,_ in row['draws']]
    assert 'uniform' in kinds and 'randn' in kinds and kinds.index('uniform')<kinds.index('randn')
    assert any(kinds[i]=='randn' and kinds[i+1]=='uniform' for i in range(len(kinds)-1))
    assert torch.equal(traces[24]['start'],traces[2]['end'])  # Natural continuation, no seed increment.
    for index in range(3):
        assert all(torch.equal(a,b) for (_,a),(_,b) in zip(traces[24+index]['draws'],traces[27+index]['draws']))
    assert not torch.equal(traces[24]['start'],traces[0]['start'])
    assert torch.equal(outside,torch.random.get_rng_state()) and trainer.updates==0


def test_failed_probe_restores_caller_rng_gradients_modes_and_eager_call(monkeypatch):
    trainer,batches=noisy_setup();trainer.actor.train();trainer.world_model.train()
    gradients=[]
    for parameter in trainer.actor.parameters():
        parameter.grad=torch.full_like(parameter,.25);gradients.append(parameter.grad)
    before=deepcopy(trainer.actor.state_dict());modes=(trainer.actor.training,trainer.world_model.training)
    def wrong(module,*args,**kwargs):
        original=module._call_impl
        module._compiled_call_impl=lambda *a,**kw:original(*a,**kw)*2.
    monkeypatch.setattr(torch.nn.Module,'compile',wrong)
    torch.manual_seed(993);rng=torch.random.get_rng_state().clone()
    with pytest.raises(AssertionError):verify_actor_forward_compile(trainer,batches,backend='eager',require_cuda=False)
    assert torch.equal(rng,torch.random.get_rng_state())
    assert trainer.actor._compiled_call_impl is None and trainer.updates==0
    assert (trainer.actor.training,trainer.world_model.training)==modes
    assert all(parameter.grad is old for parameter,old in zip(trainer.actor.parameters(),gradients))
    for key,value in before.items():torch.testing.assert_close(trainer.actor.state_dict()[key],value,atol=0,rtol=0)


def test_rng_snapshot_routes_cuda_device_without_allocating_cuda(monkeypatch):
    device=torch.device('cuda:1');calls=[];fake=torch.arange(8,dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda requested:calls.append(('get',requested)) or fake)
    monkeypatch.setattr(torch.cuda,'set_rng_state',lambda state,requested:calls.append(('set',requested,state.clone())))
    outside=torch.random.get_rng_state().clone()
    captured=_rng_snapshot(device);assert captured['cuda'] is not fake
    _restore_rng_snapshot(captured,device)
    assert calls[0]==('get',device) and calls[1][:2]==('set',device)
    assert torch.equal(calls[1][2],fake) and _same_rng_snapshot(captured,captured)
    assert torch.equal(outside,torch.random.get_rng_state())
