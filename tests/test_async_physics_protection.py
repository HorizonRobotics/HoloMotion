"""Joint source-bank, protected-replay and execution-lease admission contracts."""
from types import SimpleNamespace
import pytest
import torch
from holomotion.src.algo.supermimic.buffer import ReplayBuffer,FIELDS
from holomotion.src.algo.supermimic.official_return_sampler import OfficialReturnSampler,ReturnSamplerConfig,record_native_transition
from holomotion.src.algo.supermimic.reference_banks import ReferenceBankOwner
from holomotion.src.env.reference_tracking.physics_sanity import PhysicalSanity


def setup():
    mapping=torch.zeros(240,dtype=torch.long);mapping[120:205]=1
    motion=SimpleNamespace(num_frames=240,num_bins=2,device='cpu',source_metadata_identity='fixture-source-v1',return_sampler_bins=2,return_sampler_frame_bin=mapping)
    replay=ReplayBuffer(2,2,'cpu');sampler=OfficialReturnSampler(ReturnSamplerConfig(horizon=2),2,240,2,1.,frame_to_bin=mapping)
    owner=ReferenceBankOwner(motion,replay,sampler,lookahead=41)
    pointer=replay.data['f'].data_ptr();replay.enable_protection(PhysicalSanity([40.]*29,[[-3.,3.]]*29))
    assert owner.replay is replay and replay.data['f'].data_ptr()==pointer
    return owner,replay,sampler,motion

def reserve(owner,offset=0):
    return owner.reserve(frame_start=offset,frame_stop=offset+85,physical_frame_stop=offset+44,bin_start=int(offset>0),bin_stop=int(offset>0)+1,source_windows=(int(offset>0),))

def transition(step,frames=(130,131),valid=(True,True)):
    tr={key:torch.zeros((2,)+((shape,) if isinstance(shape,int) else shape),dtype=dtype) for key,(shape,dtype) in FIELDS.items()}
    tr['term']=torch.zeros(2,dtype=torch.bool)
    tr['s'][:,2]=tr['s1'][:,2]=1.;tr['s'][:,3]=tr['s1'][:,3]=1.;tr['f']=torch.tensor(frames);tr['ep_step'].fill_(step);tr['valid']=torch.tensor(valid)
    return tr

def test_empty_owner_bound_replay_attach_preserves_identity_and_refuses_late_attach():
    owner,replay,_,_=setup();assert replay.protection is not None and replay.sample_valid.shape==(2,2)
    with pytest.raises(ValueError):replay.enable_protection(replay.protection)
    unprotected=ReplayBuffer(2,2,'cpu');tr=transition(0);unprotected.add(tr)
    with pytest.raises(ValueError):unprotected.enable_protection(replay.protection)

def test_invalid_replay_and_pending_returns_keep_bank_until_actual_lease_drains():
    owner,replay,sampler,_=setup();first=reserve(owner);owner.admit_installed(first);second=reserve(owner,120);owner.admit_installed(second)
    bad=transition(0,(10,130),(False,True));bad['term'][0]=bad['done'][0]=True;bad['r'][0]=0
    admitted=replay.add(bad);assert admitted.tolist()==[False,True]
    # Conservative ownership includes original f even when loss admission rejects it.
    assert not owner.poll_reclaim(first,torch.tensor([130,131]))
    sampler.record(bad['f'],bad['r'],bad['term'],torch.zeros(2,dtype=torch.bool),torch.zeros(2,dtype=torch.bool))
    replay.add(transition(1));replay.add(transition(2,(132,133)))
    assert not owner.poll_reclaim(first,torch.tensor([132,133])) # pending f still owns bank
    sampler.record(torch.tensor([132,133]),torch.ones(2),torch.zeros(2,dtype=torch.bool),torch.zeros(2,dtype=torch.bool),torch.zeros(2,dtype=torch.bool))
    assert sampler.pending_steps==0 and sampler.count[0]>0 # legacy invalid-as-failure return contract
    from holomotion.src.algo.supermimic.jax_bridge import ExecutionLease
    import jax.numpy as jnp
    lease=ExecutionLease(jnp.ones((1,)),{'replay_frames':replay.data['f']});lease.record();assert lease.inputs['replay_frames'] is replay.data['f']
    complete=[False];lease.events=(SimpleNamespace(query=lambda:complete[0]),)
    assert not owner.poll_reclaim(first,torch.tensor([132,133]),execution_leases=(lease,))
    with pytest.raises(ValueError,match='overlaps'):reserve(owner)
    complete[0]=True;assert owner.poll_reclaim(first,torch.tensor([132,133]))
    assert reserve(owner).generation>second.generation

def test_legacy_quarantine_return_labels_and_timeout_precedence_unchanged():
    _,_,sampler,_=setup();motion=SimpleNamespace(clip_id=torch.zeros(240,dtype=torch.long),clip_end=torch.tensor([239]))
    tr=transition(0,(10,11),(False,True));tr['r'].zero_();tr['term'][0]=tr['done'][0]=True
    record_native_transition(sampler,tr,motion,500)
    assert sampler.terminated[0,0] and sampler.rewards[0,0]==0 and sampler.frames[0,0]==10
    # At a native timeout the old truncation-over-physical-term priority remains.
    tr['ep_step'].fill_(499);record_native_transition(sampler,tr,motion,500)
    assert sampler.timed_out[0,1] and not sampler.terminated[0,1]

def test_protected_bad_terminal_is_masked_from_fit_actor_history_and_checkpoint():
    replay=ReplayBuffer(64,2,'cpu');owner=replay
    replay.enable_protection(PhysicalSanity([40.]*29,[[-3.,3.]]*29))
    for step in range(64):
        tr=transition(step,(step,step))
        if step==7:tr['valid'][1]=False;tr['done'][1]=tr['term'][1]=True;tr['s1'][1,42]=15588.
        replay.add(tr)
    assert replay.data['s1'][7,1,42]==15588. and not replay.sample_valid[7,1]
    for sample in (replay.sample_windows,replay.sample_complete_windows):
        out=sample(2048,8);assert torch.isfinite(out['s1']).all();assert not ((out['s1'][...,42]>1000)&(out['mask']!=0)).any()
    _,hist=replay.sample_starts(4096,32);assert not (hist['s'][...,42]>1000).any()
    restored=ReplayBuffer(64,2,'cpu',protection=replay.protection);restored.load_state_dict(replay.state_dict());assert torch.equal(restored.sample_valid,replay.sample_valid)
    assert torch.equal(restored.break_after,replay.break_after)
