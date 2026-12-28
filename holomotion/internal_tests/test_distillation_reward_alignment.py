"""Native G1 velocity and masked reward parity; synthetic states, no checkpoints."""

from holomotion.src.algo.mbrl.world_model.normalization import fit_world_model_normalizers
from dataclasses import replace
from types import SimpleNamespace
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from holomotion.src.algo.mbrl.motion_tracking.tracking_task import DifferentiableTracking, TrackingReference, TorchMujocoFK
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.core.math.quaternion_wxyz import (
    quat_exp,
    quat_rotate,
    quat_conjugate,
)
from holomotion.src.algo.mbrl.collection.native_tracking_adapter import masked_tracking_reward_terms

@pytest.fixture(scope='module')
def robot():
    spec=importlib.util.spec_from_file_location('reward_geometry_fixture',Path(__file__).parent.parent / 'tests' / 'test_training_smoke.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.robot.__wrapped__()

def test_velocity_fk_matches_actual_mujoco_world_link_origins_and_has_gradients(robot):
    mj,model,names=robot;fk=TorchMujocoFK(model,names).double();torch.manual_seed(223)
    state=torch.randn(4,71,dtype=torch.float64)*.12;state[:,2]=.8;state[:,3:7]=quat_exp(torch.randn(4,3,dtype=torch.float64)*.5)
    state[:,7:13]=torch.randn(4,6,dtype=torch.float64);state[:,42:]=torch.randn(4,29,dtype=torch.float64)*2
    poses=fk(state);p,q,lin,ang=fk(state,return_velocities=True)
    torch.testing.assert_close(p,poses[0],atol=0,rtol=0);torch.testing.assert_close(q,poses[1],atol=0,rtol=0)
    peak=0.
    for row in range(4):
        d=mj.MjData(model);d.qpos[:7]=state[row,:7].numpy();d.qvel[:3]=state[row,7:10].numpy()
        d.qvel[3:6]=quat_rotate(quat_conjugate(state[row,3:7]),state[row,10:13]).numpy()
        for i,name in enumerate(names):
            j=mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,name);d.qpos[model.jnt_qposadr[j]]=state[row,13+i];d.qvel[model.jnt_dofadr[j]]=state[row,42+i]
        mj.mj_forward(model,d)
        for i,name in enumerate(fk.body_names):
            bid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,name);jp=np.zeros((3,model.nv));jr=np.zeros_like(jp);mj.mj_jacBody(model,d,jp,jr,bid);v=np.concatenate((jr@d.qvel,jp@d.qvel))
            peak=max(peak,float(np.max(np.abs(v[:3]-ang[row,i].numpy()))),float(np.max(np.abs(v[3:]-lin[row,i].numpy()))))
    assert peak<2e-6,peak
    s=state.clone().requires_grad_();_,_,lv,av=fk(s,return_velocities=True);g=torch.autograd.grad((lv.square()+av.square()).sum(),s)[0]
    assert torch.isfinite(g).all() and g[:,42:].abs().max()>0

@pytest.mark.parametrize('count',[3,5,14])
def test_fourteen_reward_forward_terms_match_native_masked_formulas(robot,count):
    _,model,names=robot;contract=TrajectoryContract(joint_names=names,link_names=tuple(n.replace('ankle_pitch_link','ankle_roll_link') for n in TrajectoryContract().link_names));torch.manual_seed(224)
    specs={
        'global_keybodylink_pos_tracking_l2_exp':dict(weight=1.,params=dict(std=.3,keybody_names=contract.link_names)),
        'root_rel_keybodylink_rot_tracking_l2_exp':dict(weight=1.,params=dict(std=.5,keybody_names=contract.link_names)),
        'global_body_rotation_tracking_exp':dict(weight=1.,params=dict(std=.6,body_names=contract.link_names)),
        'root_pos_xy_tracking_exp':dict(weight=1.,params=dict(std=.3)),
        'root_pos_rel_z_tracking_exp':dict(weight=.5,params=dict(std=.2)),
        'anchor_height_tracking_exp':dict(weight=.5,params=dict(std=.2,anchor_body_name='pelvis')),
        'local_reward_point_body_pos_tracking_exp':dict(weight=1.,params=dict(std=.3,reward_point_body=['torso_link','left_wrist_yaw_link','right_wrist_yaw_link','left_ankle_roll_link','right_ankle_roll_link'],reward_point_body_offset=[[.02,0,0]]*5,point_weights=[1.,1.,1.,1.,1.])),
        'action_rate_l2':dict(weight=-.1,params={}), 'is_alive':dict(weight=1.,params={}),
        'root_lin_vel_tracking_rel_ratio_exp':dict(weight=2.,params=dict(std=1.,eps=.1)),
        'root_ang_vel_tracking_rel_ratio_exp':dict(weight=2.,params=dict(std=1.,eps=.1)),
        'global_keybodylink_lin_vel_tracking_l2_exp':dict(weight=1.,params=dict(std=1.,keybody_names=contract.link_names)),
        'global_keybodylink_ang_vel_tracking_l2_exp':dict(weight=1.,params=dict(std=2.,keybody_names=contract.link_names)),
        'joint_pos_limits':dict(weight=-10.,params={})}
    limits=torch.tensor([[-.1,.15]]*29)
    tracking=DifferentiableTracking(model,contract,torch.zeros(29),specs,joint_limits=limits)
    state=torch.randn(2,71)*.08;state[:,2]=.8;state[:,3:7]=quat_exp(torch.randn(2,3)*.2);state[:,42:]=torch.randn(2,29)
    pos,rot,lin,ang=tracking.fk(state,return_velocities=True);ids=tracking.link_ids;frames=10
    targetp=pos+torch.randn_like(pos)*.025;targetq=rot.clone()
    targetlin=lin+torch.randn_like(lin)*.15;targetang=ang+torch.randn_like(ang)*.1
    rootlin=state[:,7:10]+.1;rootang=state[:,10:13]-.15
    mask=torch.zeros(2,14)
    chosen={'pelvis','left_wrist_yaw_link','right_wrist_yaw_link'}
    if count>=5:chosen|={'left_ankle_roll_link','right_ankle_roll_link'}
    if count==14:chosen=set(contract.link_names)
    for name in chosen:mask[:,contract.link_names.index(name)]=1
    ref=TrackingReference(root_pos=targetp[:,tracking.fk.indices(['pelvis'])[0],None].repeat(1,frames,1),link_pos=targetp[:,None,ids].repeat(1,frames,1,1),link_quat_wxyz=targetq[:,None,ids].repeat(1,frames,1,1),mask=mask,valid=torch.ones(2,frames,dtype=torch.bool),root_lin_vel_world=rootlin[:,None].repeat(1,frames,1),root_ang_vel_world=rootang[:,None].repeat(1,frames,1),link_lin_vel_world=targetlin[:,None,ids].repeat(1,frames,1,1),link_ang_vel_world=targetang[:,None,ids].repeat(1,frames,1,1))
    action=torch.randn(2,29)*.2;previous=torch.randn(2,29)*.2
    reward,survival,metrics=tracking.reward_and_survival(state,ref,action=action,previous_action=previous)
    root=tracking.fk.indices(['pelvis'])[0]
    actual=SimpleNamespace(joint_pos=state[:,13:42],root_pos_w=state[:,:3],root_quat_wxyz=state[:,3:7],root_lin_vel_w=state[:,7:10],root_ang_vel_w=state[:,10:13],body_pos_w=pos,body_quat_wxyz=rot,body_lin_vel_w=lin,body_ang_vel_w=ang)
    target=SimpleNamespace(root_pos_w=ref.root_pos[:,0],root_quat_wxyz=targetq[:,root],root_lin_vel_w=rootlin,root_ang_vel_w=rootang,body_pos_w=targetp,body_quat_wxyz=targetq,body_lin_vel_w=targetlin,body_ang_vel_w=targetang)
    terminated=(tracking.termination_features(state,ref)>1).any(-1)
    native=masked_tracking_reward_terms(actual,target,control_names=contract.link_names,control_mask=mask,body_names=tracking.fk.body_names,specs=specs,actions=action,previous_actions=previous,joint_limits=limits,contact_force_history=torch.zeros(2,4,len(tracking.fk.body_names),3),undesired_contact_ids=torch.tensor([],dtype=torch.long),terminated=terminated)
    for name,value in native.items():torch.testing.assert_close(metrics['reward/'+name],value,atol=3e-6,rtol=3e-6,msg=name)
    expected=sum(native[n]*specs[n]['weight']*.02 for n in native)
    torch.testing.assert_close(reward,expected,atol=3e-6,rtol=3e-6)
    assert len(native)==14 and tracking.critic_feature_dim==2479
    assert tracking.reward_upper_bound()==pytest.approx(.26)
    tracking.imagined_contact_mode='legacy_predict'  # Explicit legacy contact test.
    tracking.reward_specs['undesired_contacts']=dict(weight=-.1,params={'threshold':1.})
    tracking.contact_body_names=('pelvis','torso_link')
    coverage=tracking.assert_core_coverage(ref)
    assert coverage['omitted']==[] and len(coverage['exact_native_terms'])==14
    assert coverage['approximated_contact_term']=='undesired_contacts'
    assert coverage['native_weight_std_policy_dt']['root_lin_vel_tracking_rel_ratio_exp']['weight']==2.
    _,_,all_terms=tracking.reward_and_survival(state,ref,action=action,previous_action=previous,contact_probabilities=torch.zeros(2,2))
    assert all_terms['reward/undesired_contacts'].eq(0).all()
    history=torch.zeros(2,10,93);memory=torch.zeros(2,2,29);f=tracking.critic_features(state,ref,action_memory=memory,proprio_history=history)
    assert f.shape==(2,2479)
    bad=replace(ref,root_lin_vel_world=None)
    with pytest.raises(ValueError,match='root_lin_vel_world'):tracking.reward_and_survival(state,bad,action=action,previous_action=previous)

def test_contact_expected_count_weight_and_hard_alive_forward(robot):
    _,model,names=robot;contract=TrajectoryContract(joint_names=names)
    specs={'undesired_contacts':dict(weight=-.1,params={'threshold':1.}), 'is_alive':dict(weight=1.,params={})}
    tracking=DifferentiableTracking(model,contract,torch.zeros(29),specs,contact_body_names=('pelvis','torso_link'), imagined_contact_mode='legacy_predict')
    state=torch.zeros(1,71);state[:,2]=.8;state[:,3]=1
    p,q=tracking.fk(state);ref=TrackingReference(state[:,None,:3].repeat(1,10,1),p[:,None,tracking.link_ids].repeat(1,10,1,1),q[:,None,tracking.link_ids].repeat(1,10,1,1))
    probs=torch.tensor([[.2,.8]],requires_grad=True)
    reward,survival,terms=tracking.reward_and_survival(state,ref,contact_probabilities=probs)
    torch.testing.assert_close(terms['reward/undesired_contacts'],torch.ones(1))
    torch.testing.assert_close(terms['reward/is_alive'],torch.ones(1))
    torch.testing.assert_close(torch.autograd.grad(reward.sum(),probs)[0],torch.full_like(probs,-.1*.02))
    bad=replace(ref,root_pos=ref.root_pos+torch.tensor([0.,0.,1.]),link_pos=ref.link_pos+torch.tensor([0.,0.,1.]))
    _,_,failed=tracking.reward_and_survival(state,bad,contact_probabilities=probs)
    assert failed['reward/is_alive'].item()==0
    with pytest.raises(ValueError,match='per-body probabilities'):tracking.reward_and_survival(state,ref)

@pytest.mark.parametrize('enabled', [False, True])
def test_native_contact_labels_are_legacy_only_but_real_penalty_uses_all_history(enabled):
    from holomotion.src.algo.mbrl.collection.native_tracking_adapter import MBRLTrackingLifecycle
    obj=MBRLTrackingLifecycle.__new__(MBRLTrackingLifecycle)
    obj.contact_prediction_enabled=enabled;obj.objective='saved_native'
    obj.reward_specs={'undesired_contacts':dict(weight=-.1,params={'threshold':1.})}
    obj.control_names=('pelvis',);obj.command=SimpleNamespace(link_mask=torch.ones(1,1))
    pose=torch.tensor([[0.,0.,.8,1.,0.,0.,0.]])
    obj.runtime=SimpleNamespace(adapter=SimpleNamespace(root_link_pose_from_qpos=lambda:pose,root_link_velocity_from_qpos_qvel=lambda:torch.zeros(1,6)))
    robot=SimpleNamespace(joint_pos=torch.zeros(1,29),joint_vel=torch.zeros(1,29),env_origins=torch.zeros(1,3))
    history=torch.zeros(1,3,3,3);history[0,0,0,0]=2;history[0,2,1,0]=.5;history[0,1,2,:2]=.8
    terms=obj._calculate_rewards(robot,SimpleNamespace(),body_names=('pelvis','torso_link','left_knee_link'),specs=obj.reward_specs,actions=torch.zeros(1,29),previous_actions=torch.zeros(1,29),joint_limits=torch.tensor([[-1.,1.]]*29),contact_force_history=history,undesired_contact_ids=torch.tensor([0,1,2]),terminated=torch.zeros(1,dtype=torch.bool))
    if enabled:
        torch.testing.assert_close(obj.last_contact_labels,torch.tensor([[1.,0.,1.]]))
        assert obj.contact_label_history_length==3
    else:
        assert not hasattr(obj, 'last_contact_labels') and not hasattr(obj, 'contact_label_history_length')
    assert terms['undesired_contacts'].item()==2

def test_legacy_contact_prior_uses_all_envs_and_state_mse_gate_excludes_bce():
    from holomotion.src.algo.mbrl.runner import GPUSequenceReplay,validate_world_model
    from holomotion.src.models.world_model import DifferentiableWorldModel
    from holomotion.src.models.world_model import WorldModelConfig
    replay=GPUSequenceReplay(12,5,'cpu',contact_body_names=('pelvis','torso_link'))
    for step in range(10):
        state=torch.zeros(5,71);state[:,2]=.8;state[:,3]=1
        labels=torch.full((5,2),float(step%2));labels[0,0]=1
        replay.add(dict(state=state,post_state=state,action=torch.zeros(5,29),action_history=torch.zeros(5,2,29),proprio_history=torch.zeros(5,10,93),history_valid=torch.ones(5,dtype=torch.bool),valid=torch.ones(5,dtype=torch.bool),terminated=torch.zeros(5,dtype=torch.bool),truncated=torch.zeros(5,dtype=torch.bool),mode=torch.zeros(5,dtype=torch.long),contact_labels=labels))
    wm=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(8,),contact_hidden_dims=(8,),contact_body_names=replay.contact_body_names, contact_prediction_enabled=True))
    fit_world_model_normalizers(wm,*replay.normalizer_inputs(),contact_labels=replay.normalizer_contact_labels())
    torch.testing.assert_close(wm.contact_prior,torch.tensor([.6,.5]));assert wm.contact_prior_count.item()==50
    result=validate_world_model(wm,replay,dict(wm_horizon=4,horizon=4,wm_validation_batches=2,wm_validation_batch_size=16))
    assert result['passed'] and result['contact_supervision_gate_passed']
    assert result['horizon_4']['model_mse']==0
    contact=result['horizon_4']['contact'];assert contact['contact_bce']>.6
    assert contact['heldout_negative_labels_by_body'][0]>0 and set(contact['heldout_both_classes_body_names'])=={'pelvis','torso_link'}
    assert result['independent_heldout'] is False
    assert contact['one_step_real_both_classes'] is not None

def test_contact_actor_path_uses_pre_state_action_memory_for_next_reward(robot):
    from holomotion.src.models.policies.flow.dit import JointStateActionDiT
    from holomotion.src.models.policies.flow.dit import DiTConfig
    from holomotion.src.models.world_model import DifferentiableWorldModel
    from holomotion.src.models.world_model import WorldModelConfig
    from holomotion.src.algo.mbrl.policy.trainer import MBRLTrainer,MBRLConfig
    _,model,names=robot;contract=TrajectoryContract(joint_names=names);torch.manual_seed(225);torch.set_num_threads(1)
    tracking=DifferentiableTracking(model,contract,torch.zeros(29),{'undesired_contacts':dict(weight=-.1,params={'threshold':1.}),'is_alive':dict(weight=1.,params={})},contact_body_names=('pelvis','torso_link'), imagined_contact_mode='legacy_predict')
    state=torch.zeros(1,71);state[:,2]=.8;state[:,3]=1;p,q=tracking.fk(state)
    ref=TrackingReference(state[:,None,:3].repeat(1,10,1),p[:,None,tracking.link_ids].repeat(1,10,1,1),q[:,None,tracking.link_ids].repeat(1,10,1,1))
    actor=JointStateActionDiT(contract,DiTConfig(width=24,depth=1,heads=3))
    wm=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(8,),contact_hidden_dims=(8,),contact_body_names=tracking.contact_body_names, contact_prediction_enabled=True))
    with torch.no_grad():wm.dynamics[-1].weight.normal_(0,.001);wm.contact_head[-1].weight.normal_(0,.01)
    original_forward=wm.forward;original_contact=wm.contact_logits;original_reward=tracking.reward_and_survival;latest={};calls=[]
    def forward(value,action,memory,context=None):
        result=original_forward(value,action,memory,context);latest.update(state=value,action=action,memory=memory,next=result);return result
    def contact(value,action,memory,context=None):
        torch.testing.assert_close(value,latest['state'],atol=0,rtol=0);torch.testing.assert_close(action,latest['action'],atol=0,rtol=0);torch.testing.assert_close(memory,latest['memory'],atol=0,rtol=0)
        result=original_contact(value,action,memory,context);latest['probs']=result.sigmoid();calls.append('contact');return result
    def reward(value,reference,step=0,**kwargs):
        torch.testing.assert_close(value,latest['next'],atol=0,rtol=0);torch.testing.assert_close(kwargs['contact_probabilities'],latest['probs'],atol=0,rtol=0);return original_reward(value,reference,step,**kwargs)
    wm.forward=forward;wm.contact_logits=contact;tracking.reward_and_survival=reward
    trainer=MBRLTrainer(actor,wm,tracking,MBRLConfig(critic_hidden_dims=(8,)))
    result=trainer.update(dict(initial_state=state,initial_history=torch.zeros(1,2,29),proprio_history=torch.zeros(1,10,93),reference=ref,noise=torch.randn(1,4,20,228)))
    assert calls==['contact']*4 and result['finite'] and result['actor_grad_norm']>0
    assert all(p.grad is None for p in wm.parameters())
