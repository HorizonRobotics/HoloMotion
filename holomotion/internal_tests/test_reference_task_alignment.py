"""Reward/body/noise/context contracts on a synthetic model; no real rollout."""
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import importlib.util
import pytest
import torch
from holomotion.src.algo.mbrl.motion_tracking.tracking_task import DifferentiableTracking,TrackingReference
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.core.math.quaternion_wxyz import quat_exp
from holomotion.src.algo.mbrl.collection.physics_context import MeasuredPhysicsContext33

@pytest.fixture(scope='module')
def robot():
    p=Path(__file__).parent.parent / 'tests' / 'test_training_smoke.py'
    spec=importlib.util.spec_from_file_location('geometry_oracle',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.robot.__wrapped__()

def task(robot):
    _,model,names=robot
    contract=TrajectoryContract(joint_names=names,link_names=tuple(n.replace('ankle_pitch_link','ankle_roll_link') for n in TrajectoryContract().link_names))
    reward_points=tuple(n.replace('ankle_roll_link','ankle_pitch_link') for n in contract.link_names)
    specs={'global_keybodylink_pos_tracking_l2_exp':dict(weight=1.,params=dict(std=.3,keybody_names=reward_points)),
           'root_pos_xy_tracking_exp':dict(weight=1.,params=dict(std=.3))}
    tr=DifferentiableTracking(model,contract,torch.zeros(29),specs,reward_masking=False)
    s=torch.zeros(3,71);s[:,2]=.8;s[:,3]=1
    pos,rot=tr.fk(s);ids=tr.link_ids;extra=tr.required_reference_link_names();extraids=tr.fk.indices(extra);frames=6
    target=pos.clone();target[:,tr.fk.indices(['left_ankle_pitch_link'])[0],0]+=.2
    ref=TrackingReference(root_pos=s[:,:3,None].transpose(1,2).expand(-1,frames,-1),
        link_pos=target[:,None,ids].expand(-1,frames,-1,-1),link_quat_wxyz=rot[:,None,ids].expand(-1,frames,-1,-1),
        mask=torch.ones(3,14),valid=torch.ones(3,frames,dtype=torch.bool),
        reward_link_pos=target[:,None,extraids].expand(-1,frames,-1,-1),
        reward_link_quat_wxyz=rot[:,None,extraids].expand(-1,frames,-1,-1),reward_link_names=extra)
    return tr,s,ref

def test_saved_native_reward_uses_original_pitch_points_independent_of_actor_mask(robot):
    tr,s,ref=task(robot);reward,_,_=tr.reward_and_survival(s,ref)
    mask=torch.zeros_like(ref.mask)
    for name in ['pelvis','left_wrist_yaw_link','right_wrist_yaw_link']:mask[:,tr.contract.link_names.index(name)]=1
    sparse,_,_=tr.reward_and_survival(s,replace(ref,mask=mask))
    torch.testing.assert_close(reward,sparse,atol=0,rtol=0)
    expected=(torch.exp(torch.tensor(-(.2**2/14)/.3**2))+1)*.02
    torch.testing.assert_close(reward,expected.expand_as(reward),atol=1e-7,rtol=1e-6)
    assert 'left_ankle_pitch_link' in tr.required_reference_link_names()
    assert 'left_ankle_roll_link' in tr.contract.link_names

def test_survival_has_no_extra_world_point_or_xy_gradient(robot):
    tr,s,ref=task(robot);_,baseline,_=tr.reward_and_survival(s,ref)
    shifted=s.clone();shifted[:,0]+=2;shifted.requires_grad_()
    _,survival,_=tr.reward_and_survival(shifted,ref)
    torch.testing.assert_close(survival,baseline,atol=0,rtol=0)
    gradient=torch.autograd.grad(survival.sum(),shifted)[0]
    assert gradient[:,:2].eq(0).all() and torch.isfinite(gradient).all()

def test_imagined_noise_uses_saved_ranges_without_corrupting_true_state(robot):
    tr,s,ref=task(robot);before=s.clone();clean,clean_cmd=tr.actor_inputs(s,torch.zeros(3,29),ref)
    tr.configure_actor_observation_noise(dict(proprio_noise=dict(dof_pos=dict(n_min=-.01,n_max=.01)),command_noise=dict(enabled=False)))
    torch.manual_seed(872);x=s.clone().requires_grad_();noisy,commands=tr.imagined_actor_inputs(x,torch.zeros(3,29),ref)
    assert not torch.equal(noisy[:,6:35],clean[:,6:35])
    assert (noisy[:,6:35]-clean[:,6:35]).abs().max()<=.01
    torch.testing.assert_close(commands,clean_cmd,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(s,before,atol=0,rtol=0)
    gradient=torch.autograd.grad(noisy.square().sum()+commands.square().sum(),x)[0]
    assert torch.isfinite(gradient).all()

def test_measured_xi_reads_actual_defaults_and_com_without_randomization():
    n=3;nominal=torch.zeros(n,29);default=nominal+torch.arange(n)[:,None]*.001
    ipos=torch.zeros(n,1,3);ipos[:,0,0]=torch.tensor([0.,.01,-.02])
    sim=SimpleNamespace(mj_model=SimpleNamespace(geom_type=[0]),model=SimpleNamespace(geom_friction=torch.tensor([[[.7,.1,.1]]]),body_ipos=ipos),get_default_field=lambda name:torch.zeros(1,3))
    rt=SimpleNamespace(num_envs=n,default=default,nominal_default=nominal,sim=sim,domain_randomization=None,
        robot=SimpleNamespace(body_names=['torso_link'],indexing=SimpleNamespace(body_ids=torch.tensor([0]))))
    getter=MeasuredPhysicsContext33(rt);rng=torch.random.get_rng_state();xi=getter()
    assert torch.equal(rng,torch.random.get_rng_state()) and xi.shape==(n,33)
    torch.testing.assert_close(xi[:,0],torch.full((n,),.7));torch.testing.assert_close(xi[:,1:30],default)
    torch.testing.assert_close(xi[:,30:],ipos[:,0]);assert getter.receipt()['randomization_added_by_adapter'] is False


def test_observation_noise_restore_does_not_shadow_inherited_link_config():
    from copy import deepcopy
    from omegaconf import OmegaConf
    from holomotion.src.algo.mbrl.collection.physics_profile import restore_saved_observation_noise
    source = {'domain_rand': {'obs_noise': {'enabled': True}},
        'link_observation': {'link_names': ['pelvis'], 'mask': {'mode_candidates': {'full': ['pelvis']}},
            'proprio_noise': {'dof_pos': {'n_min': -.01, 'n_max': .01}},
            'command_noise': {'enabled': True}},
        'env': {'config': {'domain_rand': {'obs_noise': {'enabled': True}}}}}
    fixed = deepcopy(source)
    fixed['link_observation']['proprio_noise'] = {}
    fixed['link_observation']['command_noise'] = {'enabled': False}
    cfg = OmegaConf.create(fixed)
    restore_saved_observation_noise(cfg, OmegaConf.create(source))
    assert 'link_observation' not in cfg.env.config
    assert OmegaConf.to_container(cfg.link_observation) == source['link_observation']
    # Mirrors both branches of native prepare_inputs, preserving inherited masks.
    cfg.link_observation.mask.mode_candidates = {'smoke': ['pelvis']}
    if 'link_observation' in cfg.env.config:
        cfg.env.config.link_observation.mask.mode_candidates = {'smoke': ['pelvis']}
    assert cfg.link_observation.link_names == ['pelvis']
    # A child with a complete local section keeps all non-noise fields too.
    cfg.env.config.link_observation = deepcopy(source['link_observation'])
    cfg.env.config.link_observation.command_noise.enabled = False
    restore_saved_observation_noise(cfg, OmegaConf.create(source))
    assert OmegaConf.to_container(cfg.env.config.link_observation) == source['link_observation']
