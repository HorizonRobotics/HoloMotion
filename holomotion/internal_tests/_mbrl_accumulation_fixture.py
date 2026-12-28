"""Synthetic trainer and replay helpers for retained internal execution checks."""
from dataclasses import fields, replace
import importlib.util
from pathlib import Path

import torch

from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.algo.mbrl.motion_tracking.tracking_task import DifferentiableTracking, TrackingReference
from holomotion.src.models.policies.flow.dit import DiTConfig
from holomotion.src.models.policies.flow.dit import JointStateActionDiT
from holomotion.src.algo.mbrl.policy.trainer import MBRLConfig, MBRLTrainer
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig


class NoDistributed:
    is_available = staticmethod(lambda: False)
    is_initialized = staticmethod(lambda: False)


def robot():
    spec = importlib.util.spec_from_file_location('accumulation_geometry', Path(__file__).parent.parent / 'tests' / 'test_training_smoke.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result.robot.__wrapped__()


def make_trainer(accumulation=1, *, critic=True, horizon=2, distributed=None,
                 trainer_class=MBRLTrainer, config_class=MBRLConfig):
    torch.manual_seed(731)
    _, model, names = robot()
    contract = TrajectoryContract(joint_names=names,
        link_names=tuple(n.replace('ankle_pitch_link', 'ankle_roll_link') for n in TrajectoryContract().link_names))
    specs = {
        'global_keybodylink_pos_tracking_l2_exp': dict(weight=1., params=dict(std=.3, keybody_names=contract.link_names)),
        'root_rel_keybodylink_rot_tracking_l2_exp': dict(weight=1., params=dict(std=.5, keybody_names=contract.link_names)),
        'global_body_rotation_tracking_exp': dict(weight=1., params=dict(std=.6, body_names=contract.link_names)),
        'root_pos_xy_tracking_exp': dict(weight=1., params=dict(std=.3)),
        'root_pos_rel_z_tracking_exp': dict(weight=.5, params=dict(std=.2)),
        'anchor_height_tracking_exp': dict(weight=.5, params=dict(std=.2, anchor_body_name='pelvis')),
        'local_reward_point_body_pos_tracking_exp': dict(weight=1., params=dict(std=.3,
            reward_point_body=['torso_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link', 'left_ankle_roll_link', 'right_ankle_roll_link'],
            reward_point_body_offset=[[0., 0., 0.]] * 5, point_weights=[1.] * 5)),
        'action_rate_l2': dict(weight=-.1, params={}), 'is_alive': dict(weight=1., params={}),
        'root_lin_vel_tracking_rel_ratio_exp': dict(weight=2., params=dict(std=1., eps=.1)),
        'root_ang_vel_tracking_rel_ratio_exp': dict(weight=2., params=dict(std=1., eps=.1)),
        'global_keybodylink_lin_vel_tracking_l2_exp': dict(weight=1., params=dict(std=1., keybody_names=contract.link_names)),
        'global_keybodylink_ang_vel_tracking_l2_exp': dict(weight=1., params=dict(std=2., keybody_names=contract.link_names)),
        'joint_pos_limits': dict(weight=-10., params={}),
        'undesired_contacts': dict(weight=-.1, params={'threshold': 1.})}
    tracking = DifferentiableTracking(model, contract, torch.zeros(29), specs,
        joint_limits=torch.tensor([[-1., 1.]] * 29), contact_body_names=('pelvis', 'torso_link'), imagined_contact_mode='legacy_predict').float()
    actor = JointStateActionDiT(contract, DiTConfig(width=24, depth=1, heads=3)).float()
    with torch.no_grad():
        actor.output_projection.weight.normal_(0, .02)
    wm = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,), contact_hidden_dims=(8,),
        contact_body_names=tracking.contact_body_names, contact_prediction_enabled=True)).float()
    torch.nn.init.normal_(wm.dynamics[-1].weight, std=.002)
    kwargs = dict(horizon=horizon, critic_enabled=critic, critic_target_mode='ema' if critic else 'none',
        critic_hidden_dims=(12,), bc_coef=0., anchor_coef=0., max_grad_norm=100., actor_accumulation_steps=accumulation)
    kwargs = {k: v for k, v in kwargs.items() if k in {field.name for field in fields(config_class)}}
    trainer = trainer_class(actor, wm, tracking, config_class(**kwargs), distributed=distributed)
    with torch.no_grad():
        if trainer.critic is not None:
            trainer.critic.network[-1].weight.normal_(0, .01)
            trainer.critic.network[-1].bias.fill_(.1)
        trainer.actor.output_projection.bias.add_(.003)
    return trainer


def make_batch(trainer, count=4):
    generator = torch.Generator().manual_seed(732)
    state = torch.randn(count, 71, generator=generator, dtype=torch.float32) * .01
    state[:, 2] = .8; state[:, 3:7] = torch.tensor([1., 0., 0., 0.])
    frames = trainer.config.horizon + 6
    p, q, lin, ang = trainer.tracking.fk(state, return_velocities=True)
    expand = lambda x: x[:, None].repeat(1, frames, *([1] * (x.ndim-1)))
    ref = TrackingReference(expand(state[:, :3]) + .01,
        expand(p[:, trainer.tracking.link_ids]) + .01, expand(q[:, trainer.tracking.link_ids]),
        mask=torch.ones(count, 14), valid=torch.ones(count, frames, dtype=torch.bool),
        root_lin_vel_world=expand(state[:, 7:10]), root_ang_vel_world=expand(state[:, 10:13]),
        link_lin_vel_world=expand(lin[:, trainer.tracking.link_ids]), link_ang_vel_world=expand(ang[:, trainer.tracking.link_ids]))
    h = trainer.config.horizon
    return dict(initial_state=state, initial_history=torch.zeros(count, 2, 29, dtype=torch.float32),
        proprio_history=torch.randn(count, 10, 93, generator=generator, dtype=torch.float32) * .01,
        reference=ref, noise=torch.randn(count, h, 20, 228, generator=generator, dtype=torch.float32),
        actions=torch.randn(count, h, 29, generator=generator, dtype=torch.float32) * .1,
        valid=torch.ones(count, h, dtype=torch.bool), bc_valid=torch.ones(count, h, dtype=torch.bool))


def subset(batch, ids):
    def take(value):
        if isinstance(value, torch.Tensor):
            return value[ids].clone()
        if isinstance(value, TrackingReference):
            return replace(value, **{f.name: take(getattr(value, f.name)) for f in fields(value)
                if isinstance(getattr(value, f.name), torch.Tensor)})
        return value
    return {key: take(value) for key, value in batch.items()}
