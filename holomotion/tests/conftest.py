"""Shared synthetic CPU fixtures for public HoloMotion tests."""
from __future__ import annotations

from dataclasses import fields, replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from holomotion.src.algo.mbrl.motion_tracking.tracking_task import (
    DifferentiableTracking,
    TrackingReference,
)
from holomotion.src.algo.mbrl.policy.trainer import MBRLConfig, MBRLTrainer
from holomotion.src.core.math.quaternion_wxyz import quat_rotate
from holomotion.src.core.representation.trajectory_contract import (
    TrajectoryContract,
)
from holomotion.src.evaluation.humantracker.adapters import PolicyBridge
from holomotion.src.models.policies.flow.baselines.mlp import (
    MLPConfig,
    MLPTracker,
)
from holomotion.src.models.policies.flow.dit import (
    DiTConfig,
    JointStateActionDiT,
)
from holomotion.src.models.world_model import (
    DifferentiableWorldModel,
    WorldModelConfig,
)


def make_flat_dr_world_model():
    model = DifferentiableWorldModel(
        WorldModelConfig(
            context_dim=122,
            reference_semantics=True,
            prediction_mode="official_gencoord",
            simulation_decimation=4,
            hidden_dims=(16,),
            collection_dynamics_adaptation=True,
        )
    )
    model.configure_collection_actuation(
        torch.linspace(-0.1, 0.1, 29), torch.full((29,), 0.25)
    )
    return model


class NoDistributed:
    is_available = staticmethod(lambda: False)
    is_initialized = staticmethod(lambda: False)


def synthetic_episode(contract=None, length=40):
    c = contract or TrajectoryContract()
    state = np.zeros((length, c.state_dim), np.float32)
    state[:, 2] = 0.8
    identity = np.array([1, 0, 0, 0, 0, 1], np.float32)
    state[:, 3:9] = identity
    state[:, 73:].reshape(length, c.num_links, 9)[..., 3:] = identity
    command = np.zeros((length, c.command_frames, c.num_links, 9), np.float32)
    command[..., 3:] = identity
    qpos = np.zeros((length, 7 + c.num_actions), np.float32)
    qpos[:, 2:4] = [0.8, 1]
    return dict(
        proprio=np.zeros((length, c.proprio_dim), np.float32),
        state=state,
        teacher_action=np.zeros((length, c.num_actions), np.float32),
        executed_action=np.zeros((length, c.num_actions), np.float32),
        command_values=command,
        command_offsets=np.tile(np.arange(1, 6, dtype=np.float32), (length, 1)),
        command_valid=np.ones((length, 5), np.float32),
        reference_height=np.full(length, 0.8, np.float32),
        locomotion_eligible=np.ones(length, bool),
        terminated=np.zeros(length, bool),
        truncated=np.zeros(length, bool),
        qpos=qpos,
        qvel=np.zeros((length, 6 + c.num_actions), np.float32),
    )


def make_mbrl_trainer(
    robot_tuple,
    accumulation=1,
    *,
    critic=True,
    horizon=2,
    distributed=None,
    trainer_class=MBRLTrainer,
    config_class=MBRLConfig,
):
    torch.manual_seed(731)
    _, model, names = robot_tuple
    contract = TrajectoryContract(
        joint_names=names,
        link_names=tuple(
            n.replace("ankle_pitch_link", "ankle_roll_link")
            for n in TrajectoryContract().link_names
        ),
    )
    specs = {
        "global_keybodylink_pos_tracking_l2_exp": dict(
            weight=1.0, params=dict(std=0.3, keybody_names=contract.link_names)
        ),
        "root_rel_keybodylink_rot_tracking_l2_exp": dict(
            weight=1.0, params=dict(std=0.5, keybody_names=contract.link_names)
        ),
        "global_body_rotation_tracking_exp": dict(
            weight=1.0, params=dict(std=0.6, body_names=contract.link_names)
        ),
        "root_pos_xy_tracking_exp": dict(weight=1.0, params=dict(std=0.3)),
        "root_pos_rel_z_tracking_exp": dict(weight=0.5, params=dict(std=0.2)),
        "anchor_height_tracking_exp": dict(
            weight=0.5, params=dict(std=0.2, anchor_body_name="pelvis")
        ),
        "local_reward_point_body_pos_tracking_exp": dict(
            weight=1.0,
            params=dict(
                std=0.3,
                reward_point_body=[
                    "torso_link",
                    "left_wrist_yaw_link",
                    "right_wrist_yaw_link",
                    "left_ankle_roll_link",
                    "right_ankle_roll_link",
                ],
                reward_point_body_offset=[[0.0, 0.0, 0.0]] * 5,
                point_weights=[1.0] * 5,
            ),
        ),
        "action_rate_l2": dict(weight=-0.1, params={}),
        "is_alive": dict(weight=1.0, params={}),
        "root_lin_vel_tracking_rel_ratio_exp": dict(
            weight=2.0, params=dict(std=1.0, eps=0.1)
        ),
        "root_ang_vel_tracking_rel_ratio_exp": dict(
            weight=2.0, params=dict(std=1.0, eps=0.1)
        ),
        "global_keybodylink_lin_vel_tracking_l2_exp": dict(
            weight=1.0, params=dict(std=1.0, keybody_names=contract.link_names)
        ),
        "global_keybodylink_ang_vel_tracking_l2_exp": dict(
            weight=1.0, params=dict(std=2.0, keybody_names=contract.link_names)
        ),
        "joint_pos_limits": dict(weight=-10.0, params={}),
        "undesired_contacts": dict(weight=-0.1, params={"threshold": 1.0}),
    }
    tracking = DifferentiableTracking(
        model,
        contract,
        torch.zeros(29),
        specs,
        joint_limits=torch.tensor([[-1.0, 1.0]] * 29),
        contact_body_names=("pelvis", "torso_link"),
        imagined_contact_mode="legacy_predict",
    ).float()
    actor = JointStateActionDiT(
        contract, DiTConfig(width=24, depth=1, heads=3)
    ).float()
    with torch.no_grad():
        actor.output_projection.weight.normal_(0, 0.02)
    wm = DifferentiableWorldModel(
        WorldModelConfig(
            hidden_dims=(16,),
            contact_hidden_dims=(8,),
            contact_body_names=tracking.contact_body_names,
            contact_prediction_enabled=True,
        )
    ).float()
    torch.nn.init.normal_(wm.dynamics[-1].weight, std=0.002)
    kwargs = dict(
        horizon=horizon,
        critic_enabled=critic,
        critic_target_mode="ema" if critic else "none",
        critic_hidden_dims=(12,),
        bc_coef=0.0,
        anchor_coef=0.0,
        max_grad_norm=100.0,
        actor_accumulation_steps=accumulation,
    )
    kwargs = {
        k: v for k, v in kwargs.items() if k in {f.name for f in fields(config_class)}
    }
    trainer = trainer_class(
        actor, wm, tracking, config_class(**kwargs), distributed=distributed
    )
    with torch.no_grad():
        if trainer.critic is not None:
            trainer.critic.network[-1].weight.normal_(0, 0.01)
            trainer.critic.network[-1].bias.fill_(0.1)
        trainer.actor.output_projection.bias.add_(0.003)
    return trainer


def make_mbrl_batch(trainer, count=4):
    generator = torch.Generator().manual_seed(732)
    state = torch.randn(count, 71, generator=generator, dtype=torch.float32) * 0.01
    state[:, 2] = 0.8
    state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    frames = trainer.config.horizon + 6
    p, q, lin, ang = trainer.tracking.fk(state, return_velocities=True)
    expand = lambda x: x[:, None].repeat(1, frames, *([1] * (x.ndim - 1)))
    ref = TrackingReference(
        expand(state[:, :3]) + 0.01,
        expand(p[:, trainer.tracking.link_ids]) + 0.01,
        expand(q[:, trainer.tracking.link_ids]),
        mask=torch.ones(count, 14),
        valid=torch.ones(count, frames, dtype=torch.bool),
        root_lin_vel_world=expand(state[:, 7:10]),
        root_ang_vel_world=expand(state[:, 10:13]),
        link_lin_vel_world=expand(lin[:, trainer.tracking.link_ids]),
        link_ang_vel_world=expand(ang[:, trainer.tracking.link_ids]),
    )
    h = trainer.config.horizon
    return dict(
        initial_state=state,
        initial_history=torch.zeros(count, 2, 29, dtype=torch.float32),
        proprio_history=torch.randn(
            count, 10, 93, generator=generator, dtype=torch.float32
        )
        * 0.01,
        reference=ref,
        noise=torch.randn(count, h, 20, 228, generator=generator, dtype=torch.float32),
        actions=torch.randn(count, h, 29, generator=generator, dtype=torch.float32)
        * 0.1,
        valid=torch.ones(count, h, dtype=torch.bool),
        bc_valid=torch.ones(count, h, dtype=torch.bool),
    )


# --- From state_fixtures.py ---


def terminal_state71(terminal):
    """Convert the preserved pre-reset RobotState slice, with its own origins."""
    angular = terminal.get("root_ang_vel_w")
    if angular is None:
        angular = quat_rotate(terminal["root_quat_wxyz"], terminal["root_ang_vel_local"])
    return torch.cat((terminal["root_pos_w"] - terminal["env_origins"],
                      terminal["root_quat_wxyz"], terminal["root_lin_vel_w"], angular,
                      terminal["joint_pos"], terminal["joint_vel"]), -1)



# --- From humantracker_fixtures.py ---
def atomic(count=1):
    return dict(
        actor_projected_gravity=torch.tensor([[0.0, 0.0, -1.0]]).repeat(
            count, 1
        ),
        actor_rel_robot_root_ang_vel=torch.zeros(count, 3),
        actor_dof_pos=torch.zeros(count, 29),
        actor_dof_vel=torch.zeros(count, 29),
        actor_last_action=torch.zeros(count, 29),
        actor_link_target_pos=torch.zeros(count, 5, 42),
        actor_link_target_rot6d=torch.zeros(count, 5, 84),
        actor_link_link_mask=torch.ones(count, 14),
        actor_link_time_offsets=torch.arange(1, 6).repeat(count, 1),
        actor_link_time_valid=torch.ones(count, 5),
        actor_link_reference_height=torch.full((count, 1), 0.8),
    )


def bridge_fixture(*, bridge_class=PolicyBridge):
    from holomotion.src.core.representation.trajectory_contract import (
        TrajectoryContract,
    )
    from holomotion.src.models.policies.flow.baselines.mlp import MLPTracker
    from holomotion.src.models.policies.flow.baselines.mlp import MLPConfig

    contract = TrajectoryContract(
        joint_names=tuple("joint_" + str(i) for i in range(29))
    ).shortened(5)
    actor = MLPTracker(
        contract, MLPConfig(width=8, depth=1, command_dropout=0.0)
    ).eval()
    with torch.no_grad():
        actor.output_projection.bias.fill_(0.02)
    source = list(contract.joint_names)
    official = source[::-1]
    seen = []

    def observe(state, actions, step):
        value = atomic()
        value["actor_dof_pos"].fill_(step * 0.01)
        value["actor_last_action"] = torch.tensor(actions)[None]
        seen.append((step, actions.copy()))
        return value

    observe.command = SimpleNamespace(link_mask=torch.ones(1, 14))
    bridge = bridge_class(
        actor=actor,
        contract=contract,
        atomic_observer=observe,
        source_names=source,
        official_names=official,
        default=np.arange(29) * 0.01,
        scale=np.full(29, 0.25),
        kp=np.arange(29) + 10.0,
        kd=np.arange(29) + 1.0,
        clip_actions=100.0,
        flow_steps=5,
        seed=0,
    )
    return bridge, seen
