"""Autograd-safe G1 FK, canonical Actor observations, and native-aligned rewards.

State71 follows world_model.py: world root xyz/WXYZ, world linear/angular
velocity, teacher-order q29/qvel29. Quaternions are WXYZ and positions metres.
The shared MuJoCo FK lives in motion_tracking.kinematics. Individual
objectives and soft survival weights live in tracking_rewards.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.utils.tensor_checks import require_tensor, static_indices, static_tensor, capture_safe_prod
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.core.math.quaternion_wxyz import quat_conjugate
from holomotion.src.core.math.quaternion_wxyz import quat_exp
from holomotion.src.core.math.quaternion_wxyz import quat_multiply
from holomotion.src.core.math.quaternion_wxyz import quat_rotate
from holomotion.src.core.math.quaternion_wxyz import unit_quaternion
from holomotion.src.core.representation.link_observation.link_observation import LinkObservationInput
from holomotion.src.core.representation.link_observation.link_observation import build_link_observation
from holomotion.src.core.representation.link_observation.link_observation import quat_to_rot6d_xz_wxyz


from holomotion.src.core.kinematics.mujoco_fk import TorchMujocoFK
from holomotion.src.algo.mbrl.motion_tracking.tracking_rewards import (
    REWARD_FUNCTIONS, prepare_reward_context, compute_survival, compute_reward_terms,
)


@dataclass(frozen=True)
class TrackingReference:
    """GPU reference sequence; frame zero is current, never future aligned.

    Main poses have F >= imagination_horizon+6, L=14 in contract link order.
    Optional named reward-only bodies are independent of the Actor link order;
    their poses and velocities never enter actor_inputs().
    """
    root_pos: torch.Tensor  # [B,F,3]
    link_pos: torch.Tensor  # [B,F,14,3]
    link_quat_wxyz: torch.Tensor  # [B,F,14,4]
    valid: torch.Tensor | None = None  # [B,F]
    mask: torch.Tensor | None = None  # [B,14], pelvis-only or 3/5/14-link mode
    reward_link_pos: torch.Tensor | None = None  # [B,F,R,3]
    reward_link_quat_wxyz: torch.Tensor | None = None  # [B,F,R,4]
    reward_link_names: tuple[str, ...] = ()
    root_lin_vel_world: torch.Tensor | None = None  # [B,F,3], native temporal kinematics
    root_ang_vel_world: torch.Tensor | None = None  # [B,F,3]
    link_lin_vel_world: torch.Tensor | None = None  # [B,F,14,3], native HDF5 FK
    link_ang_vel_world: torch.Tensor | None = None  # [B,F,14,3]
    reward_link_lin_vel_world: torch.Tensor | None = None  # [B,F,R,3]
    reward_link_ang_vel_world: torch.Tensor | None = None  # [B,F,R,3]

    def validate(self, batch, required_frames, links=14):
        frames = self.root_pos.shape[1]
        if self.root_pos.shape != (batch, frames, 3) or frames < required_frames:
            raise ValueError('Reference must contain current plus all future frames')
        if self.link_pos.shape != (batch, frames, links, 3):
            raise ValueError('Reference link positions must use contract order')
        if self.link_quat_wxyz.shape != (batch, frames, links, 4):
            raise ValueError('Reference link quaternions must be WXYZ')
        if self.valid is not None and self.valid.shape != (batch, frames):
            raise ValueError('Reference validity must be [B,F]')
        if self.mask is not None:
            if self.mask.shape != (batch, links):
                raise ValueError('Link-mode mask must be binary [B,14]')
            require_tensor(((self.mask == 0) | (self.mask == 1)).all(), 'Link-mode mask must be binary [B,14]')
            counts = self.mask.sum(-1)
            require_tensor((((counts == 1) & (self.mask[:, 0] == 1)) | (counts == 3) | (counts == 5) | (counts == 14)).all(),
                'Only pelvis-only and 3/5/14-link modes are enabled')
        if self.reward_link_names:
            count = len(self.reward_link_names)
            if self.reward_link_pos is None or self.reward_link_pos.shape != (batch, frames, count, 3):
                raise ValueError('Reward-only link positions missing or incompatible')
            if self.reward_link_quat_wxyz is None or self.reward_link_quat_wxyz.shape != (batch, frames, count, 4):
                raise ValueError('Reward-only link quaternions missing or incompatible')
        for name in ('root_lin_vel_world', 'root_ang_vel_world'):
            value = getattr(self, name)
            if value is not None and value.shape != (batch, frames, 3):
                raise ValueError('Native reference root velocity must be [B,F,3]: ' + name)
        for name in ('link_lin_vel_world', 'link_ang_vel_world'):
            value = getattr(self, name)
            if value is not None and value.shape != (batch, frames, links, 3):
                raise ValueError('Native reference link velocity must be [B,F,14,3]: ' + name)
        for name in ('reward_link_lin_vel_world', 'reward_link_ang_vel_world'):
            value = getattr(self, name)
            if value is not None and value.shape != (batch, frames, len(self.reward_link_names), 3):
                raise ValueError('Native extra-link velocity shape mismatch: ' + name)
        return self




class DifferentiableTracking(nn.Module):
    """Use existing command builder; world-position privilege is reward/critic only.

    Soft continuation uses reference-relative root height and tilt only.
    World-point and joint-velocity failure features remain available to the
    alive reward and Critic; they do not add imagined-survival factors.
    Unsupported native reward terms are exposed in reward_coverage().
    """
    critic_base_feature_dim = 1939  # schema3/state-history1915 + actual root rotation6 + native safety goals18
    critic_base_feature_schema_version = 4
    supported_rewards = frozenset(REWARD_FUNCTIONS)
    native_core_rewards = frozenset({'global_keybodylink_pos_tracking_l2_exp', 'root_rel_keybodylink_rot_tracking_l2_exp',
        'global_body_rotation_tracking_exp', 'root_pos_xy_tracking_exp', 'root_pos_rel_z_tracking_exp',
        'anchor_height_tracking_exp', 'local_reward_point_body_pos_tracking_exp', 'action_rate_l2', 'is_alive'})

    def __init__(self, mj_model, contract=None, default_joint_pos=None, reward_specs=None,
                 joint_names=None, *, joint_limits=None, contact_body_names=(), termination_specs=None,
                 termination_anchor_body_name=None, mask_anchor_terminations=False, policy_dt=.02, world_error_threshold=.5,
                 tilt_threshold=.8, root_height_threshold=.25, survival_temperature=.05,
                 critic_vector_frame='world', imagined_contact_mode='omit', reward_masking=True):
        super().__init__()
        if critic_vector_frame not in ('world', 'current_root_body'):
            raise ValueError('Critic vector frame must be world or current_root_body')
        if imagined_contact_mode not in ('omit', 'legacy_predict'):
            raise ValueError('imagined_contact_mode must be omit or legacy_predict')
        if type(reward_masking) is not bool:
            raise ValueError('reward_masking must be boolean')
        self.reward_masking = reward_masking
        self.imagined_contact_mode = imagined_contact_mode
        self.native_critic_observation = None
        self.critic_vector_frame = critic_vector_frame
        self.contract = (contract or TrajectoryContract()).validate()
        names = joint_names or self.contract.joint_names
        self.fk = TorchMujocoFK(mj_model, names)
        self.link_ids = self.fk.indices(self.contract.link_names)
        self.root_index = self.contract.link_names.index('pelvis')
        if default_joint_pos is None:
            raise ValueError('Actor requires native default joint positions')
        self.register_buffer('default_joint_pos', torch.as_tensor(default_joint_pos, dtype=torch.float32).detach().clone().reshape(29))
        limits = torch.empty(0) if joint_limits is None else torch.as_tensor(joint_limits, dtype=torch.float32).detach().clone()
        if limits.ndim == 3:
            if not torch.equal(limits, limits[:1].expand_as(limits)):
                raise ValueError('Fixed-physics differentiable reward requires common native soft joint limits')
            limits = limits[0]
        if limits.numel() and (limits.shape != (29, 2) or not bool(torch.isfinite(limits).all()) or not bool((limits[:, 0] < limits[:, 1]).all())):
            raise ValueError('Native soft joint limits must be finite teacher-order [29,2]')
        self.register_buffer('joint_limits', limits)
        self.contact_body_names = tuple(contact_body_names)
        if len(set(self.contact_body_names)) != len(self.contact_body_names):
            raise ValueError('Contact reward body mapping must be unique')
        self.fk.indices(self.contact_body_names)
        self.policy_dt = float(policy_dt)
        self.world_error_threshold = float(world_error_threshold)
        self.tilt_threshold = float(tilt_threshold)
        self.root_height_threshold = float(root_height_threshold)
        self.survival_temperature = float(survival_temperature)
        if min(self.policy_dt, world_error_threshold, tilt_threshold, root_height_threshold, survival_temperature) <= 0:
            raise ValueError('Reward period and termination surrogate thresholds must be positive')
        self.reward_specs = reward_specs if reward_specs is not None else {
            'global_keybodylink_pos_tracking_l2_exp': {'weight': 1., 'params': {'std': .3}},
            'root_pos_xy_tracking_exp': {'weight': 1., 'params': {'std': .3}},
            'root_pos_rel_z_tracking_exp': {'weight': 1., 'params': {'std': .2}}}
        if not isinstance(mask_anchor_terminations, bool):
            raise ValueError('mask_anchor_terminations must be an explicit bool')
        self.mask_anchor_terminations = mask_anchor_terminations
        self.termination_specs = dict(termination_specs or {})
        # Legacy constructors without an explicit task retain their original defaults.
        self.tilt_termination_enabled = termination_specs is None or 'ref_gravity_projection_far' in self.termination_specs
        self.height_termination_enabled = termination_specs is None or 'anchor_ref_z_far' in self.termination_specs
        self.termination_anchor_body_name = (termination_anchor_body_name or
            ('torso_link' if termination_specs is not None else 'pelvis'))
        world = self.termination_specs.get('global_keybodylink_pos_far', {}).get('params', {})
        position = self.reward_specs.get('global_keybodylink_pos_tracking_l2_exp', {}).get('params', {})
        self.world_position_link_names = tuple(world.get('keybody_names',
            position.get('keybody_names', self.contract.link_names)))
        if len(self.world_position_link_names) != 14 or len(set(self.world_position_link_names)) != 14:
            raise ValueError('World-position features require 14 named native links')
        self.world_error_threshold = float(world.get('threshold', self.world_error_threshold))
        self.tilt_threshold = float(self.termination_specs.get('ref_gravity_projection_far', {})
            .get('params', {}).get('threshold', self.tilt_threshold))
        self.root_height_threshold = float(self.termination_specs.get('anchor_ref_z_far', {})
            .get('params', {}).get('threshold', self.root_height_threshold))
        self.joint_velocity_limit = self.termination_specs.get('joint_vel_out_of_manual_limit', {})            .get('params', {}).get('max_velocity')
        if min(self.world_error_threshold, self.tilt_threshold, self.root_height_threshold) <= 0:
            raise ValueError('Native termination thresholds must be positive')
        if self.joint_velocity_limit is not None and self.joint_velocity_limit <= 0:
            raise ValueError('Native joint-velocity termination threshold must be positive')
        # Reject unknown physical names immediately; Actor names remain untouched.
        self.fk.indices(self.world_position_link_names)
        self.fk.indices([self.termination_anchor_body_name])
        self.fk.indices(self.required_reference_link_names())

    def _velocity_goal_layout(self):
        mapping = (
            ('root_lin_vel_tracking_rel_ratio_exp', 'root_lin_vel_world', ('pelvis',)),
            ('root_ang_vel_tracking_rel_ratio_exp', 'root_ang_vel_world', ('pelvis',)),
            ('global_keybodylink_lin_vel_tracking_l2_exp', 'link_lin_vel_world', None),
            ('global_keybodylink_ang_vel_tracking_l2_exp', 'link_ang_vel_world', None))
        result = []
        for reward, field, names in mapping:
            if reward in self._active_reward_names():
                result.append((field, tuple(names or self._reward_link_names(reward))))
        return tuple(result)

    @property
    def critic_feature_dim(self):
        if self.native_critic_observation is not None:
            return self.native_critic_observation.feature_dim
        return (self.critic_base_feature_dim - (6 if self.critic_vector_frame == 'current_root_body' else 0)
                + sum(6 * 3 * len(names) for _, names in self._velocity_goal_layout()))

    @property
    def critic_feature_schema_version(self):
        if self.critic_vector_frame == 'current_root_body':
            return 6
        return 5 if self._velocity_goal_layout() else self.critic_base_feature_schema_version

    def _reference_velocity(self, reference, field, names, step):
        value = getattr(reference, field)
        if value is None:
            raise ValueError('Active velocity reward requires native reference field: ' + field)
        if field.startswith('root_'):
            return value[:, step, None]
        extra = getattr(reference, 'reward_' + field)
        values = []
        for name in names:
            if name in self.contract.link_names:
                values.append(value[:, step, static_indices(value, self.contract.link_names.index(name))])
            elif name in reference.reward_link_names and extra is not None:
                values.append(extra[:, step, static_indices(extra, reference.reward_link_names.index(name))])
            else:
                raise ValueError('Native velocity target missing for exact body: ' + name)
        return torch.stack(values, 1)

    def _critic_vectors(self, state, vectors):
        """Express world vectors in the current full root frame without Euler angles.

        Only the Critic's symmetry-constrained schema uses this operation.
        Full quaternion rotation remains valid at vertical root orientations.
        """
        if self.critic_vector_frame == 'world':
            return vectors
        inverse = quat_conjugate(unit_quaternion(state[:, 3:7]))
        inverse = inverse.reshape((state.shape[0],) + (1,) * (vectors.ndim - 2) + (4,))
        return quat_rotate(inverse.expand(vectors.shape[:-1] + (4,)), vectors)

    def _critic_velocity_goals(self, state, reference, step):
        values = []
        for field, names in self._velocity_goal_layout():
            frames = torch.stack([self._reference_velocity(reference, field, names, index)
                                  for index in range(step, step + 6)], 1)
            visible = self.control_point_weights(reference, names)[:, None, :, None]
            if reference.valid is not None:
                visible = visible * reference.valid[:, step:step + 6, None, None].to(state)
            values.append((self._critic_vectors(state, frames) * visible).flatten(1))
        return torch.cat(values, -1) if values else state.new_empty((state.shape[0], 0))

    def _active_reward_names(self):
        return {name for name, spec in self.reward_specs.items()
                if not name.startswith('_') and float(spec.get('weight', 0)) != 0}

    def _reward_link_names(self, name):
        params = self.reward_specs[name].get('params', {})
        if name in ('action_rate_l2', 'is_alive', 'joint_pos_limits', 'undesired_contacts', 'root_pos_xy_tracking_exp', 'root_pos_rel_z_tracking_exp', 'root_lin_vel_tracking_rel_ratio_exp', 'root_ang_vel_tracking_rel_ratio_exp'):
            return ()
        if name == 'anchor_height_tracking_exp':
            return (params.get('anchor_body_name', 'pelvis'),)
        if name == 'local_reward_point_body_pos_tracking_exp':
            return tuple(params['reward_point_body'])
        return tuple(params.get('keybody_names', params.get('body_names', self.contract.link_names)))

    def required_reference_link_names(self):
        """Return reward/termination extras absent from the unchanged Actor list.

        Collector must gather these exact body names into TrackingReference's
        reward_link_{pos,quat_wxyz,names}. An ankle_roll Actor may require
        ankle_pitch reward targets; substituting a nearby link is prohibited.
        """
        names = list(self.world_position_link_names) + [self.termination_anchor_body_name]
        for name in sorted(self._active_reward_names() & self.supported_rewards):
            names.extend(self._reward_link_names(name))
        return tuple(dict.fromkeys(name for name in names if name not in self.contract.link_names))

    def _reference_poses(self, reference, names, step):
        available = list(self.contract.link_names) + list(reference.reward_link_names)
        missing = set(names) - set(available)
        if missing:
            raise ValueError('Missing exact native reference bodies: ' + ', '.join(sorted(missing)))
        position, orientation = reference.link_pos[:, step], reference.link_quat_wxyz[:, step]
        if reference.reward_link_names:
            position = torch.cat((position, reference.reward_link_pos[:, step]), 1)
            orientation = torch.cat((orientation, reference.reward_link_quat_wxyz[:, step]), 1)
        ids = [available.index(name) for name in names]
        return position[:, static_indices(position, ids)], orientation[:, static_indices(orientation, ids)]


    def configure_actor_observation_noise(self, config):
        from copy import deepcopy
        self.actor_observation_noise = deepcopy(dict(config))

    def imagined_actor_inputs(self, state, last_action, reference, step=0, *, joint_default_offset=None):
        return self.actor_inputs(state, last_action, reference, step, noisy=True,
                                 joint_default_offset=joint_default_offset)

    def actor_inputs(self, state, last_action, reference, step=0, *, noisy=False, proprio_only=False, joint_default_offset=None):
        batch = state.shape[0]
        reference.validate(batch, step + 6, self.contract.num_links)
        if state.shape != (batch, 71) or last_action.shape != (batch, 29):
            raise ValueError('Actor input expects [B,71] state and [B,29] last issued action')
        inverse = quat_conjugate(unit_quaternion(state[:, 3:7]))
        gravity = torch.zeros_like(state[:, :3]); gravity[:, 2] = -1
        default = self.default_joint_pos
        if joint_default_offset is not None:
            if joint_default_offset.shape != (batch, 29):
                raise ValueError('Per-world joint zero offsets must follow the 29-policy-joint order')
            default = default + joint_default_offset
        proprio = torch.cat((quat_rotate(inverse, gravity), quat_rotate(inverse, state[:, 10:13]),
                             state[:, 13:42] - default, state[:, 42:71], last_action), -1)
        config = getattr(self, 'actor_observation_noise', {}) if noisy else {}
        if not config:
            return proprio if proprio_only else (proprio, self.reference_commands(state, reference, step))
        from holomotion.src.core.representation.link_observation.link_observation import root_orientation_from_gravity
        chunks = list(proprio.split((3,3,29,29,29),-1))
        for index,name in enumerate(('projected_gravity','root_ang_vel','dof_pos','dof_vel','last_action')):
            bounds=config.get('proprio_noise',{}).get(name,{})
            low,high=float(bounds.get('n_min',0)),float(bounds.get('n_max',0))
            if low>high:raise ValueError('Invalid original observation noise bounds: '+name)
            if low or high:chunks[index]=chunks[index]+torch.empty_like(chunks[index]).uniform_(low,high)
        proprio=torch.cat(chunks,-1)
        if proprio_only:
            return proprio
        measured_root=root_orientation_from_gravity(state[:,3:7],chunks[0])
        commands=self.reference_commands(state,reference,step,
            measured_root_quaternion=measured_root,command_noise=config.get('command_noise'))
        return proprio,commands

    def reference_commands(self, state, reference, step=0, *, measured_root_quaternion=None, command_noise=None):
        """Existing Actor commands, shared verbatim with the Critic goal input."""
        reference.validate(state.shape[0], step + 6, self.contract.num_links)
        observation = build_link_observation(LinkObservationInput(
            reference_link_pos=reference.link_pos[:, step+1:step+6],
            reference_link_quat_wxyz=reference.link_quat_wxyz[:, step+1:step+6],
            reference_root_pos=reference.root_pos[:, step], robot_root_quat_wxyz=(state[:, 3:7] if measured_root_quaternion is None else measured_root_quaternion),
            frame_offsets=torch.arange(1, 6, device=state.device, dtype=state.dtype),
            link_mask=reference.mask,
            time_valid=None if reference.valid is None else reference.valid[:, step+1:step+6]),
            include_error_terms=False, root_link_index=self.root_index)
        if command_noise is not None:
            from holomotion.src.core.representation.link_observation.feature_noise import add_link_feature_noise
            observation=add_link_feature_noise(observation,command_noise,enabled=True)
        values = torch.cat((observation.target_pos, observation.target_rot6d), -1).flatten(-2)
        commands = torch.cat((values, observation.link_mask[:, None].expand(-1, 5, -1),
                              observation.time_offsets, observation.time_valid[..., None],
                              observation.reference_height[:, None].expand(-1, 5, -1)), -1)
        return commands

    def _poses(self, state, reference, step):
        position, orientation = self.fk(state)
        return position, orientation, reference.link_pos[:, step], reference.link_quat_wxyz[:, step]

    @staticmethod
    def _tilt(quaternion):
        vertical = torch.zeros_like(quaternion[..., :3]); vertical[..., 2] = 1
        return quat_rotate(unit_quaternion(quaternion), vertical)[..., 2]

    def control_point_weights(self, reference, names):
        """Exact body-name mask lookup; no ankle_pitch/roll aliases."""
        prototype = reference.root_pos[:, 0, 0]
        if not self.reward_masking or reference.mask is None:
            return prototype.new_ones((prototype.shape[0], len(names)))
        columns = [reference.mask[:, static_indices(reference.mask, self.contract.link_names.index(name))].to(prototype)
                   if name in self.contract.link_names else torch.zeros_like(prototype)
                   for name in names]
        return torch.stack(columns, -1)

    @staticmethod
    def _masked_mean(error, weights):
        denominator = weights.sum(-1)
        selected = torch.where(weights > 0, error, torch.zeros_like(error))
        return (selected * weights).sum(-1) / denominator.clamp_min(1e-12), denominator > 0

    def termination_features(self, state, reference, step=0, *, poses=None):
        actual, actual_quat, _, _ = self._poses(state, reference, step) if poses is None else poses
        target, _ = self._reference_poses(reference, self.world_position_link_names, step)
        ids = self.fk.indices(self.world_position_link_names)
        world_weights = self.control_point_weights(reference, self.world_position_link_names)
        point_error = (actual[:, static_indices(actual, ids)] - target).norm(dim=-1)
        error = torch.where(world_weights > 0, point_error, torch.zeros_like(point_error)).amax(-1)
        anchor = self.fk.indices([self.termination_anchor_body_name])[0]
        target_anchor, target_anchor_quat = self._reference_poses(reference, [self.termination_anchor_body_name], step)
        tilt = (self._tilt(actual_quat[:, anchor]) - self._tilt(target_anchor_quat[:, 0])).abs()
        height = (actual[:, anchor, 2] - target_anchor[:, 0, 2]).abs()
        anchor_active = (self.control_point_weights(reference, [self.termination_anchor_body_name])[:, 0]
                         if self.mask_anchor_terminations else torch.ones_like(tilt))
        tilt, height = tilt * anchor_active, height * anchor_active
        if not self.tilt_termination_enabled:
            tilt = torch.zeros_like(tilt)
        if not self.height_termination_enabled:
            height = torch.zeros_like(height)
        features = [error / self.world_error_threshold, tilt / self.tilt_threshold,
                    height / self.root_height_threshold]
        if self.joint_velocity_limit is not None:
            features.append(state[:, 42:71].abs().amax(-1) / self.joint_velocity_limit)
        return torch.stack(features, -1)

    def critic_feature_spec(self):
        """Versioned layout; original Actor and world-model schemas are unchanged."""
        if self.native_critic_observation is not None:
            return self.native_critic_observation.spec()
        blocks = [('canonical_state', 68), ('masked_current_world_position_error', 42),
                  ('privileged_root_position_error', 3), ('native_torso_safety_tilt_error', 1),
                  ('actor_control_mask', 14), ('masked_current_link_orientation_error_rot6d_xz', 84),
                  ('actor_future_reference_commands', 715),
                  ('actor_proprio_history_oldest_to_current', 930),
                  ('world_model_issued_action_memory_oldest_to_latest', 58),
                  ('actual_robot_root_rotation_rot6d_xz', 6),
                  ('native_safety_reference_current_and_future', 18)]
        if self.critic_vector_frame == 'current_root_body':
            blocks = [(name, size) for name, size in blocks if name != 'actual_robot_root_rotation_rot6d_xz']
            blocks[1] = ('masked_current_root_body_position_error', 42)
            blocks[2] = ('privileged_root_body_position_error', 3)
        blocks += [('masked_native_' + field + '_current_and_future', 6 * 3 * len(names))
                   for field, names in self._velocity_goal_layout()]
        offset, layout = 0, []
        for name, size in blocks:
            layout.append(dict(name=name, offset=offset, size=size)); offset += size
        if offset != self.critic_feature_dim:
            raise ValueError('Critic feature dimension metadata is inconsistent')
        spec = dict(schema='supermimic_critic_state_and_goals', version=self.critic_feature_schema_version,
            feature_dim=self.critic_feature_dim, blocks=layout,
            current_orientation='inverse(actual world link WXYZ) * target world link WXYZ; rotated x/z columns',
            future_frames=[1, 2, 3, 4, 5], future_command_shape=[5, 143],
            future_frame_anchor='current reference root position and current robot root WXYZ',
            future_validity='same build_link_observation and packing as Actor',
            actor_history_shape=[10, 93], action_memory_shape=[2, 29],
            history_timing='Actor history includes current state; terminal history appends s_H proprio',
            action_memory_semantics='issued clipped normalized actions, oldest to latest',
            mask='exact Actor control link names; inactive pose/orientation targets are zero',
            control_link_names=list(self.contract.link_names),
            safety_anchor_body_name=self.termination_anchor_body_name,
            native_safety_reference_frames=[0, 1, 2, 3, 4, 5],
            native_safety_reference_shape=[6, 3],
            native_safety_reference_components=['anchor_world_z_m', 'anchor_cos_tilt', 'valid'],
            native_safety_reference_visibility=('anchor control mask and validity' if self.mask_anchor_terminations
                                                else 'validity only; global native anchor safety retained'),
            actual_root_rotation='world WXYZ to rotated x/z columns; quaternion sign invariant',
            mask_anchor_terminations=self.mask_anchor_terminations,
            input_normalization='none; deliberately unchanged in this feature-only revision')
        if self.critic_vector_frame == 'current_root_body':
            spec.pop('actual_root_rotation')
            spec.update(vector_frame='current_root_body',
                vector_rotation='inverse(current actual root WXYZ), normalized; no Euler heading extraction',
                removed_block='actual_robot_root_rotation_rot6d_xz',
                retained_root_tilt='canonical_state gravity in current root body frame',
                velocity_goal_frame='current root body for every current/future world linear/angular target',
                symmetry_scope='common world-Z rotation of robot and all references; isotropic flat plane without directional external constraints')
        return spec

    def critic_features(self, state, reference, step=0, *, action_memory, proprio_history, physics_context=None):
        if self.native_critic_observation is not None:
            return self.native_critic_observation(state, reference, step, action_memory=action_memory, proprio_history=proprio_history, physics_context=physics_context)
        batch = state.shape[0]
        if not isinstance(action_memory, torch.Tensor) or action_memory.shape != (batch, 2, 29):
            raise ValueError('Critic requires issued-action memory [B,2,29], oldest to latest')
        if not isinstance(proprio_history, torch.Tensor) or proprio_history.shape != (batch, 10, 93):
            raise ValueError('Critic requires Actor proprio history [B,10,93] including current state')
        if any(value.device != state.device or value.dtype != state.dtype
               for value in (action_memory, proprio_history)):
            raise ValueError('Critic histories must share the state device and dtype')
        actual, actual_quat, _, _ = self._poses(state, reference, step)
        target, _ = self._reference_poses(reference, self.world_position_link_names, step)
        ids = self.fk.indices(self.world_position_link_names)
        anchor = self.fk.indices([self.termination_anchor_body_name])[0]
        _, target_anchor_quat = self._reference_poses(reference, [self.termination_anchor_body_name], step)
        mask = state.new_ones((state.shape[0], 14)) if reference.mask is None else reference.mask.to(state)
        original = torch.cat((DifferentiableWorldModel.canonical(state),
                          (self._critic_vectors(state, target - actual[:, static_indices(actual, ids)]) * self.control_point_weights(reference, self.world_position_link_names)[..., None]).flatten(-2),
                          self._critic_vectors(state, reference.root_pos[:, step] - state[:, :3]),
                          ((self._tilt(actual_quat[:, anchor]) - self._tilt(target_anchor_quat[:, 0])) * (self.control_point_weights(reference, [self.termination_anchor_body_name])[:, 0] if self.mask_anchor_terminations else 1.))[:, None], mask), -1)
        _, current_target_quat = self._reference_poses(reference, self.contract.link_names, step)
        relative = quat_multiply(quat_conjugate(actual_quat[:, static_indices(actual_quat, self.link_ids)]), current_target_quat)
        orientation = quat_to_rot6d_xz_wxyz(relative)
        orientation_mask = mask
        if reference.valid is not None:
            orientation_mask = orientation_mask * reference.valid[:, step, None].to(state)
        orientation = (orientation * orientation_mask[..., None]).flatten(-2)
        commands = self.reference_commands(state, reference, step)
        # Legacy world vectors need the actual root's full world rotation.
        # Body-vector schema quotients out common global yaw; canonical gravity
        # retains root tilt, so no redundant world rotation is included.
        root_rotation = (quat_to_rot6d_xz_wxyz(state[:, 3:7]) if self.critic_vector_frame == 'world'
                         else state.new_empty((state.shape[0], 0)))
        # Native torso height/tilt safety remains active even when the torso is
        # not commanded. Supply its goals for the current plus five future
        # frames independently of the Actor's point mask.
        safety_poses = [self._reference_poses(reference, [self.termination_anchor_body_name], index)
                        for index in range(step, step + 6)]
        safety_z = torch.stack([position[:, 0, 2] for position, _ in safety_poses], 1)
        safety_quat = torch.stack([quaternion[:, 0] for _, quaternion in safety_poses], 1)
        safety_visible = torch.ones_like(safety_z, dtype=torch.bool)
        if reference.valid is not None:
            safety_visible = safety_visible & reference.valid[:, step:step + 6].bool()
        if self.mask_anchor_terminations:
            safety_visible = safety_visible & (self.control_point_weights(
                reference, [self.termination_anchor_body_name]) > 0)
        identity = torch.zeros_like(safety_quat); identity[..., 0] = 1
        safety_tilt = self._tilt(torch.where(safety_visible[..., None], safety_quat, identity))
        safety = torch.stack((torch.where(safety_visible, safety_z, torch.zeros_like(safety_z)),
                              torch.where(safety_visible, safety_tilt, torch.zeros_like(safety_tilt)),
                              safety_visible.to(state)), -1)
        features = torch.cat((original, orientation, commands.flatten(-2),
                              proprio_history.flatten(-2), action_memory.flatten(-2),
                              root_rotation, safety.flatten(-2),
                              self._critic_velocity_goals(state, reference, step)), -1)
        if features.shape != (state.shape[0], self.critic_feature_dim):
            raise ValueError('Critic feature vector does not match its versioned schema')
        return features

    def reward_coverage(self, reference=None):
        active = self._active_reward_names()
        available = set(self.contract.link_names)
        if reference is not None:
            available |= set(reference.reward_link_names)
        missing = {name: sorted(set(self._reward_link_names(name)) - available)
                   for name in active & self.supported_rewards}
        missing = {name: names for name, names in missing.items() if names}
        included = (active & self.supported_rewards) - set(missing)
        intentional_omissions = set()
        if self.imagined_contact_mode == 'omit' and 'undesired_contacts' in included:
            included.remove('undesired_contacts')
            intentional_omissions.add('undesired_contacts')
        missing_termination = sorted((set(self.world_position_link_names) |
            {self.termination_anchor_body_name}) - available)
        return {'included': sorted(included), 'omitted': sorted(active - included),
                'intentional_imagined_omissions': sorted(intentional_omissions),
                'imagined_contact_mode': self.imagined_contact_mode,
                'native_contact_penalty_preserved': 'undesired_contacts' in active,
                'missing_core_reference_bodies': missing,
                'missing_termination_reference_bodies': missing_termination,
                'required_extra_reference_link_names': list(self.required_reference_link_names()),
                'world_position_link_names': list(self.world_position_link_names),
                'termination_anchor_body_name': self.termination_anchor_body_name,
                'survival': 'reference height/tilt sigmoid product; temperature_z=.02m, temperature_tilt=.04; no world-point or joint-velocity factor',
                'native_equivalence': False,
                'reward_alignment': ('native14_contact_omitted' if self.imagined_contact_mode == 'omit'
                                     else 'native14_exact_contact_expected'),
                'exact_native_terms': sorted(included - {'undesired_contacts'}),
                'approximated_contact_term': ('undesired_contacts' if 'undesired_contacts' in included else None),
                'contact_reward_definition': ('omitted from imagination only; native physical contact penalty unchanged'
                    if self.imagined_contact_mode == 'omit' else
                    'legacy sum of supervised per-body probabilities; expected native body-count'),
                'contact_body_names': list(self.contact_body_names),
                'is_alive_forward': 'native hard failure predicate; no direct gradient',
                'reward_scaling': 'sum(weight * raw_term * policy_dt)',
                'native_weight_std_policy_dt': {name: dict(weight=float(self.reward_specs[name]['weight']),
                    std=self.reward_specs[name].get('params', {}).get('std'), policy_dt=self.policy_dt) for name in sorted(included)},
                'required_velocity_reference_fields': [field for field, _ in self._velocity_goal_layout()],
                'velocity_reference_source': 'root: native temporal kinematics; body: unchanged native HDF5 FK fields',
                'mask_semantics': {
                    'lookup': 'exact Actor control body names; no pitch/roll alias',
                    'point_reward': ('active-point mean; local5 normalized active intersection' if self.reward_masking else 'unchanged saved native full-body weights/point definitions'),
                    'empty_reward_intersection': 'zero reward for that term',
                    'world_termination': ('active controlled points' if self.reward_masking else 'unchanged saved native full-body training condition'),
                    'anchor_termination': ('only when the actual anchor body is active' if self.mask_anchor_terminations else 'native anchor height/tilt safety retained'),
                    'global_regularizers': 'unchanged',
                    'global_joint_velocity_safety': 'unchanged'},
                'critic_feature_spec': self.critic_feature_spec(),
                'coverage_verified': False}

    def assert_core_coverage(self, reference, *, require_native_core=True, excluded_required_terms=()):
        """Fail before Actor updates if any declared core term lacks exact poses.

        Native tracking startup uses the configured differentiable native-term gate. Narrow unit/test
        recipes may explicitly set require_native_core=False; active supported
        terms and physical termination references are still mandatory.
        """
        reference.validate(reference.root_pos.shape[0], 1, self.contract.num_links)
        coverage = self.reward_coverage(reference)
        for field, names in self._velocity_goal_layout():
            self._reference_velocity(reference, field, names, 0)
        if 'joint_pos_limits' in self._active_reward_names() and self.joint_limits.numel() == 0:
            raise ValueError('joint_pos_limits requires actual native soft joint limits')
        if self.reward_masking and reference.mask is not None:
            bound_names = set(self.world_position_link_names) | {self.termination_anchor_body_name}
            for name in self._active_reward_names() & self.supported_rewards:
                bound_names.update(self._reward_link_names(name))
            unbound = sorted(bound_names - set(self.contract.link_names))
            if unbound:
                raise ValueError('Mask-aware tracking requires exact controlled reward/termination body names; unbound: ' + str(unbound))
            require_tensor((reference.mask[:, self.root_index] == 1).all(),
                '3/5/14-link control masks must include pelvis')
        excluded = set(excluded_required_terms)
        if excluded - self.native_core_rewards:
            raise ValueError('Excluded required terms are not native core rewards')
        required = self.native_core_rewards - excluded if require_native_core else set()
        missing_terms = required - self._active_reward_names()
        if missing_terms or coverage['missing_core_reference_bodies'] or coverage['missing_termination_reference_bodies']:
            raise ValueError('Incomplete differentiable core coverage: ' + str({
                'inactive_required_core_terms': sorted(missing_terms),
                'missing_core_reference_bodies': coverage['missing_core_reference_bodies'],
                'missing_termination_reference_bodies': coverage['missing_termination_reference_bodies']}))
        if (self.imagined_contact_mode == 'legacy_predict'
                and 'undesired_contacts' in self._active_reward_names() and not self.contact_body_names):
            raise ValueError('Native contact reward requires exact nonempty body mapping and supervised prediction head')
        coverage['coverage_verified'] = True
        coverage['required_core_terms'] = sorted(required)
        return coverage

    def reward_upper_bound(self):
        """Per-step upper bound for the covered bounded rewards; no value scaling."""
        total = 0.
        for name in self._active_reward_names() & self.supported_rewards:
            if name == 'undesired_contacts' and self.imagined_contact_mode == 'omit':
                continue
            weight = float(self.reward_specs[name]['weight'])
            if name in ('action_rate_l2', 'joint_pos_limits') and weight > 0:
                return None
            maximum = len(self.contact_body_names) if name == 'undesired_contacts' else 1
            total += max(0., weight) * maximum
        return total * self.policy_dt

    def reward_and_survival(self, state, reference, step=0, *, action=None, previous_action=None, contact_probabilities=None):
        if self.imagined_contact_mode == 'omit' and contact_probabilities is not None:
            raise ValueError('Contact probabilities are disabled in omitted imagined-contact mode')
        coverage = self.assert_core_coverage(reference, require_native_core=False)
        context = prepare_reward_context(
            self, state, reference, step, action=action, previous_action=previous_action,
            contact_probabilities=contact_probabilities)
        survival = compute_survival(self, context.features)
        terms = compute_reward_terms(context, coverage['included'])
        reward = sum(value * float(self.reward_specs[name]['weight']) * self.policy_dt
                     for name, value in terms.items())
        features = context.features
        metrics = {'world14_max_error_m': features[:, 0] * self.world_error_threshold,
                   'termination_features': features,
                   **{'reward/' + name: value for name, value in terms.items()}}
        return reward, survival, metrics
