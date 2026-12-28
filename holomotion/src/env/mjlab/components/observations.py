# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Measured actor and privileged critic observations for native mjlab.

Ported from the Isaac Lab link adapter and isaaclab_observation terms.
No simulator managers are needed to construct a snapshot. Normalization remains
owned by the existing policy; these are the pre-normalization atomic tensors.
"""

from dataclasses import replace, fields, is_dataclass

import torch

from holomotion.src.env.mjlab.components.state import name_indices
from holomotion.src.core.representation.link_observation.actor_packing import link_actor_atomic_terms
from holomotion.src.core.representation.link_observation.feature_noise import add_link_feature_noise
from holomotion.src.core.representation.link_observation.link_observation import LinkObservationInput
from holomotion.src.core.representation.link_observation.link_observation import build_link_observation
from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_multiply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import root_orientation_from_gravity


def matrix_first_two_columns(quat):
    """Legacy critic convention: row-major flatten of matrix[..., :2].

    This differs from the actor command's canonical X/Z rotation encoding.
    Apply rotations to basis vectors to avoid an engine math dependency.
    """
    basis = torch.eye(3, device=quat.device, dtype=quat.dtype)[:2]
    columns = quat_apply_wxyz(quat.unsqueeze(-2), basis)
    return columns.transpose(-1, -2).flatten(start_dim=-2)


def merge_snapshot_rows(previous, current, ids):
    """Snapshot leaves are batch tensors or None; preserve all other rows."""
    if previous is None:
        return current
    if isinstance(current, dict):
        return {k: merge_snapshot_rows(previous[k], v, ids) for k, v in current.items()}
    if is_dataclass(current):
        return replace(current, **{f.name: merge_snapshot_rows(getattr(previous, f.name),
                       getattr(current, f.name), ids) for f in fields(current)})
    if current is None:
        return None
    result = previous.clone()
    result[ids] = current[ids]
    return result


def critic_state_atomic_terms(state, actions, default_joint_pos, reference_anchor_pos,
                              reference_anchor_quat, anchor_id):
    """Shared native privileged state terms, preserving PPO field conventions."""
    pos, quat = state.body_local_pose()
    inverse = quat_conjugate_wxyz(state.root_quat_wxyz)
    anchor_inverse = quat_conjugate_wxyz(state.body_quat_wxyz[:, anchor_id])
    anchor_pos = quat_apply_wxyz(anchor_inverse, reference_anchor_pos - state.body_pos_w[:, anchor_id])
    anchor_quat = quat_multiply_wxyz(anchor_inverse, reference_anchor_quat)
    return dict(critic_projected_gravity=state.projected_gravity,
        critic_rel_robot_root_ang_vel=state.root_ang_vel_local,
        critic_dof_pos=state.joint_pos - default_joint_pos,
        critic_dof_vel=state.joint_vel, critic_last_action=actions,
        critic_root_height=state.root_pos_env[:, 2:3],
        critic_rel_robot_root_lin_vel=quat_apply_wxyz(inverse, state.root_lin_vel_w),
        critic_global_robot_bodylink_lin_vel_flat=state.body_lin_vel_w.flatten(1),
        critic_global_robot_bodylink_ang_vel_flat=state.body_ang_vel_w.flatten(1),
        critic_root_rel_robot_bodylink_pos_flat=pos.flatten(1),
        critic_root_rel_robot_bodylink_rot_mat_flat=matrix_first_two_columns(quat).flatten(1),
        critic_global_anchor_diff=torch.cat((anchor_pos, matrix_first_two_columns(anchor_quat)), -1))


class LinkObservationRuntime:
    def __init__(self, *, command, fk, joint_names, body_names,
                 default_joint_pos, config, anchor_body_name="torso_link"):
        self.command, self.fk = command, fk
        self.body_names = tuple(body_names)
        self.config = config
        self.include_errors = config.get("include_error_terms", True)
        self.default = torch.as_tensor(default_joint_pos, device=command.device)
        self.fk_joint_ids = name_indices(joint_names, fk.input_joint_names, command.device)
        self.fk_link_ids = name_indices(fk.body_names, config["link_names"], command.device)
        self.sim_link_ids = name_indices(body_names, config["link_names"], command.device)
        self.anchor_id = int(name_indices(body_names, [anchor_body_name])[0])
        self.root_link_id = list(config["link_names"]).index("pelvis")
        if tuple(config["frame_offsets"]) != (1, 2, 3, 4, 5):
            raise ValueError("Current migration contract requires actor offsets 1..5")

    def _noise(self, name, value, enabled, noise_ids=None):
        bounds = self.config.get("proprio_noise", {}).get(name, {})
        low, high = float(bounds.get("n_min", 0)), float(bounds.get("n_max", 0))
        if low > high:
            raise ValueError(f"Invalid proprio noise bounds: {name}")
        if not enabled or not (low or high):
            return value
        if noise_ids is None:
            return value + torch.empty_like(value).uniform_(low, high)
        result = value.clone()
        result[noise_ids] += torch.empty_like(value[noise_ids]).uniform_(low, high)
        return result

    def _reference(self, offsets):
        command = self.command
        ids = name_indices(self.fk.body_names, self.config["link_names"], command.device)
        pos, valid = command.gather("rg_pos", offsets)
        quat, rot_valid = command.gather("rb_rot", offsets)
        root, root_valid = command.gather("root_pos", [0])
        return dict(reference_link_pos=pos[:, :, ids],
                    reference_link_quat_wxyz=quat[:, :, ids][..., [3, 0, 1, 2]],
                    reference_root_pos=root[:, 0], reference_root_height=root[:, 0, 2:3],
                    frame_offsets=torch.as_tensor(offsets, device=command.device),
                    time_valid=valid & rot_valid & root_valid)

    def _actor_atomic(self, actor, measured):
        atomic = link_actor_atomic_terms(
            actor, self.include_errors,
            bool(self.config.get("include_future_link_mask", False)),
        )
        feedback = {"projected_gravity": "projected_gravity", "root_ang_vel": "rel_robot_root_ang_vel",
                    "dof_pos": "dof_pos", "dof_vel": "dof_vel", "last_action": "last_action"}
        atomic.update({f"actor_{feedback[k]}": v for k, v in measured.items()})
        return atomic

    @torch.no_grad()
    def snapshot(self, state, actions, *, corruption_enabled=True, noise_ids=None, actor_only=False):
        """Build atomic inputs; actor_only skips privileged body state and commands.

        Actor FK, error terms and finite-validity masks keep the saved contract.
        The actor-only view does not read body poses/velocities or reference.state.
        """
        if noise_ids is not None:
            noise_ids = torch.as_tensor(noise_ids, device=actions.device, dtype=torch.long)
        clean = dict(projected_gravity=state.projected_gravity,
                     root_ang_vel=state.root_ang_vel_local,
                     dof_pos=state.joint_pos - self.default, dof_vel=state.joint_vel,
                     last_action=actions, root_height=state.root_pos_env[:, 2:3])
        enabled = corruption_enabled and not self.command._is_evaluating
        measured = {k: self._noise(k, v, enabled, noise_ids) for k, v in clean.items() if k != "root_height"}
        measured_root = root_orientation_from_gravity(state.root_quat_wxyz, measured["projected_gravity"])
        local_pos = local_quat = None
        if self.include_errors:
            pos, quat = self.fk((measured["dof_pos"] + self.default)[:, self.fk_joint_ids])
            local_pos, local_quat = pos[:, self.fk_link_ids], quat[:, self.fk_link_ids]
        actor_clean = build_link_observation(LinkObservationInput(
            **self._reference(self.config["frame_offsets"]),
            robot_root_quat_wxyz=measured_root,
            robot_link_pos_local=local_pos, robot_link_quat_local_wxyz=local_quat,
            link_mask=self.command.link_mask), root_link_index=self.root_link_id,
            include_error_terms=self.include_errors)
        if noise_ids is None:
            actor = add_link_feature_noise(actor_clean, self.config.get("command_noise"), enabled=enabled)
        else:
            selected = replace(actor_clean, **{f.name: (getattr(actor_clean, f.name)[noise_ids]
                if getattr(actor_clean, f.name) is not None else None) for f in fields(actor_clean)})
            selected = add_link_feature_noise(selected, self.config.get("command_noise"), enabled=enabled)
            updates = {}
            for f in fields(actor_clean):
                value = getattr(actor_clean, f.name)
                if value is not None:
                    value = value.clone()
                    value[noise_ids] = getattr(selected, f.name)
                updates[f.name] = value
            actor = replace(actor_clean, **updates)
        if actor_only:
            return dict(atomic=self._actor_atomic(actor, measured), actor=actor,
                        actor_clean=actor_clean, actor_state=measured,
                        critic=None, critic_state=None)
        pos, quat = state.body_local_pose()
        critic = build_link_observation(LinkObservationInput(
            **self._reference(self.config.get("critic_frame_offsets", self.config["frame_offsets"])),
            robot_root_quat_wxyz=state.root_quat_wxyz,
            robot_link_pos_local=pos[:, self.sim_link_ids] if self.include_errors else None,
            robot_link_quat_local_wxyz=quat[:, self.sim_link_ids] if self.include_errors else None),
            root_link_index=None, include_error_terms=self.include_errors)
        critic = replace(critic, link_mask=actor.link_mask)
        atomic = self._actor_atomic(actor, measured)
        atomic.update({k.replace("actor_", "critic_", 1): v
                       for k, v in link_actor_atomic_terms(critic, self.include_errors).items()})
        reference = self.command.state(fk_body_names=self.fk.body_names, body_names=self.body_names,
                                       env_origins=state.env_origins)
        atomic.update(critic_state_atomic_terms(state, actions, self.default,
            reference.body_pos_w[:, self.anchor_id], reference.body_quat_wxyz[:, self.anchor_id], self.anchor_id))
        return dict(atomic=atomic, actor=actor, critic=critic, actor_clean=actor_clean,
                    actor_state=measured, critic_state=clean)


class AtomicObservationHistory:
    """Per-term manager-style history, oldest first; reset fills current frame.

    Call append exactly once for a policy observation. Reuse the returned snapshot
    for learner and diagnostics instead of advancing history on every read.
    """
    def __init__(self, term_specs):
        self.specs = term_specs
        self.buffers = {}
        self.current = {}

    def append(self, atomic, reset_ids=(), *, advance=True):
        """Advance a policy step, or refresh only reset rows with advance=False."""
        result = {}
        for name, spec in self.specs.items():
            value = atomic[name]
            ids = torch.as_tensor(reset_ids, device=value.device, dtype=torch.long)
            length = int(spec.get("history_length", 0))
            if length < 0:
                raise ValueError("History length must be nonnegative")
            if not length:
                if advance or name not in self.current:
                    result[name] = value.clone()
                else:
                    result[name] = self.current[name].clone()
                    result[name][ids] = value[ids]
                continue
            if name not in self.buffers:
                self.buffers[name] = value[:, None].expand(-1, length, *value.shape[1:]).clone()
            elif advance:
                buffer = self.buffers[name]
                buffer[:, :-1] = buffer[:, 1:].clone()
                buffer[:, -1] = value
            buffer = self.buffers[name]
            buffer[ids] = value[ids, None]
            result[name] = (buffer.flatten(1) if spec.get("flatten_history_dim", True) else buffer).clone()
        self.current = result
        return result
