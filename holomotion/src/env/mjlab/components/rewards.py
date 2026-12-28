# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Active committed tracking-reward mathematics on named link-origin states.

Ported from isaaclab_rewards.py and global_tracking_rewards.py. Inputs are clean
post-physics robot state and immediate-next reference state in the SAME world
frame. Mode masks affect actor commands, never these full-reference rewards.
Contact penalties must be supplied from a real contact sensor, including history.
"""

import math

import torch

from holomotion.src.env.mjlab.components.state import name_indices
from holomotion.src.core.rewards.tracking import quaternion_angle_error_wxyz
from holomotion.src.core.rewards.tracking import body_rotation_tracking_exp_from_quaternions
from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_multiply_wxyz


def _local_vectors(quat, vector):
    return quat_apply_wxyz(quat_conjugate_wxyz(quat), vector)


def _exp(error, std):
    if not math.isfinite(float(std)) or std <= 0:
        raise ValueError("Reward std must be finite and positive")
    return torch.exp(-error / std**2)


def tracking_reward_terms(robot, reference, *, body_names, specs, actions,
                          previous_actions, joint_limits, contact_force_history,
                          undesired_contact_ids, terminated, check_finite=True):
    """Compute configured unweighted terms, rejecting unsupported active terms.

    specs is the composed active reward mapping including extension rewards.
    joint_limits is the actual soft range [B,29,2] or [29,2]. Contact history is
    [B,H,L,3]; the baseline thresholds the maximum norm over physical-step history.
    Engine-specific config objects are resolved by the caller, not imported here.
    """
    result = {}
    for name, spec in specs.items():
        if name.startswith("_") or float(spec.get("weight", 0)) == 0:
            continue
        p = dict(spec.get("params", {}))
        std = p.get("std", 1.0)
        requested = p.get("keybody_names", p.get("body_names", body_names))
        indices = name_indices(body_names, requested, robot.joint_pos.device)
        if name == "is_alive":
            value = (~terminated).to(robot.joint_pos.dtype)
        elif name == "root_pos_xy_tracking_exp":
            value = _exp((reference.root_pos_w[:, :2] - robot.root_pos_w[:, :2]).square().sum(-1), std)
        elif name == "root_pos_rel_z_tracking_exp":
            value = _exp((reference.root_pos_w[:, 2] - robot.root_pos_w[:, 2]).square(), std)
        elif name == "anchor_height_tracking_exp":
            index = name_indices(body_names, [p.get("anchor_body_name", "pelvis")], robot.joint_pos.device)[0]
            value = _exp((reference.body_pos_w[:, index, 2] - robot.body_pos_w[:, index, 2]).square(), std)
        elif name == "global_body_rotation_tracking_exp":
            value = body_rotation_tracking_exp_from_quaternions(
                reference.body_quat_wxyz[:, indices], robot.body_quat_wxyz[:, indices], std)
        elif name == "global_keybodylink_pos_tracking_l2_exp":
            # ScaleBFM global_body_pos: mean squared 3-D world error, then exp.
            # Keep reference translation; do not align it to the robot root.
            error = (reference.body_pos_w[:, indices] - robot.body_pos_w[:, indices]).square().sum(-1)
            value = _exp(error.mean(-1), std)
        elif name == "root_rel_keybodylink_pos_tracking_l2_exp":
            actual = _local_vectors(robot.root_quat_wxyz[:, None], robot.body_pos_w[:, indices] - robot.root_pos_w[:, None])
            target = _local_vectors(reference.root_quat_wxyz[:, None], reference.body_pos_w[:, indices] - reference.root_pos_w[:, None])
            value = _exp((actual - target).square().sum(-1).mean(-1), std)
        elif name == "root_rel_keybodylink_rot_tracking_l2_exp":
            actual = quat_multiply_wxyz(quat_conjugate_wxyz(robot.root_quat_wxyz)[:, None], robot.body_quat_wxyz[:, indices])
            target = quat_multiply_wxyz(quat_conjugate_wxyz(reference.root_quat_wxyz)[:, None], reference.body_quat_wxyz[:, indices])
            value = _exp(quaternion_angle_error_wxyz(target, actual).square().mean(-1), std)
        elif name in ("root_lin_vel_tracking_rel_ratio_exp", "root_ang_vel_tracking_rel_ratio_exp"):
            linear = name == "root_lin_vel_tracking_rel_ratio_exp"
            actual = _local_vectors(robot.root_quat_wxyz, robot.root_lin_vel_w if linear else robot.root_ang_vel_w)
            target = _local_vectors(reference.root_quat_wxyz, reference.root_lin_vel_w if linear else reference.root_ang_vel_w)
            ratio = (actual - target).norm(dim=-1) / (target.norm(dim=-1) + p["eps"])
            value = _exp(ratio.square(), std)
        elif name == "local_reward_point_body_pos_tracking_exp":
            point_ids = name_indices(body_names, p["reward_point_body"], robot.joint_pos.device)
            offsets = torch.as_tensor(p["reward_point_body_offset"], dtype=robot.joint_pos.dtype, device=robot.joint_pos.device)
            if offsets.shape != (point_ids.numel(), 3) or not all(math.isfinite(float(v)) for row in p['reward_point_body_offset'] for v in row):
                raise ValueError("Reward point offsets must be finite [points,3]")
            weight_spec = p.get('point_weights', [1.] * point_ids.numel())
            weights = torch.as_tensor(weight_spec, dtype=offsets.dtype, device=offsets.device)
            if weights.shape != (point_ids.numel(),) or not all(math.isfinite(float(v)) and v >= 0 for v in weight_spec) or sum(weight_spec) <= 0:
                raise ValueError("Reward point weights must be finite nonnegative with positive sum")
            actual = robot.body_pos_w[:, point_ids] + quat_apply_wxyz(robot.body_quat_wxyz[:, point_ids], offsets)
            target = reference.body_pos_w[:, point_ids] + quat_apply_wxyz(reference.body_quat_wxyz[:, point_ids], offsets)
            actual = _local_vectors(robot.root_quat_wxyz[:, None], actual - robot.root_pos_w[:, None])
            target = _local_vectors(reference.root_quat_wxyz[:, None], target - reference.root_pos_w[:, None])
            error = (actual - target).square().sum(-1)
            value = _exp((error * weights).sum(-1) / weights.sum(), std)
        elif name in ("global_keybodylink_lin_vel_tracking_l2_exp", "global_keybodylink_ang_vel_tracking_l2_exp"):
            linear = name == "global_keybodylink_lin_vel_tracking_l2_exp"
            actual = robot.body_lin_vel_w if linear else robot.body_ang_vel_w
            target = reference.body_lin_vel_w if linear else reference.body_ang_vel_w
            value = _exp((actual[:, indices] - target[:, indices]).square().sum(-1).mean(-1), std)
        elif name == "action_rate_l2":
            value = (actions - previous_actions).square().sum(-1)
        elif name == "joint_pos_limits":
            value = ((joint_limits[..., 0] - robot.joint_pos).clamp_min(0)
                     + (robot.joint_pos - joint_limits[..., 1]).clamp_min(0)).sum(-1)
        elif name == "undesired_contacts":
            if check_finite and not torch.isfinite(contact_force_history).all():
                raise FloatingPointError("Non-finite native contact force history")
            forces = contact_force_history[:, :, undesired_contact_ids].norm(dim=-1).max(dim=1).values
            value = (forces > p.get("threshold", 1.)).sum(-1).to(robot.joint_pos.dtype)
        else:
            raise ValueError(f"Unsupported active mjlab reward: {name}")
        result[name] = value
    return result


def weighted_reward(terms, specs, policy_dt):
    """Match manager scaling: sum(weight * term * policy_dt), once only."""
    if not terms or policy_dt <= 0:
        raise ValueError("Require active reward terms and positive policy dt")
    return sum(terms[name] * float(specs[name]["weight"]) * policy_dt for name in terms)


def gravity_projection_termination(robot_anchor_quat, reference_anchor_quat, threshold):
    """Committed termination: absolute projected-gravity Z difference."""
    gravity = torch.zeros_like(robot_anchor_quat[..., :3])
    gravity[..., 2] = -1
    actual = _local_vectors(robot_anchor_quat, gravity)
    target = _local_vectors(reference_anchor_quat, gravity)
    return (target[..., 2] - actual[..., 2]).abs() > threshold
