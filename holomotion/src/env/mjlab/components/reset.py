# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Engine-independent committed motion-initialization perturbations.

Matches MotionCommand._align_root_to_ref/_align_dof_to_ref. In particular,
the committed implementation does not apply dof_vel_perturb_range. Reference
clip exhaustion and cache realignment use the same physical perturb/clamp
initialization while keeping episode/control/history reset independent.
"""

import torch
import math
import re
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from holomotion.src.core.representation.link_observation.link_observation import quat_multiply_wxyz


def prepare_reset_ranges(config, *, device, dtype=torch.float32):
    """Validate immutable configured bounds once before entering reset hot path."""
    axes = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
    bounds = [[config.get(name, {}).get(k, (0., 0.)) for k in axes]
              for name in ('root_pose_perturb_range', 'root_vel_perturb_range')]
    bounds.append(config.get('dof_pos_perturb_range', (0., 0.)))
    for group in bounds:
        pairs = group if hasattr(group[0], '__len__') else [group]
        for pair in pairs:
            if len(pair) != 2 or not all(math.isfinite(float(x)) for x in pair) or pair[0] > pair[1]:
                raise ValueError('Invalid reset perturbation range')
    result = tuple(torch.as_tensor(group, device=device, dtype=dtype) for group in bounds)
    # Also catch overflow introduced by conversion to the simulation dtype.
    if any(not torch.isfinite(group).all() for group in result):
        raise ValueError('Invalid reset perturbation range')
    return result


def perturb_reset(root, joint_pos, joint_vel, *, config, joint_limits,
                  total_envs, env_ids, prepared_ranges=None):
    """Return selected reset states without mutating reference/cache buffers.

    root is selected [N,13], in environment coordinates. Joint arrays are also
    selected, while limits are selected [N,J,2]. Full-batch DOF noise sampling
    deliberately preserves the baseline's seeded partial-reset RNG semantics.
    """
    root, joint_pos, joint_vel = root.clone(), joint_pos.clone(), joint_vel.clone()
    if not root.shape[0]:
        return root, joint_pos, joint_vel
    axes = ("x", "y", "z", "roll", "pitch", "yaw")

    def sample(bounds, shape, prepared=None):
        if prepared is not None:
            return prepared[..., 0] + torch.rand(shape, device=root.device, dtype=root.dtype) * (
                prepared[..., 1] - prepared[..., 0])
        ranges = torch.as_tensor(bounds, device=root.device, dtype=root.dtype)
        if not torch.isfinite(ranges).all() or (ranges[..., 0] > ranges[..., 1]).any():
            raise ValueError("Invalid reset perturbation range")
        return ranges[..., 0] + torch.rand(shape, device=root.device, dtype=root.dtype) * (
            ranges[..., 1] - ranges[..., 0])

    pose = sample([config.get("root_pose_perturb_range", {}).get(k, (0., 0.))
                   for k in axes], (len(root), 6), None if prepared_ranges is None else prepared_ranges[0])
    root[:, :3] += pose[:, :3]
    rotation = quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])
    root[:, 3:7] = quat_multiply_wxyz(rotation, root[:, 3:7])
    velocity = sample([config.get("root_vel_perturb_range", {}).get(k, (0., 0.))
                       for k in axes], (len(root), 6), None if prepared_ranges is None else prepared_ranges[1])
    root[:, 7:] += velocity
    noise = sample(config.get("dof_pos_perturb_range", (0., 0.)),
                   (total_envs, joint_pos.shape[-1]), None if prepared_ranges is None else prepared_ranges[2])
    joint_pos += noise[env_ids]
    joint_pos = joint_pos.clamp(joint_limits[..., 0], joint_limits[..., 1])
    return root, joint_pos, joint_vel


class ResetVelocityLimits:
    def __init__(self, config, joint_names, device):
        self.enabled = config.get('enabled', False)
        if type(self.enabled) is not bool:
            raise ValueError('Initialization guard enabled must be boolean')
        self.counters = torch.zeros(4, dtype=torch.long, device=device)
        if not self.enabled:
            return
        self.linear = float(config['root_linear_limit_m_s'])
        self.angular = math.radians(float(config['root_angular_limit_deg_s']))
        patterns = config['joint_velocity_limits_rad_s']
        limits = []
        for name in joint_names:
            matches = [float(v) for p, v in patterns.items() if re.fullmatch(p, name)]
            if len(matches) != 1:
                raise ValueError(f'Initialization dq limit must match exactly once: {name}')
            limits.extend(matches)
        if len(set(joint_names)) != len(joint_names) or not all(math.isfinite(v) and v > 0 for v in [self.linear, self.angular, *limits]):
            raise ValueError('Initialization limits require unique joints and finite positive values')
        self.joint_limits = torch.tensor(limits, device=device)

    @torch.no_grad()
    def apply(self, root, joint_velocity):
        if not self.enabled:
            return root, joint_velocity
        result = root.clone()
        changed = []
        for target, limit in ((slice(7, 10), self.linear), (slice(10, 13), self.angular)):
            value = root[:, target]
            norm = value.norm(dim=-1, keepdim=True)
            mask = norm > limit
            result[:, target] = torch.where(mask, value * (limit / norm.clamp_min(limit)), value)
            changed.append(mask.squeeze(-1))
        velocity = joint_velocity.clamp(-self.joint_limits, self.joint_limits)
        changed.append((velocity != joint_velocity).any(-1))
        self.counters += torch.stack([torch.ones_like(changed[0]), *changed], -1).long().sum(0)
        return result, velocity

    def diagnostics(self):
        return dict(zip(('selected_initializations', 'root_linear_interventions',
                         'root_angular_interventions', 'joint_velocity_interventions'),
                        self.counters.detach().cpu().tolist()), enabled=self.enabled,
                    initialization_only=True, per_body_runtime_limit=False,
                    depenetration_limit=False)
