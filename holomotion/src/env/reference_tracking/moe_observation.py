"""Differentiable original motion-policy inputs for an input ablation.

The public motion-tracking actor schema has 134 current values followed by
10 future frames of 47 values in term-major order. Reference velocities use
the canonical motion-policy derivative implementation, independently of the
world model's reference features. Robot-state operations remain differentiable.
"""

import torch

from holomotion.src.env.reference_tracking.rotations import (
    mat_to_6d,
    mat_to_quat,
)

CURRENT_DIM = 134
FUTURE_DIM = 47


def prepare_reference(motion):
    """Cache original actor derivatives without changing task data."""
    from holomotion.src.motion_tracking.reference_observation import (
        derive_reference_kinematics_torch,
    )

    linear, angular, ends = [], [], []
    for start, length in zip(
        motion.clip_start.tolist(), motion.clip_len.tolist(), strict=True
    ):
        end = start + length
        qpos = torch.cat(
            (
                motion.root_p[start:end],
                mat_to_quat(motion.root_R[start:end]),
                motion.q[start:end],
            ),
            -1,
        )
        # The original command derives on [f-1, f, ..., f+K+1], clamped
        # within the clip. Both endpoints therefore use half central slopes.
        index = torch.arange(length, device=qpos.device)
        context = torch.stack(
            (
                (index - 1).clamp_min(0),
                index,
                (index + 1).clamp_max(length - 1),
            ),
            -1,
        )
        kin = derive_reference_kinematics_torch(qpos[context], fps=50.0)
        linear.append(kin.root_linvel_local[:, 1])
        angular.append(kin.root_angvel_local[:, 1])
        ends.append(
            torch.full(
                (length,), end - 1, device=qpos.device, dtype=torch.long
            )
        )
    motion.actor_ref_linear = torch.cat(linear)
    motion.actor_ref_angular = torch.cat(angular)
    motion.actor_clip_end = torch.cat(ends)
    # Derive on the dense 50 Hz timeline, then select the requested slots.
    # Preserve float32 timestamp spacing of the canonical extended query.
    stride = getattr(motion, "goal_stride", 1)
    offsets = 1 + torch.arange(10, device=qpos.device) * stride
    last_offset = 1 + 9 * stride
    times = (
        torch.arange(last_offset + 3, device=qpos.device, dtype=torch.float32)
        / 50.0
    )
    future_slot = offsets + 1
    motion.actor_future_velocity_scale = (times[2] - times[0]) / (
        times[future_slot + 1] - times[future_slot - 1]
    )


def yaw(rotation):
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def observation(state, previous, frame, motion, default_q, future_frames=10):
    """Match original actor terms, timing, coordinates and order."""
    _, robot_rotation, _, robot_w, robot_q, robot_qd = state
    reference_rotation = motion.root_R[frame]
    delta = yaw(reference_rotation) - yaw(robot_rotation)
    current = (
        -reference_rotation[..., 2, :],
        motion.actor_ref_linear[frame],
        motion.actor_ref_angular[frame],
        motion.q[frame],
        motion.root_p[frame][..., 2:3],
        torch.stack((delta.sin(), delta.cos()), -1),
        -robot_rotation[..., 2, :],
        (robot_rotation.transpose(-1, -2) @ robot_w.unsqueeze(-1)).squeeze(-1),
        robot_q - default_q,
        robot_qd,
        previous,
    )
    future = motion.future_frames(frame, future_frames)
    future_rotation = motion.root_R[future]
    future_delta = yaw(future_rotation) - yaw(reference_rotation).unsqueeze(-1)
    offsets = 1 + torch.arange(future_frames, device=frame.device) * getattr(
        motion, "goal_stride", 1
    )
    velocity_scale = (
        frame.unsqueeze(-1) + offsets
        <= motion.actor_clip_end[frame].unsqueeze(-1)
    ) * motion.actor_future_velocity_scale[:future_frames]
    future_terms = (
        motion.q[future],
        motion.root_p[future][..., 2:3],
        -future_rotation[..., 2, :],
        motion.actor_ref_linear[future] * velocity_scale.unsqueeze(-1),
        motion.actor_ref_angular[future] * velocity_scale.unsqueeze(-1),
        torch.stack((future_delta.sin(), future_delta.cos()), -1),
        mat_to_6d(
            robot_rotation.transpose(-1, -2).unsqueeze(-3) @ future_rotation
        ),
    )
    return torch.cat(
        (*current, *(term.flatten(-2) for term in future_terms)), -1
    )


def add_sensor_noise(obs, noise):
    """Keep the 93 sensor draws and leave reference fields noise-free."""
    sample = (
        2
        * torch.rand((*obs.shape[:-1], 93), device=obs.device, dtype=obs.dtype)
        - 1
    ) * noise[:93]
    # Original sensor order is q, qd, angular velocity, gravity, last action.
    sensor = torch.cat(
        (
            sample[..., 61:64],
            sample[..., 58:61],
            sample[..., :29],
            sample[..., 29:58],
            sample[..., 64:93],
        ),
        -1,
    )
    return torch.cat(
        (obs[..., :41], obs[..., 41:134] + sensor, obs[..., 134:]), -1
    )
