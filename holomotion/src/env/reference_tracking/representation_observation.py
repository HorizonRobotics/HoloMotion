"""Experimental actor-only reference encodings, on the common 50 Hz clip timeline.

The initial reference heading and origin of each clip are a fixed anchor.
No robot world position or simulator-only state is exposed to the policy.
"""

import torch
from .rotations import mat_to_6d, mat_to_quat, yaw_mat

DIMS = {
    "sm823_style": 73,
    "old38": 38,
    "vel35": 35,
    "new38": 38,
    "sonic_style": 64,
    "cuboi_style": 68,
    "humit_style": 43,
    "sonic11_style": 64,
    "grit_style": 70,
    "heft_style": 71,
    "heft_endpos": 83,
    "heft_heading": 73,
    "heft_refvel": 77,
    "humanoidgpt_style": 43,
    "scalebfm_style": 98,
}


def prepare_representation(motion, name):
    """Cache reference-only constants outside the differentiable rollout."""
    if name == "scalebfm_style" and not hasattr(motion, "body_quat"):
        with torch.no_grad():
            motion.body_quat = torch.empty(
                (*motion.body_R.shape[:-2], 4),
                dtype=motion.body_R.dtype,
                device=motion.body_R.device,
            )
            for start in range(0, motion.body_R.shape[0], 8192):
                end = min(start + 8192, motion.body_R.shape[0])
                motion.body_quat[start:end] = mat_to_quat(
                    motion.body_R[start:end]
                )


def _relative_quat(robot_rotation, reference_quat):
    """Inverse robot quaternion times reference; canonical wxyz sign."""
    robot = mat_to_quat(robot_rotation).unsqueeze(-2).unsqueeze(-2)
    aw, av = robot[..., :1], -robot[..., 1:]
    bw, bv = reference_quat[..., :1], reference_quat[..., 1:]
    av, bv = torch.broadcast_tensors(av, bv)
    scalar = aw * bw - (av * bv).sum(-1, keepdim=True)
    vec = aw * bv + bw * av + torch.cross(av, bv, dim=-1)
    result = torch.cat((scalar, vec), dim=-1)
    return result * torch.where(result[..., :1] < 0, -1.0, 1.0)


def observation(
    state, previous, frame, motion, default_q, name, future_frames, xi=None
):
    _, R, _, w, q, qd = state
    f = motion.future_frames(frame, future_frames)
    refR = motion.root_R[f]
    start = motion.clip_start[motion.clip_id[f]]
    end = motion.clip_end[motion.clip_id[f]]
    offsets = (
        1 + torch.arange(future_frames, device=f.device) * motion.goal_stride
    )
    valid = (frame.unsqueeze(-1) + offsets <= end).unsqueeze(-1)
    before, after = torch.maximum(f - 1, start), torch.minimum(f + 1, end)
    anchor = motion.clip_start[motion.clip_id[frame]]
    Ht = yaw_mat(motion.root_R[anchor]).transpose(-1, -2).unsqueeze(-3)
    relative_R = Ht @ refR
    refp = motion.root_p[f]
    dp = (
        Ht @ (refp - motion.root_p[anchor].unsqueeze(-2)).unsqueeze(-1)
    ).squeeze(-1)
    v = (Ht @ motion.root_v[f].unsqueeze(-1)).squeeze(-1) * valid
    # body angular velocity uses dense 50 Hz SO(3) differences, computed by MotionLib.
    omega = motion.root_w_local[f] * valid
    joint = motion.q[f]
    height = refp[..., 2:3]
    if name == "sm823_style":
        # Reference-only heading frame at current timestep, as in existing 823.
        # Keep poses clamped; suppress velocities beyond the clip endpoint.
        current_Ht = (
            yaw_mat(motion.root_R[frame]).transpose(-1, -2).unsqueeze(-3)
        )
        current_dp = (
            current_Ht
            @ (refp - motion.root_p[frame].unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        features = (
            current_dp,
            mat_to_6d(current_Ht @ refR),
            motion.root_v_local[f] * valid,
            omega,
            joint,
            motion.qd[f] * valid * 0.1,
        )
    elif name == "old38":
        features = (dp[..., :2], height, mat_to_6d(relative_R), joint)
    elif name == "new38":
        features = (v[..., :2], height, mat_to_6d(relative_R), joint)
    elif name == "vel35":
        # Euler yaw rate is computed from the dense reference headings, not body omega_z.
        prevR, nextR = motion.root_R[before], motion.root_R[after]
        prev_yaw = torch.atan2(prevR[..., 1, 0], prevR[..., 0, 0])
        next_yaw = torch.atan2(nextR[..., 1, 0], nextR[..., 0, 0])
        d = next_yaw - prev_yaw
        yawrate = torch.atan2(torch.sin(d), torch.cos(d)) / (
            (after - before).clamp_min(1) * 0.02
        )
        roll = torch.atan2(refR[..., 2, 1], refR[..., 2, 2])
        pitch = torch.atan2(
            -refR[..., 2, 0],
            torch.linalg.vector_norm(refR[..., :2, 0], dim=-1),
        )
        features = (
            v[..., :2],
            yawrate.unsqueeze(-1) * valid,
            height,
            roll.unsqueeze(-1),
            pitch.unsqueeze(-1),
            joint,
        )
    elif name == "sonic_style":
        features = (
            joint,
            motion.qd[f] * valid,
            mat_to_6d(R.transpose(-1, -2).unsqueeze(-3) @ refR),
        )
    elif name == "sonic11_style":
        # The G1 v1.1 encoder uses the robot heading, rather than its full
        # orientation, to express each reference orientation.
        heading_inv = yaw_mat(R).transpose(-1, -2).unsqueeze(-3)
        features = (joint, motion.qd[f] * valid, mat_to_6d(heading_inv @ refR))
    elif name == "grit_style":
        # GRIT's 70 values: reference q, qd, rotation, body-frame v and w.
        # Canonicalize reference heading using the clip start, which is known
        # from the motion stream and does not require robot world position.
        features = (
            joint,
            motion.qd[f] * valid,
            mat_to_6d(relative_R),
            motion.root_v_local[f] * valid,
            omega,
        )
    elif name in ("heft_style", "heft_endpos", "heft_heading", "heft_refvel"):
        # HEFT-inspired target command: reference displacement from the
        # current reference frame, relative target orientation, joint targets
        # and joint residuals, height and reference projected gravity.
        current_ref_inv = motion.root_R[frame].transpose(-1, -2).unsqueeze(-3)
        delta_p = (
            current_ref_inv
            @ (refp - motion.root_p[frame].unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        relative_rot = R.transpose(-1, -2).unsqueeze(-3) @ refR
        rot6 = (
            relative_rot[..., :, :2]
            .transpose(-1, -2)
            .reshape(*relative_rot.shape[:-2], 6)
        )
        features = (
            delta_p,
            rot6,
            joint,
            joint - q.unsqueeze(-2),
            height,
            -refR[..., 2, :],
        )
        if name == "heft_endpos":
            indices = [10, 13, 3, 6]
            body = motion.body_p[f][..., indices, :]
            local = (refR.transpose(-1, -2).unsqueeze(-3) @ (body - refp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
            features = (*features, local.flatten(-2))
        elif name == "heft_heading":
            robot_yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0]).unsqueeze(-1)
            target_yaw = torch.atan2(refR[..., 1, 0], refR[..., 0, 0])
            delta_yaw = target_yaw - robot_yaw
            features = (*features, torch.stack((delta_yaw.sin(), delta_yaw.cos()), -1))
        elif name == "heft_refvel":
            features = (*features, motion.root_v_local[f] * valid, omega)
    elif name == "humanoidgpt_style":
        # Adapt the deployed 136D student's reference channels to 10 future
        # slots. Replace robot-world-XY residual by reference-only local
        # displacement; this avoids simulator position and localization.
        ref_heading_inv = yaw_mat(refR).transpose(-1, -2)
        ref_v_nav = (ref_heading_inv @ motion.root_v[f].unsqueeze(-1)).squeeze(
            -1
        ) * valid
        ref_w_nav = (ref_heading_inv @ motion.root_w[f].unsqueeze(-1)).squeeze(
            -1
        ) * valid
        robot_heading_inv = yaw_mat(R).transpose(-1, -2).unsqueeze(-3)
        ref_displacement = (
            robot_heading_inv
            @ (refp - motion.root_p[frame].unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        robot_yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0]).unsqueeze(-1)
        ref_yaw = torch.atan2(refR[..., 1, 0], refR[..., 0, 0])
        yaw_delta = ref_yaw - robot_yaw
        features = (
            joint - default_q,
            height,
            -refR[..., 2, :],
            ref_w_nav,
            ref_v_nav,
            torch.stack((yaw_delta.cos(), yaw_delta.sin()), -1),
            ref_displacement[..., :2],
        )
    elif name == "scalebfm_style":
        # Whole-body target mode with reference-forcing, as in the public
        # deployment config. Target positions use current reference root;
        # never read the simulated robot's global translation.
        body_p = motion.body_p[f]
        robot_inv = R.transpose(-1, -2).unsqueeze(-3).unsqueeze(-3)
        root_ref_p = motion.root_p[frame].unsqueeze(-2).unsqueeze(-2)
        target_p = (robot_inv @ (body_p - root_ref_p).unsqueeze(-1)).squeeze(
            -1
        )
        target_q = _relative_quat(R, motion.body_quat[f])
        features = (target_p.flatten(-2), target_q.flatten(-2))
    elif name == "cuboi_style":
        features = (
            height,
            -refR[..., 2, :],
            motion.root_v_local[f],
            omega,
            joint,
            motion.qd[f] * valid,
        )
    elif name == "humit_style":
        ix = [10, 13, 3, 6]  # tracked G1 wrist and ankle link frames
        bp, bR = motion.body_p[f][..., ix, :], motion.body_R[f][..., ix, :, :]
        rt = refR.transpose(-1, -2)
        positions = (
            rt.unsqueeze(-3) @ (bp - refp.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        rotations = rt.unsqueeze(-3) @ bR
        features = (
            height,
            motion.root_v_local[f],
            omega,
            positions.flatten(-2),
            mat_to_6d(rotations).flatten(-2),
        )
    else:
        raise ValueError(name)
    target = torch.cat(features, -1)
    assert target.shape[-1] == DIMS[name]
    joint_sensor = q - default_q
    if name == "sm823_style":
        if xi is None:
            raise ValueError(
                "sm823_style needs the standard sensor-offset context"
            )
        joint_sensor = joint_sensor - xi[..., 1:30]
    sensor = torch.cat(
        (
            joint_sensor,
            qd,
            (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1),
            -R[..., 2, :],
            previous,
        ),
        -1,
    )
    if name == "sm823_style":
        return torch.cat((sensor, target.flatten(-2)), -1)
    # Common IMU/reference orientation bridge, not simulator world position.
    alignment = mat_to_6d(R.transpose(-1, -2) @ motion.root_R[frame])
    return torch.cat((sensor, alignment, target.flatten(-2)), -1)
