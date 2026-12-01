"""C5 contact-free ablation of NVIDIA GEAR-SONIC, sonic_release/config.yaml.

TrackingCommand and MDP sources: NVlabs/GR00T-WholeBodyControl at 1e1ec4f5.
Ankle acceleration uses successive C5 control states (20 ms).
"""
from .robot import TRACKED_BODIES

RECIPE = "sonic_release_no_contact"


def update_height(previous, current):
    return .9 * previous + .1 * current


def apply(rotation, vector):
    return (rotation @ vector[..., None])[..., 0]


def objective(xp, angle_sq, names, state, bodies, reference, targets, action,
              previous, previous_qd, lo, hi, height, applied_torque=None):
    if height is None or tuple(names[:len(TRACKED_BODIES)]) != tuple(TRACKED_BODIES):
        raise ValueError("SONIC needs the episode height average and the 14 published bodies")
    p, rotation, _, _, q, qd = state
    rp, ref_rotation = reference[:2]
    n = len(TRACKED_BODIES)
    bp, br, bv, bw = bodies
    tp, tr, tv, tw = targets
    rel = rotation @ ref_rotation.swapaxes(-1, -2)
    # get_heading_q keeps only quaternion w and z, then normalizes.
    # These matrix entries are twice (w*w-z*z) and four times w*z.
    x = rel[..., 0, 0] + rel[..., 1, 1]
    y = rel[..., 1, 0] - rel[..., 0, 1]
    norm_sq = x*x + y*y
    norm = xp.sqrt(xp.clip(norm_sq, 1e-24, None))
    c = xp.where(norm_sq > 1e-24, x/norm, xp.ones_like(x))
    s = y/norm
    zero, one = xp.zeros_like(c), xp.ones_like(c)
    heading = xp.stack((c,-s,zero,s,c,zero,zero,zero,one), -1).reshape((*c.shape, 1, 3, 3))
    anchor = xp.stack((p[..., 0], p[..., 1], rp[..., 2]), -1)
    dp = bp[..., :n, :] - (anchor[..., None, :] + apply(heading, tp[..., :n, :] - rp[..., None, :]))
    pos_sq = (dp**2).sum(-1)
    e_pos = pos_sq.mean(-1)
    e_ori = angle_sq(xp, br[..., :n, :, :], heading @ tr[..., :n, :, :]).mean(-1)
    root_pos = ((p-rp)**2).sum(-1)
    root_ori = angle_sq(xp, rotation, ref_rotation)
    lin = ((bv[..., :n, :] - tv[..., :n, :])**2).sum(-1).mean(-1)
    ang = ((bw[..., :n, :] - tw[..., :n, :])**2).sum(-1).mean(-1)
    track = (.5*xp.exp(-root_pos/.3**2) + .5*xp.exp(-root_ori/.4**2)
             + xp.exp(-e_pos/.3**2) + xp.exp(-e_ori/.4**2)
             + xp.exp(-lin) + xp.exp(-ang/3.14**2))
    local_error = zero
    shake = zero
    torso = names.index("torso_link")
    wrists = (names.index("left_wrist_yaw_link"), names.index("right_wrist_yaw_link"))
    feet = (names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link"))
    for i in (torso, *wrists):
        actual, target = bp[..., i, :] - p, tp[..., i, :] - rp
        if i == torso:
            actual = actual + .5*br[..., i, :, 2]
            target = target + .5*tr[..., i, :, 2]
        delta = apply(rotation.swapaxes(-1,-2), actual) - apply(ref_rotation.swapaxes(-1,-2), target)
        local_error = local_error + (delta**2).sum(-1)
    track = track + 2*xp.exp(-local_error/(3*.1**2))
    for i in wrists:
        speed = xp.sqrt(xp.clip((bw[..., i, :]**2).sum(-1), 1e-24, None))
        shake = shake + .5*xp.clip(speed-1.5, 0., None)**2
    rate = ((action-previous)**2).sum(-1)
    limit = (xp.clip(q-hi, 0., None) + xp.clip(lo-q, 0., None)).sum(-1)
    acc = (qd-previous_qd)/.02
    ankle_acc = (acc[..., 4:6]**2).sum(-1) + (acc[..., 10:12]**2).sum(-1)
    height_limit = xp.where(height < .5, .75*one, .15*one)
    max_z = abs(p[..., 2]-rp[..., 2])
    for i in (*feet, *wrists):
        max_z = xp.maximum(max_z, abs(dp[..., i, 2]))
    max_foot_sq = xp.maximum(pos_sq[..., feet[0]], pos_sq[..., feet[1]])
    failed = (root_ori > .2) | (max_z > height_limit) | (max_foot_sq > .2**2)
    severity = xp.maximum(root_ori/.2, xp.maximum(max_z/height_limit,
                          xp.sqrt(xp.clip(max_foot_sq, 1e-24, None))/.2))
    soft = 1/(1+xp.exp(xp.clip((1-severity)/.05, -60., 60.)))
    reward = .02*(track - .1*rate - 10*limit - .005*shake - 2.5e-6*ankle_acc)
    if applied_torque is not None:
        wrist_error = zero
        for i in wrists:
            local = rotation.swapaxes(-1, -2) @ br[..., i, :, :]
            target = ref_rotation.swapaxes(-1, -2) @ tr[..., i, :, :]
            wrist_error = wrist_error + .5 * angle_sq(xp, local, target)
        wrist_reward = .4 * xp.exp(-wrist_error / .1**2)
        track = track + wrist_reward
        reward = reward + .02 * (wrist_reward - .0001 * abs(applied_torque * qd).sum(-1))
    return reward, failed, soft, dict(track=.02*track, e_body_pos=e_pos, e_body_ori=e_ori,
                                     e_root_pos=root_pos, action_rate=rate, joint_limit=limit)
