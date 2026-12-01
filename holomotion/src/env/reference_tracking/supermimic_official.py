"""SuperMimic G1 objective from HybridRobotics/supermimic at 5fb92297.

The physical path uses mjlab's quaternion angular distance. Imagined rollouts
use the finite-gradient acos clamp in supermimic/utils/tracking_reward.py.
"""
def reward(xp, state, bodies, target, action, previous, lo, hi, *, imagined):
    p, rotation, _, _, q, _ = state
    bp, br, bv, bw = bodies
    tp, tr, tv, tw = target
    root = tp[..., 0, :]
    reference_rotation = tr[..., 0, :, :]
    reference_x = reference_rotation[..., 0, :]
    yaw = xp.atan2((rotation[..., 1, :]*reference_x).sum(-1),
                   (rotation[..., 0, :]*reference_x).sum(-1))
    c, s = xp.cos(yaw)[..., None], xp.sin(yaw)[..., None]

    def align(v):
        x, y, z = v[..., 0], v[..., 1], v[..., 2]
        return xp.stack((c*x-s*y, s*x+c*y, z), -1)

    def angle_sq(a, b):
        cos = ((a*b).sum(-1).sum(-1) - 1) / 2
        if imagined:
            return xp.acos(xp.clip(cos, -1+1e-7, 1-1e-7)) ** 2
        # atan2(sin,cos) retains precision near identity in float32.
        rel = a.swapaxes(-1, -2) @ b
        skew = xp.stack((rel[..., 2, 1]-rel[..., 1, 2], rel[..., 0, 2]-rel[..., 2, 0],
                         rel[..., 1, 0]-rel[..., 0, 1]), -1)
        return xp.atan2(.5*xp.sqrt((skew**2).sum(-1)), cos)**2

    anchor = xp.stack((p[..., 0], p[..., 1], root[..., 2]), -1)
    aligned_p = anchor[..., None, :] + align(tp - root[..., None, :])
    aligned_r = xp.stack(tuple(align(tr[..., i]) for i in range(3)), -1)
    pos = ((bp-aligned_p)**2).sum(-1).mean(-1)
    ori = angle_sq(br, aligned_r).mean(-1)
    root_pos = ((bp[..., 0, :]-root)**2).sum(-1)
    root_ori = angle_sq(br[..., 0, :, :], reference_rotation)
    track = (.5*xp.exp(-root_pos/.3**2) + .5*xp.exp(-root_ori/.4**2)
             + xp.exp(-pos/.3**2) + xp.exp(-ori/.4**2)
             + xp.exp(-((bv-align(tv))**2).sum(-1).mean(-1))
             + xp.exp(-((bw-align(tw))**2).sum(-1).mean(-1)/3.14**2))
    rate = ((action-previous)**2).sum(-1)
    limit = (xp.clip(lo-q, 0., None) + xp.clip(q-hi, 0., None)).sum(-1)
    return (track-.1*rate-2*limit)*.02, dict(track=track*.02, e_body_pos=pos,
            e_body_ori=ori, e_root_pos=root_pos, action_rate=rate, joint_limit=limit)
