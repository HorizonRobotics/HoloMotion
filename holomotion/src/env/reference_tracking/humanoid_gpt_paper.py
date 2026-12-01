"""C5 adaptation of Humanoid-GPT motion expert Eq. 1 and Table 6 (2606.03985).

Use C5's 14 world-frame keypoints, pelvis/legs as lower body, and raw action
rate for smoothness. The paper gives no numeric fall or excess-limit thresholds.
Use C5's relative pelvis fall rules and 0.1 rad beyond mechanical joint limits.
"""
from .robot import TRACKED_BODIES

LOWER_BODY_COUNT = 7  # pelvis, bilateral hip/knee/ankle in TRACKED_BODIES order
MAX_RATE = 3 * (1.5 * LOWER_BODY_COUNT + .75 * (len(TRACKED_BODIES) - LOWER_BODY_COUNT))


def objective(xp, names, state, bodies, ref, targets, action, previous, soft_lo, soft_hi):
    if tuple(names[:len(TRACKED_BODIES)]) != tuple(TRACKED_BODIES):
        raise ValueError("Unexpected Humanoid-GPT keypoint order")
    bp, br, bv, _ = bodies
    tp, tr, tv, _ = targets
    n = len(TRACKED_BODIES)
    dp = bp[..., :n, :] - tp[..., :n, :]
    dv = bv[..., :n, :] - tv[..., :n, :]
    rot = br[..., :n, :, :].swapaxes(-1, -2) @ tr[..., :n, :, :]
    skew = xp.stack((rot[..., 2, 1]-rot[..., 1, 2], rot[..., 0, 2]-rot[..., 2, 0],
                     rot[..., 1, 0]-rot[..., 0, 1]), -1)
    sq = (skew**2).sum(-1)
    # Select the zero subgradient of angle at exactly coincident rotations.
    sin = xp.where(sq > 0, .5*xp.sqrt(xp.clip(sq, 1e-24, None)), 0.)
    cos = .5*(rot[..., 0, 0]+rot[..., 1, 1]+rot[..., 2, 2]-1)
    angle = xp.atan2(sin, cos)
    score = xp.exp(-abs(dp).sum(-1)) + xp.exp(-2*angle) + xp.exp(-.03*abs(dv).sum(-1))
    track = 1.5*score[..., :LOWER_BODY_COUNT].sum(-1) + .75*score[..., LOWER_BODY_COUNT:].sum(-1)
    rate = ((action-previous)**2).sum(-1)
    p, R, _, _, q, _ = state
    rp, rR = ref[:2]
    center = .5*(soft_hi+soft_lo)
    half_range = .5*(soft_hi-soft_lo)/.9
    excess = xp.clip(abs(q-center)-half_range, 0., None)
    severity = xp.maximum(abs(p[..., 2]-rp[..., 2])/.25, abs(R[..., 2, 2]-rR[..., 2, 2])/.8)
    severity = xp.maximum(severity, xp.amax(excess, -1)/.1)
    return ((track-.1*rate)*.02, severity > 1,
            1/(1+xp.exp(xp.clip((1-severity)/.05, -60., 60.))),
            dict(track=track*.02, e_body_pos=(dp**2).sum(-1).mean(-1),
                 e_body_ori=(angle**2).mean(-1), e_root_pos=((p-rp)**2).sum(-1),
                 action_rate=rate, joint_limit=excess.sum(-1)))
