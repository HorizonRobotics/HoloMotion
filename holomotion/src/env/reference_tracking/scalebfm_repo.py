"""G1 reward and termination from ScaleTrack at abd6f17c (zengweishuai/ScaleBFM)."""

from .robot import TRACKED_BODIES

MAX_RATE = 5.5
SOFT_LIMIT_FACTOR = 0.95


def objective(xp, names, state, bodies, targets, action, previous, lo, hi):
    count = len(TRACKED_BODIES)
    if tuple(names[:count]) != tuple(TRACKED_BODIES):
        raise ValueError("ScaleBFM requires the published 14-body G1 order")
    bp, br, bv, bw = bodies
    tp, tr, tv, tw = targets
    dp = bp[..., :count, :] - tp[..., :count, :]
    pos_sq = (dp ** 2).sum(-1)
    e_pos = pos_sq.mean(-1)
    root_height_sq = dp[..., 0, 2] ** 2
    rel = br[..., :count, :, :].swapaxes(-1, -2) @ tr[..., :count, :, :]
    skew = xp.stack((rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0],
                     rel[..., 1, 0] - rel[..., 0, 1]), -1)
    sin_sq = (skew ** 2).sum(-1) * .25
    sin = xp.where(sin_sq > 0, xp.sqrt(xp.clip(sin_sq, 1e-24, None)), 0.)
    cos = (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1) * .5
    e_ori = (xp.atan2(sin, cos) ** 2).mean(-1)
    e_lin = ((bv[..., :count, :] - tv[..., :count, :]) ** 2).sum(-1).mean(-1)
    e_ang = ((bw[..., :count, :] - tw[..., :count, :]) ** 2).sum(-1).mean(-1)
    track = (.5 * xp.exp(-root_height_sq / .3**2) + xp.exp(-e_pos / .3**2)
             + xp.exp(-e_ori / .4**2) + xp.exp(-e_lin) + xp.exp(-e_ang / 3.14**2))
    max_dist_sq = xp.amax(pos_sq, -1)
    failed = max_dist_sq > .5**2
    # Smooth continuation is specific to C5's differentiable imagined rollouts.
    distance = xp.sqrt(xp.clip(max_dist_sq, 1e-24, None))
    soft = 1 / (1 + xp.exp(xp.clip((1 - distance / .5) / .05, -60., 60.)))
    rate = ((action - previous) ** 2).sum(-1)
    q = state[4]
    limit = (xp.clip(q - hi, 0., None) + xp.clip(lo - q, 0., None)).sum(-1)
    reward = .02 * (track + (~failed) - .1 * rate - 10 * limit)
    return reward, failed, soft, dict(track=.02*track, e_body_pos=e_pos, e_body_ori=e_ori,
                                     e_root_pos=pos_sq[..., 0], action_rate=rate, joint_limit=limit)
