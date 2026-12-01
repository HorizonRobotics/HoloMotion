"""General-Tracking-G1 at BotRunner64/Teleopit f9263865, without self-contact cost."""
from .robot import TRACKED_BODIES


def objective(xp, angle, names, state, bodies, ref, targets, action, previous, old_qd, lo, hi):
    n = len(TRACKED_BODIES)
    if tuple(names[:n]) != tuple(TRACKED_BODIES):
        raise ValueError("TeleopIT expects the G1 tracking body order")
    bp, br, bv, bw = bodies
    tp, tr, tv, tw = targets
    i = names.index("torso_link")
    p, r = bp[..., i, :], br[..., i, :, :]
    rp, rr = tp[..., i, :], tr[..., i, :, :]
    rel = r @ rr.swapaxes(-1, -2)
    yaw = xp.atan2(rel[..., 1, 0], rel[..., 0, 0])
    c, s = xp.cos(yaw), xp.sin(yaw)
    z, one = xp.zeros_like(c), xp.ones_like(c)
    heading = xp.stack((c,-s,z,s,c,z,z,z,one), -1).reshape((*c.shape, 1, 3, 3))
    anchor = xp.stack((p[..., 0], p[..., 1], rp[..., 2]), -1)
    dp = bp[..., :n, :] - anchor[..., None, :] - (heading @ (tp[..., :n, :] - rp[..., None, :])[..., None])[..., 0]
    aligned = heading @ tr[..., :n, :, :]
    e_pos = (dp**2).sum(-1).mean(-1)
    e_ori = angle(xp, br[..., :n, :, :], aligned).mean(-1)
    e_root = ((p-rp)**2).sum(-1)
    track = (.5*xp.exp(-e_root/.3**2) + .5*xp.exp(-angle(xp,r,rr)/.4**2)
             + xp.exp(-e_pos/.3**2) + xp.exp(-e_ori/.4**2))
    for pred, target, anchor_std, body_std in ((bv,tv,1.,1.), (bw,tw,3.,3.14)):
        err = ((pred[..., :n, :] - target[..., :n, :])**2).sum(-1)
        track = track + xp.exp(-err[..., i]/anchor_std**2) + xp.exp(-err.mean(-1)/body_std**2)
    q, qd = state[4:]
    track = track + xp.exp(-((q-ref[4])**2).mean(-1)/.5**2) + .5*xp.exp(-((qd-ref[5])**2).mean(-1)/3**2)
    point_err = z
    severity = xp.maximum(abs(p[...,2]-rp[...,2])/.25, abs(r[...,2,2]-rr[...,2,2]))
    for side, dy in (("left", -.025), ("right", .025)):
        wrist = names.index(side+"_wrist_yaw_link")
        foot = names.index(side+"_ankle_roll_link")
        delta_rot = br[..., wrist, :, :] - aligned[..., wrist, :, :]
        delta = dp[..., wrist, :] + .18*delta_rot[..., :, 0] + dy*delta_rot[..., :, 1]
        point_err = point_err + .5*(delta**2).sum(-1)
        severity = xp.maximum(severity,xp.maximum(abs(dp[...,wrist,2]),abs(dp[...,foot,2]))/.25)
    track = track + xp.exp(-point_err/.12**2)
    rate = ((action-previous)**2).sum(-1)
    limit = (xp.clip(q-hi,0.,None)+xp.clip(lo-q,0.,None)).sum(-1)
    acc = (qd-old_qd)/.02
    ankle = (acc[...,4:6]**2).sum(-1)+(acc[...,10:12]**2).sum(-1)
    reward = .02*(track + 3. - .5*rate - 10*limit - 2.5e-6*ankle)
    soft = 1/(1+xp.exp(xp.clip((1-severity)/.05,-60.,60.)))
    return reward, severity>1, soft, dict(track=.02*track,e_body_pos=e_pos,e_body_ori=e_ori,
                                          e_root_pos=e_root,action_rate=rate,joint_limit=limit)
