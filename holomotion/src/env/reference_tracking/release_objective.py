"""Reference-tracking rewards and termination for simulation and imagination."""
from .robot import TRACKED_BODIES
from . import heft_recipe, humanoid_gpt_paper, scalebfm_repo, sonic_release, teleopit

RELEASE_BODIES = (*TRACKED_BODIES, "left_ankle_pitch_link", "right_ankle_pitch_link")
WHOLE_BODY_TRACKING = "whole_body_tracking"
_LEGACY_WHOLE_BODY_TRACKING = "holomotion_v2"
RECIPES = ("holomotion_v13", "holomotion_v132", "holomotion_v14", WHOLE_BODY_TRACKING, _LEGACY_WHOLE_BODY_TRACKING)
MAX_RATES = dict(zip(RECIPES[:4], (8.1, 8.5, 13.5, 17.0)))
MAX_RATES[_LEGACY_WHOLE_BODY_TRACKING] = MAX_RATES[WHOLE_BODY_TRACKING]
MAX_RATES["humanoid_gpt_paper"] = humanoid_gpt_paper.MAX_RATE
MAX_RATES["scalebfm_repo"] = scalebfm_repo.MAX_RATE
MAX_RATES[sonic_release.RECIPE] = 7.0
MAX_RATES["sonic_v11_no_contact"] = 7.4
MAX_RATES["teleopit_no_contact"] = 12.5
MAX_RATES[heft_recipe.RECIPE] = 13.5


def canonical_tracking_recipe(recipe):
    return WHOLE_BODY_TRACKING if recipe == _LEGACY_WHOLE_BODY_TRACKING else recipe


def fk_bodies(recipe):
    return heft_recipe.BODIES if recipe == heft_recipe.RECIPE else RELEASE_BODIES


KEY_BODIES = tuple(n.replace("ankle_roll", "ankle_pitch") for n in TRACKED_BODIES)
POINTS = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
          "left_ankle_roll_link", "right_ankle_roll_link")


def body_groups(body_names):
    return tuple(tuple(body_names.index(n) for n in names)
                 for names in (KEY_BODIES, POINTS[1:], TRACKED_BODIES))


def _apply(rotation, vector):
    return (rotation @ vector[..., None])[..., 0]


def _angle_squared(xp, a, b):
    # trace(a.T @ b) is the Frobenius inner product of a and b.
    cos = xp.clip(((a * b).sum(-1).sum(-1) - 1) * .5, -1., 1.)
    interior = xp.acos(xp.clip(cos, -1 + 1e-7, 1 - 1e-7)) ** 2
    return xp.where(cos > .99999, 2 * (1 - cos), interior)


def release_objective(xp, recipe, body_names, state, bodies, ref_state, ref_bodies,
                      action, previous_action, previous_qd, soft_lo, soft_hi, *, groups=None,
                      running_ref_height=None, applied_torque=None, heft_context=None):
    recipe = canonical_tracking_recipe(recipe)
    if recipe == heft_recipe.RECIPE:
        xy, effort, velocity = heft_context
        reward, terms = heft_recipe.objective(xp, _angle_squared, state, bodies, ref_state, ref_bodies,
                                              action, previous_action, soft_lo, soft_hi, xy,
                                              applied_torque, effort, velocity)
        # Callers implement the five-frame rule with episode-specific history.
        return reward, None, None, terms
    if recipe == "teleopit_no_contact":
        return teleopit.objective(xp, _angle_squared, body_names, state, bodies, ref_state,
                                  ref_bodies, action, previous_action, previous_qd, soft_lo, soft_hi)
    if recipe in (sonic_release.RECIPE, "sonic_v11_no_contact"):
        if recipe == "sonic_v11_no_contact" and applied_torque is None:
            raise ValueError("SONIC v1.1 requires actuator torque")
        return sonic_release.objective(xp, _angle_squared, body_names, state, bodies, ref_state,
                                      ref_bodies, action, previous_action, previous_qd,
                                      soft_lo, soft_hi, running_ref_height, applied_torque)
    if recipe == "scalebfm_repo":
        return scalebfm_repo.objective(xp, body_names, state, bodies, ref_bodies, action,
                                       previous_action, soft_lo, soft_hi)
    if recipe == "humanoid_gpt_paper":
        return humanoid_gpt_paper.objective(xp, body_names, state, bodies, ref_state, ref_bodies,
                                            action, previous_action, soft_lo, soft_hi)
    p, R, v, w, q, qd = state
    rp, rR, rv, rw = ref_state[:4]
    bp, bR, bv, bw = bodies
    rbp, rbR, rbv, rbw = ref_bodies
    # Torch passes resident device indices so CUDA Graph capture needs no host copy.
    key, extremities, world = body_groups(body_names) if groups is None else groups
    torso = body_names.index("torso_link")
    early = recipe in RECIPES[:2]
    inv, rinv = R.swapaxes(-1, -2), rR.swapaxes(-1, -2)
    local = _apply(inv[..., None, :, :], bp - p[..., None, :])
    rlocal = _apply(rinv[..., None, :, :], rbp - rp[..., None, :])
    delta = local - rlocal
    e_pos = (delta[..., key, :] ** 2).sum(-1).mean(-1)
    e_ori = _angle_squared(xp, inv[..., None, :, :] @ bR[..., key, :, :],
                           rinv[..., None, :, :] @ rbR[..., key, :, :]).mean(-1)
    e_root = ((p - rp) ** 2).sum(-1)
    severity = abs(bR[..., torso, 2, 2] - rbR[..., torso, 2, 2]) / .8
    if early:
        for name in ("pelvis", *POINTS[1:]):
            i = body_names.index(name)
            severity = xp.maximum(severity, abs(bp[..., i, 2] - rbp[..., i, 2]) / .25)
        radius = .25 if recipe == RECIPES[0] else .20
        severity = xp.maximum(severity, xp.sqrt(xp.clip(e_root, 1e-16, None)) / radius)
    hard = severity > 1
    soft = 1 / (1 + xp.exp(xp.clip((1 - severity) / .05, -60., 60.)))
    track = xp.exp(-e_pos / .3**2) + xp.exp(-e_ori / .4**2)
    for pred, target, std in ((bv, rbv, 1.), (bw, rbw, 3.14)):
        err = ((pred[..., key, :] - target[..., key, :]) ** 2).sum(-1).mean(-1)
        track = track + xp.exp(-err / std**2)
    for pred, target in ((v, rv), (w, rw)):
        ref = _apply(rinv, target)
        ratio_sq = ((_apply(inv, pred) - ref) ** 2).sum(-1) / (xp.sqrt((ref**2).sum(-1)) + .1)**2
        track = track + (1 if early else 2) * xp.exp(-ratio_sq)
    head = delta[..., torso, :] + .5 * (
        _apply(inv, bR[..., torso, :, 2]) - _apply(rinv, rbR[..., torso, :, 2]))
    point_err = ((head**2).sum(-1) + (delta[..., extremities, :]**2).sum(-1).sum(-1)) / 5
    track = track + (2 if early else 5) * xp.exp(-point_err / .1**2)
    if recipe == WHOLE_BODY_TRACKING:
        track = track + xp.exp(-((p[..., :2] - rp[..., :2])**2).sum(-1) / .5**2)
        # Equal-weight root and pelvis-anchor height terms refer to the same body.
        track = track + xp.exp(-((p[..., 2] - rp[..., 2])**2) / .3**2)
        track = track + xp.exp(-_angle_squared(xp, bR[..., world, :, :], rbR[..., world, :, :]).mean(-1) / .4**2)
    rate = ((action - previous_action)**2).sum(-1)
    limit = (xp.clip(q - soft_hi, 0., None) + xp.clip(soft_lo - q, 0., None)).sum(-1)
    alive_weight = .1 if recipe == RECIPES[0] else (1. if recipe == WHOLE_BODY_TRACKING else .5)
    total = track + alive_weight * (~hard) - 10 * limit - (.2 if recipe == RECIPES[0] else .1) * rate
    if recipe == RECIPES[0]:
        total = total - 1e-6 * (((qd - previous_qd) / .02)**2).sum(-1)
    return total * .02, hard, soft, dict(track=track * .02, e_body_pos=e_pos,
            e_body_ori=e_ori, e_root_pos=e_root, action_rate=rate, joint_limit=limit)
