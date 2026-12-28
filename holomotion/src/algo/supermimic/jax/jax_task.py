"""JAX analytic heads for the fixed native HEFT task.

Collection keeps the native simulator. These functions port only the analytic
heads used during world-model imagination; physics, sampling and resets stay
owned by the native runner.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from xmimic.rot import (
    axis_angle_to_mat,
    mat_to_6d,
    mm3,
    mv3,
    quat_to_mat,
    rot_angle_sq,
    tr3,
    yaw_mat,
)

from holomotion.src.algo.supermimic.jax.jax_heft import invariant_features


def unflatten_state(x):
    return (
        x[..., :3],
        quat_to_mat(x[..., 3:7]),
        x[..., 7:10],
        x[..., 10:13],
        x[..., 13:42],
        x[..., 42:71],
    )


def normalize_xi(x):
    return jnp.concatenate(
        (
            (x[..., :1] - 0.75) / 0.45,
            x[..., 1:30] / 0.01,
            x[..., 30:33] / 0.05,
            x[..., 33:],
        ),
        -1,
    )


def future_frames(m, f, k):
    return jnp.minimum(
        f[..., None] + 1 + jnp.arange(k) * m["goal_stride"],
        m["clip_end"][m["clip_id"][f]][..., None],
    )


def goal(m, f, k):
    fut = future_frames(m, f, k)
    ht = tr3(yaw_mat(m["root_R"][f]))[..., None, :, :]
    values = (
        mv3(ht, m["root_p"][fut] - m["root_p"][f][..., None, :]),
        mat_to_6d(mm3(ht, m["root_R"][fut])),
        m["root_v_local"][fut],
        m["root_w_local"][fut],
        m["q"][fut],
        m["qd"][fut] * 0.1,
    )
    y = jnp.concatenate(values, -1)
    return y.reshape(*f.shape, -1)


def heft_observation(m, state, previous, f, default_q, k):
    _, rotation, _, w, q, qd = state
    fut = future_frames(m, f, k)
    reference_rotation, refp, joint = (
        m["root_R"][fut],
        m["root_p"][fut],
        m["q"][fut],
    )
    dp = mv3(
        tr3(m["root_R"][f])[..., None, :, :],
        refp - m["root_p"][f][..., None, :],
    )
    rel = mm3(tr3(rotation)[..., None, :, :], reference_rotation)
    rot6 = jnp.swapaxes(rel[..., :, :2], -1, -2).reshape(*rel.shape[:-2], 6)
    target = jnp.concatenate(
        (
            dp,
            rot6,
            joint,
            joint - q[..., None, :],
            refp[..., 2:3],
            -reference_rotation[..., 2, :],
        ),
        -1,
    )
    sensor = jnp.concatenate(
        (
            q - default_q,
            qd,
            mv3(tr3(rotation), w),
            -rotation[..., 2, :],
            previous,
        ),
        -1,
    )
    return jnp.concatenate(
        (
            sensor,
            mat_to_6d(mm3(tr3(rotation), m["root_R"][f])),
            target.reshape(*f.shape, -1),
        ),
        -1,
    )


def forward_kinematics(kin, state):
    p, rotation, v, w, q, qd = state
    positions, rotations, velocities, omegas = [], [], [], []
    for i, (par, j) in enumerate(
        zip(kin["parent"], kin["joint_idx"], strict=False)
    ):
        if par < 0:
            positions.append(p)
            rotations.append(rotation)
            velocities.append(v)
            omegas.append(w)
            continue
        pi = positions[par] + mv3(rotations[par], kin["off_p"][i])
        offset_rotation = mm3(rotations[par], kin["off_R"][i])
        body_rotation = mm3(
            offset_rotation, axis_angle_to_mat(kin["axes"][i], q[..., j])
        )
        wi = (
            omegas[par]
            + mv3(offset_rotation, kin["axes"][i]) * qd[..., j : j + 1]
        )
        vi = velocities[par] + jnp.cross(omegas[par], pi - positions[par])
        positions.append(pi)
        rotations.append(body_rotation)
        velocities.append(vi)
        omegas.append(wi)
    ids = kin["tracked_idx"]
    return tuple(
        jnp.stack(
            [values[i] for i in ids], axis=-3 if values is rotations else -2
        )
        for values in (positions, rotations, velocities, omegas)
    )


def anchored_reference(m, state, f, *, body_f=None):
    body_f = f if body_f is None else body_f
    p, rotation = state[:2]
    rp, ref_rotation = m["root_p"][f], m["root_R"][f]
    delta_rotation = yaw_mat(mm3(rotation, tr3(ref_rotation)))
    anchor = jnp.concatenate((p[..., :2], rp[..., 2:3]), -1)
    bp = anchor[..., None, :] + mv3(
        delta_rotation[..., None, :, :], m["body_p"][body_f] - rp[..., None, :]
    )
    body_rotation = mm3(delta_rotation[..., None, :, :], m["body_R"][body_f])
    return bp, body_rotation


def anchored_reference_positions(m, state, f):
    """Position-only native expression for the explicit global Critic view."""
    p, rotation = state[:2]
    rp, ref_rotation = m["root_p"][f], m["root_R"][f]
    delta_rotation = yaw_mat(mm3(rotation, tr3(ref_rotation)))
    anchor = jnp.concatenate((p[..., :2], rp[..., 2:3]), -1)
    bp = anchor[..., None, :] + mv3(
        delta_rotation[..., None, :, :], m["body_p"][f] - rp[..., None, :]
    )
    return bp


def reward(kin, m, c, state, f, a, previous, soft_lo, soft_hi, *, body_f=None):
    body_f = f if body_f is None else body_f
    p, rotation, _, _, q, _ = state
    bp, body_rotation, bv, bw = forward_kinematics(kin, state)
    if getattr(c, "tracking_recipe", "native") == "supermimic_official":
        from holomotion.src.env.reference_tracking.supermimic_official import reward as official_reward
        targets = tuple(m[key][body_f] for key in ("body_p", "body_R", "body_v", "body_w"))
        return official_reward(jnp, state, (bp, body_rotation, bv, bw), targets,
                               a, previous, soft_lo, soft_hi, imagined=True)[0]
    rbp, anchored_rotation = anchored_reference(m, state, f, body_f=body_f)
    errors = (
        ((rbp - bp) ** 2).sum(-1).mean(-1),
        rot_angle_sq(anchored_rotation, body_rotation).mean(-1),
        ((m["body_v"][body_f] - bv) ** 2).sum(-1).mean(-1),
        ((m["body_w"][body_f] - bw) ** 2).sum(-1).mean(-1),
        ((m["root_p"][f] - p) ** 2).sum(-1),
        rot_angle_sq(m["root_R"][f], rotation),
    )
    widths = (
        c.body_pos_std,
        c.body_ori_std,
        c.body_linvel_std,
        c.body_angvel_std,
        c.root_pos_std,
        c.root_ori_std,
    )
    track = sum(
        weight * jnp.exp(-err / std**2)
        for err, std, weight in zip(
            errors, widths, (1, 1, 1, 1, 0.5, 0.5), strict=False
        )
    )
    rate = ((a - previous) ** 2).sum(-1)
    limit = (jax.nn.relu(q - soft_hi) + jax.nn.relu(soft_lo - q)).sum(-1)
    return (track + c.w_action_rate * rate + c.w_joint_limit * limit) * 0.02


def soft_termination(m, c, state, f):
    p, rotation = state[:2]
    ez = jnp.abs(m["root_p"][f][..., 2] - p[..., 2])
    et = jnp.abs(m["root_R"][f][..., 2, 2] - rotation[..., 2, 2])
    if c.soft_termination_mode == "normalized_max":
        if not (c.terminate_height or c.terminate_tilt):
            return jnp.zeros_like(ez)
        height_error = (
            ez / c.term_height if c.terminate_height else jnp.zeros_like(ez)
        )
        tilt_error = (
            et / c.term_tilt if c.terminate_tilt else jnp.zeros_like(et)
        )
        return jax.nn.sigmoid(
            (jnp.maximum(height_error, tilt_error) - 1) / 0.05
        )
    height = (
        1 - jax.nn.sigmoid((ez - c.term_height) / 0.02)
        if c.terminate_height
        else jnp.ones_like(ez)
    )
    tilt = (
        1 - jax.nn.sigmoid((et - c.term_tilt) / 0.04)
        if c.terminate_tilt
        else jnp.ones_like(et)
    )
    return 1 - height * tilt


def release_kinematics(kin, body_names, recipe=None):
    """Select the release bodies without changing policy/Critic kinematics."""
    from holomotion.src.env.reference_tracking.release_objective import (
        fk_bodies,
    )

    selected = fk_bodies(recipe)
    names = tuple(body_names)
    missing = [name for name in selected if name not in names]
    if missing:
        raise ValueError(f"Release kinematics lacks required bodies: {missing}")
    if len(set(names)) != len(names):
        raise ValueError("Release kinematics requires unique body names")
    return dict(kin, tracked_idx=tuple(names.index(name) for name in selected))


def release_reward_termination(
    kin, m, c, state, f, action, previous_action, previous_qd, soft_lo, soft_hi, running_ref_height=None, applied_torque=None, heft_context=None
):
    """Evaluate the shared objective on predicted and reference 16-body FK.

    All reference fields use the native frame domain, including q/qd. This
    deliberately avoids substituting the old 14-body reward cache for the
    release body's ankle-pitch links. Accelerations use the actual previous
    imagined control state, rather than a repeated reset value.
    """
    from holomotion.src.env.reference_tracking.release_objective import (
        fk_bodies,
        release_objective,
    )

    selected = fk_bodies(c.tracking_recipe)
    if len(kin["tracked_idx"]) != len(selected):
        raise ValueError("Release FK body count differs from the shared contract")
    rotation = m["root_R"][f]
    reference_state = (
        m["root_p"][f],
        rotation,
        mv3(rotation, m["root_v_local"][f]),
        mv3(rotation, m["root_w_local"][f]),
        m["q"][f],
        m["qd"][f],
    )
    return release_objective(
        jnp,
        c.tracking_recipe,
        selected,
        state,
        forward_kinematics(kin, state),
        reference_state,
        forward_kinematics(kin, reference_state),
        action,
        previous_action,
        previous_qd,
        soft_lo,
        soft_hi,
        running_ref_height=running_ref_height,
        applied_torque=applied_torque,
        heft_context=heft_context,
    )


def critic_features(kin, m, state, f, xi, *, positions_only=False):
    p, rotation, _, _, q, _ = state
    ht = tr3(yaw_mat(rotation))
    bp = forward_kinematics(kin, state)[0]
    if positions_only:
        rbp = anchored_reference_positions(m, state, f)
    else:
        rbp, _ = anchored_reference(m, state, f)
    eb = mv3(ht[..., None, :, :], rbp - bp).reshape(*f.shape, -1)
    er = mv3(ht, m["root_p"][f] - p)
    rel = mat_to_6d(mm3(tr3(rotation), m["root_R"][f]))
    return jnp.concatenate(
        (invariant_features(state), m["q"][f] - q, eb, er, rel, xi), -1
    )
