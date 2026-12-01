"""Exact pinned guard reductions, predicates, snapshots and stores."""

import warp as wp

# Match separately rounded Torch square/add operations; never contract FMA.
wp.set_module_options({"fuse_fp": False, "fast_math": False})


@wp.kernel(enable_backward=False)
def record_float(
    mask: wp.array(dtype=wp.bool),
    pre: wp.array2d(dtype=wp.float32),
    current: wp.array2d(dtype=wp.float32),
    before: wp.array2d(dtype=wp.float32),
    after: wp.array2d(dtype=wp.float32),
):
    world, channel = wp.tid()
    if mask[world]:
        before[world, channel] = pre[world, channel]
        after[world, channel] = current[world, channel]


@wp.kernel(enable_backward=False)
def record_int(
    mask: wp.array(dtype=wp.bool),
    pre: wp.array(dtype=wp.int32),
    current: wp.array(dtype=wp.int32),
    before: wp.array(dtype=wp.int32),
    after: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    if mask[world]:
        before[world] = pre[world]
        after[world] = current[world]


@wp.kernel(enable_backward=False)
def park_worlds(
    mask: wp.array(dtype=wp.bool),
    safe: wp.array2d(dtype=wp.float32),
    default_q: wp.array(dtype=wp.float32),
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    ctrl: wp.array2d(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
    actuator_force: wp.array2d(dtype=wp.float32),
    constraint_force: wp.array2d(dtype=wp.float32),
):
    world, channel = wp.tid()
    if mask[world]:
        if channel < qpos.shape[1]:
            qpos[world, channel] = safe[world, channel]
        if channel < qvel.shape[1]:
            qvel[world, channel] = 0.0
        if channel < ctrl.shape[1]:
            ctrl[world, channel] = 0.0
        if channel < target.shape[1]:
            target[world, channel] = default_q[channel]
        if channel < actuator_force.shape[1]:
            actuator_force[world, channel] = 0.0
        if channel < constraint_force.shape[1]:
            constraint_force[world, channel] = 0.0


@wp.kernel(enable_backward=False)
def detect_worlds(
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    ctrl: wp.array2d(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
    qacc: wp.array2d(dtype=wp.float32),
    warmstart: wp.array2d(dtype=wp.float32),
    actuator_force: wp.array2d(dtype=wp.float32),
    constraint_force: wp.array2d(dtype=wp.float32),
    overflow: wp.array(dtype=wp.int32),
    joint_low: wp.array(dtype=wp.float32),
    joint_high: wp.array(dtype=wp.float32),
    joint_speed: wp.array(dtype=wp.float32),
    quaternion_norm: wp.array(dtype=wp.float32),
    angular_norm: wp.array(dtype=wp.float32),
    fuse_norms: int,
    linear_speed: float,
    angular_limit_squared: float,
    capacity_mask: int,
    substep: int,
    phase: int,
    invalid: wp.array(dtype=wp.bool),
    reason: wp.array(dtype=wp.int32),
    first_substep: wp.array(dtype=wp.int32),
    first_phase: wp.array(dtype=wp.int32),
    new_event: wp.array(dtype=wp.bool),
    needs_quarantine: wp.array(dtype=wp.int32),
):
    """Match pinned Torch reductions and anomaly criteria per world."""
    world = wp.tid()
    if fuse_norms != 0:
        # Pinned Torch 2.9.1 CUDA sum: four channels pairwise, three 0/2/1.
        # Small-world/other-runtime configurations retain the Torch fallback.
        a = qpos[world, 3]
        b = qpos[world, 4]
        c = qpos[world, 5]
        d = qpos[world, 6]
        quaternion_norm[world] = (a * a + b * b) + (c * c + d * d)
        x = qvel[world, 3]
        y = qvel[world, 4]
        z = qvel[world, 5]
        angular_norm[world] = (x * x + z * z) + y * y
    finite = bool(True)
    bad_position = bool(False)
    bad_joint = bool(False)
    bad_linear = bool(False)
    bad_control = bool(False)
    for channel in range(qpos.shape[1]):
        if not wp.isfinite(qpos[world, channel]):
            finite = False
    for channel in range(qvel.shape[1]):
        if not wp.isfinite(qvel[world, channel]):
            finite = False
    for channel in range(29):
        q = qpos[world, channel + 7]
        if q < joint_low[channel] or q > joint_high[channel]:
            bad_position = True
        if wp.abs(qvel[world, channel + 6]) > joint_speed[channel]:
            bad_joint = True
        if not wp.isfinite(ctrl[world, channel]) or not wp.isfinite(
            target[world, channel]
        ):
            bad_control = True
    for channel in range(3):
        if wp.abs(qvel[world, channel]) > linear_speed:
            bad_linear = True
    if phase == 2:
        for channel in range(qacc.shape[1]):
            if (
                not wp.isfinite(qacc[world, channel])
                or not wp.isfinite(warmstart[world, channel])
                or not wp.isfinite(actuator_force[world, channel])
                or not wp.isfinite(constraint_force[world, channel])
            ):
                bad_control = True
    bits = int(0)
    if not finite:
        bits = bits | 1
    if quaternion_norm[world] < 0.5 or quaternion_norm[world] > 1.5:
        bits = bits | 2
    if bad_position:
        bits = bits | 4
    if bad_linear:
        bits = bits | 8
    if angular_norm[world] > angular_limit_squared:
        bits = bits | 16
    if bad_joint:
        bits = bits | 32
    if bad_control:
        bits = bits | 64
    if phase == 2 and (overflow[world] & capacity_mask) != 0:
        bits = bits | 128
    new = bits != 0 and not invalid[world]
    new_event[world] = new
    if new:
        first_substep[world] = substep
        first_phase[world] = phase
    reason[world] = reason[world] | bits
    invalid[world] = invalid[world] or bits != 0
    if invalid[world]:
        wp.atomic_or(needs_quarantine, 0, 1)


@wp.kernel(enable_backward=False)
def copy_pre(
    overflow: wp.array(dtype=wp.int32),
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    ctrl: wp.array2d(dtype=wp.float32),
    position_target: wp.array2d(dtype=wp.float32),
    qacc: wp.array2d(dtype=wp.float32),
    qacc_warmstart: wp.array2d(dtype=wp.float32),
    qfrc_actuator: wp.array2d(dtype=wp.float32),
    qfrc_constraint: wp.array2d(dtype=wp.float32),
    pre_overflow: wp.array(dtype=wp.int32),
    pre_qpos: wp.array2d(dtype=wp.float32),
    pre_qvel: wp.array2d(dtype=wp.float32),
    pre_ctrl: wp.array2d(dtype=wp.float32),
    pre_position_target: wp.array2d(dtype=wp.float32),
    pre_qacc: wp.array2d(dtype=wp.float32),
    pre_qacc_warmstart: wp.array2d(dtype=wp.float32),
    pre_qfrc_actuator: wp.array2d(dtype=wp.float32),
    pre_qfrc_constraint: wp.array2d(dtype=wp.float32),
):
    world, channel = wp.tid()
    if channel == 0:
        pre_overflow[world] = overflow[world]
    if channel < qpos.shape[1]:
        pre_qpos[world, channel] = qpos[world, channel]
    if channel < qvel.shape[1]:
        pre_qvel[world, channel] = qvel[world, channel]
    if channel < ctrl.shape[1]:
        pre_ctrl[world, channel] = ctrl[world, channel]
    if channel < position_target.shape[1]:
        pre_position_target[world, channel] = position_target[world, channel]
    if channel < qacc.shape[1]:
        pre_qacc[world, channel] = qacc[world, channel]
    if channel < qacc_warmstart.shape[1]:
        pre_qacc_warmstart[world, channel] = qacc_warmstart[world, channel]
    if channel < qfrc_actuator.shape[1]:
        pre_qfrc_actuator[world, channel] = qfrc_actuator[world, channel]
    if channel < qfrc_constraint.shape[1]:
        pre_qfrc_constraint[world, channel] = qfrc_constraint[world, channel]


@wp.kernel(enable_backward=False)
def clear_control(
    invalid: wp.array(dtype=wp.bool),
    reason: wp.array(dtype=wp.int32),
    first_substep: wp.array(dtype=wp.int32),
    first_phase: wp.array(dtype=wp.int32),
    needs_quarantine: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    invalid[world] = False
    reason[world] = 0
    first_substep[world] = -1
    first_phase[world] = -1
    if world == 0:
        needs_quarantine[0] = 0
