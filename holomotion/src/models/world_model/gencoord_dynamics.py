# SPDX-License-Identifier: Apache-2.0
"""Official SuperMimic GenCoord output integration and physical-space loss.

Equations follow HybridRobotics/supermimic abc124c1bd5976341034668af3d12c087f2f1f55:
representations.py (GenCoordRepresentation and _root_loss_blocks),
learners/wm_learner.py (WorldModelLearnerCfg and _compute_losses).
State71 retains this project's joint/frame order; this module changes only
the prediction and loss contract, not the policy or WM input representation.
"""

import torch

from holomotion.src.models.world_model.heading_so3_dynamics import quaternion_to_matrix


def integrate(state, prediction, *, dt, decimation):
    """Integrate 35 current-body-frame velocity increments into State71."""
    from holomotion.src.core.math.quaternion_wxyz import quat_conjugate
    from holomotion.src.core.math.quaternion_wxyz import quat_multiply
    from holomotion.src.core.math.quaternion_wxyz import quat_rotate
    from holomotion.src.core.math.quaternion_wxyz import unit_quaternion

    if state.shape[-1] != 71 or prediction.shape != (*state.shape[:-1], 35):
        raise ValueError(
            "Official GenCoord expects State71 and velocity increments35"
        )
    quat = unit_quaternion(state[..., 3:7])
    inverse = quat_conjugate(quat)
    v_body = quat_rotate(inverse, state[..., 7:10])
    w_body = quat_rotate(inverse, state[..., 10:13])
    dv, dw, dv_joint = (
        prediction[..., :3],
        prediction[..., 3:6],
        prediction[..., 6:],
    )
    coefficient = (decimation + 1) / (2 * decimation)
    next_v = quat_rotate(quat, v_body + dv)
    next_w = quat_rotate(quat, w_body + dw)
    next_pos = (
        state[..., :3] + quat_rotate(quat, v_body + coefficient * dv) * dt
    )
    world_rotation = quat_rotate(quat, w_body + coefficient * dw) * dt
    # Match the upstream world-frame axis-angle quaternion update, including
    # its near-zero regularization and left multiplication.
    norm = (world_rotation.square().sum(-1, keepdim=True) + 1e-8).sqrt()
    half = norm / 2
    delta_quat = torch.cat(
        (half.cos(), half.sin() * world_rotation / norm), -1
    )
    next_quat = unit_quaternion(quat_multiply(delta_quat, quat))
    next_joint_pos = (
        state[..., 13:42] + (state[..., 42:71] + coefficient * dv_joint) * dt
    )
    return torch.cat(
        (
            next_pos,
            next_quat,
            next_v,
            next_w,
            next_joint_pos,
            state[..., 42:71] + dv_joint,
        ),
        -1,
    )
