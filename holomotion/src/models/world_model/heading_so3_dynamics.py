"""Reference SuperMimic heading/SO(3) dynamics and measured 33-value context.

Equations and normalization follow supermimic_vibed a1508d42 networks.py,
mdp.py and rotations.py. No simulator, randomization or extra learned head.
"""

import torch
from torch.nn import functional as F
from holomotion.src.models.world_model.rotation_ops import mm3
from holomotion.src.models.world_model.rotation_ops import mv3


def quaternion_to_matrix(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(q.shape[:-1] + (3, 3))


def matrix_to_quaternion(m):
    a, b, c = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    w = ((1 + a + b + c).clamp_min(1e-10)).sqrt() / 2
    x = ((1 + a - b - c).clamp_min(1e-10)).sqrt() / 2
    y = ((1 - a + b - c).clamp_min(1e-10)).sqrt() / 2
    z = ((1 - a - b + c).clamp_min(1e-10)).sqrt() / 2
    candidates = torch.stack(
        (
            torch.stack(
                (
                    w,
                    (m[..., 2, 1] - m[..., 1, 2]) / (4 * w),
                    (m[..., 0, 2] - m[..., 2, 0]) / (4 * w),
                    (m[..., 1, 0] - m[..., 0, 1]) / (4 * w),
                ),
                -1,
            ),
            torch.stack(
                (
                    (m[..., 2, 1] - m[..., 1, 2]) / (4 * x),
                    x,
                    (m[..., 0, 1] + m[..., 1, 0]) / (4 * x),
                    (m[..., 0, 2] + m[..., 2, 0]) / (4 * x),
                ),
                -1,
            ),
            torch.stack(
                (
                    (m[..., 0, 2] - m[..., 2, 0]) / (4 * y),
                    (m[..., 0, 1] + m[..., 1, 0]) / (4 * y),
                    y,
                    (m[..., 1, 2] + m[..., 2, 1]) / (4 * y),
                ),
                -1,
            ),
            torch.stack(
                (
                    (m[..., 1, 0] - m[..., 0, 1]) / (4 * z),
                    (m[..., 0, 2] + m[..., 2, 0]) / (4 * z),
                    (m[..., 1, 2] + m[..., 2, 1]) / (4 * z),
                    z,
                ),
                -1,
            ),
        ),
        -2,
    )
    index = torch.stack((w, x, y, z), -1).argmax(-1)
    q = torch.gather(
        candidates, -2, index[..., None, None].expand(index.shape + (1, 4))
    ).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def heading_matrix(rotation):
    x, y = rotation[..., 0, 0], rotation[..., 1, 0]
    norm = (x * x + y * y + 1e-9).sqrt()
    c, s = x / norm, y / norm
    zero = torch.zeros_like(c)
    one = torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(
        rotation.shape[:-2] + (3, 3)
    )


def so3_exp(vector, *, elementwise=False):
    theta2 = vector.square().sum(-1, keepdim=True)
    theta = (theta2 + 1e-12).sqrt()
    small = theta2 < 1e-8
    a = torch.where(small, 1 - theta2 / 6, theta.sin() / theta)
    b = torch.where(
        small, 0.5 - theta2 / 24, (1 - theta.cos()) / (theta2 + 1e-12)
    )
    x, y, z = vector.unbind(-1)
    o = torch.zeros_like(x)
    cross = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(
        vector.shape[:-1] + (3, 3)
    )
    eye = torch.eye(3, device=vector.device, dtype=vector.dtype).expand(
        cross.shape
    )
    return (
        eye
        + a[..., None] * cross
        + b[..., None] * (mm3(cross, cross, elementwise=elementwise))
    )


def so3_log(rotation):
    q = matrix_to_quaternion(rotation)
    v = q[..., 1:]
    norm = v.norm(dim=-1, keepdim=True)
    half = torch.atan2(norm, q[..., :1])
    scale = torch.where(
        norm < 1e-6, 2 / q[..., :1].clamp_min(1e-6), 2 * half / (norm + 1e-12)
    )
    return v * scale


def _rotate(rotation, vector, *, elementwise=False):
    return mv3(rotation, vector, elementwise=elementwise)


def invariant_features(state, *, elementwise=False):
    if state.shape[-1] != 71:
        raise ValueError("Reference features require State71")
    rotation = quaternion_to_matrix(state[..., 3:7])
    inverse = rotation.transpose(-1, -2)
    heading = heading_matrix(rotation)
    tilt = (mm3(heading.transpose(-1, -2), rotation, elementwise=elementwise))[
        ..., :, :2
    ].reshape(state.shape[:-1] + (6,))
    return torch.cat(
        (
            state[..., 2:3],
            tilt,
            _rotate(inverse, state[..., 7:10], elementwise=elementwise),
            _rotate(inverse, state[..., 10:13], elementwise=elementwise),
            state[..., 13:],
        ),
        -1,
    )


def targets(state, next_state, *, elementwise=False):
    rotation = quaternion_to_matrix(state[..., 3:7])
    next_rotation = quaternion_to_matrix(next_state[..., 3:7])
    inverse = rotation.transpose(-1, -2)
    heading = heading_matrix(rotation)
    return torch.cat(
        (
            _rotate(
                heading.transpose(-1, -2),
                next_state[..., :3] - state[..., :3],
                elementwise=elementwise,
            ),
            so3_log(mm3(inverse, next_rotation, elementwise=elementwise)),
            _rotate(
                inverse,
                next_state[..., 7:10] - state[..., 7:10],
                elementwise=elementwise,
            ),
            _rotate(
                inverse,
                next_state[..., 10:13] - state[..., 10:13],
                elementwise=elementwise,
            ),
            next_state[..., 13:] - state[..., 13:],
        ),
        -1,
    )


def integrate(state, delta, *, elementwise=False):
    rotation = quaternion_to_matrix(state[..., 3:7])
    heading = heading_matrix(rotation)
    orientation = matrix_to_quaternion(
        mm3(
            rotation,
            so3_exp(delta[..., 3:6], elementwise=elementwise),
            elementwise=elementwise,
        )
    )
    return torch.cat(
        (
            state[..., :3]
            + _rotate(heading, delta[..., :3], elementwise=elementwise),
            orientation,
            state[..., 7:10]
            + _rotate(rotation, delta[..., 6:9], elementwise=elementwise),
            state[..., 10:13]
            + _rotate(rotation, delta[..., 9:12], elementwise=elementwise),
            state[..., 13:] + delta[..., 12:],
        ),
        -1,
    )


def normalize_physics_context(context):
    if context.shape[-1] != 33:
        raise ValueError(
            "Reference context is friction1 + joint offsets29 + torso COM offset3"
        )
    return torch.cat(
        (
            (context[..., :1] - 0.75) / 0.45,
            context[..., 1:30] / 0.01,
            context[..., 30:33] / 0.05,
        ),
        -1,
    )
