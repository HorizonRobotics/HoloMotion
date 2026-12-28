"""Differentiable scalar-first quaternion operations shared by dynamics and FK."""

import math
import torch


def quat_multiply(left, right):
    lw, lv = left[..., :1], left[..., 1:]
    rw, rv = right[..., :1], right[..., 1:]
    return torch.cat(
        (
            lw * rw - (lv * rv).sum(-1, keepdim=True),
            lw * rv + rw * lv + torch.cross(lv, rv, dim=-1),
        ),
        -1,
    )


def quat_conjugate(value):
    return torch.cat((value[..., :1], -value[..., 1:]), -1)


def unit_quaternion(value):
    return value / value.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def quat_rotate(quat, vector):
    quat = unit_quaternion(quat)
    cross = 2 * torch.cross(quat[..., 1:], vector, dim=-1)
    return (
        vector
        + quat[..., :1] * cross
        + torch.cross(quat[..., 1:], cross, dim=-1)
    )


def quat_exp(rotation_vector):
    angle = rotation_vector.norm(dim=-1, keepdim=True)
    scale = 0.5 * torch.sinc(angle / (2 * math.pi))
    return torch.cat((torch.cos(0.5 * angle), rotation_vector * scale), -1)


def quat_log(value):
    value = unit_quaternion(value)
    value = torch.where(value[..., :1] < 0, -value, value)
    vector = value[..., 1:]
    length = vector.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(length, value[..., :1])
    scale = torch.where(
        length > 1e-6, angle / length.clamp_min(1e-12), 2 + length.square() / 3
    )
    return vector * scale
