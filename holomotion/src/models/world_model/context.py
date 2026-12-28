"""Measured-physics input layout and differentiable command-memory updates."""

import torch
from holomotion.src.models.world_model.heading_so3_dynamics import normalize_physics_context

CONTEXT_DIM = 122


def normalize_collection_context(context):
    if context.shape[-1] < CONTEXT_DIM:
        raise ValueError(
            "Measured collection context is shorter than the base layout"
        )
    return torch.cat(
        (
            normalize_physics_context(context[..., :33]),
            (context[..., 33:91] - 1) / 0.1,
            context[..., 91:92] / 2,
            context[..., 92:],
        ),
        -1,
    )


def advance_collection_context(context, action, nominal_default, action_scale):
    target = nominal_default + context[..., 1:30] + action_scale * action
    return torch.cat(
        (
            context[..., :92],
            target,
            torch.zeros_like(context[..., 121:122]),
            context[..., 122:],
        ),
        -1,
    )
