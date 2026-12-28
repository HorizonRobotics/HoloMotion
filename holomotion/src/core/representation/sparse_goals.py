"""Episode-held temporal goals in the measured pelvis frame."""

import math
from collections.abc import Mapping

import torch

from holomotion.src.core.representation.command_masks import MODES
from holomotion.src.core.representation.command_masks import mask_commands

SCHEMA = "actual_pelvis_temporal_goals_v1"
LATENT_DIM = 64
PROFILE_NAMES = ("dense", "intermediate", "sparse")
MAX_TARGET_OFFSET = 5 * 10


def sparse_mode_weights(weights):
    if weights and weights.get("Pelvis-1", 0) > 0:
        raise ValueError("Sparse A supports 14/5/3 body modes")
    return weights or dict.fromkeys(("VR-3", "VR-5", "WholeBody-14"), 1.)


def native_spatial_modes(weights=None):
    """Resolve episode-level Model-Based RL masks, separate from supervised replay modes."""
    if weights is None:
        return ("VR-3", "VR-5", "WholeBody-14"), None
    if not isinstance(weights, Mapping) or not weights or set(weights) - MODES.keys():
        raise ValueError("spatial_mode_weights must name supported control modes")
    if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in weights.values()) or not any(weights.values())):
        raise ValueError("spatial_mode_weights must be finite, nonnegative and nonzero")
    return tuple(weights), dict(weights)




def require_goal_origin(dataset):
    if any(meta.get("sparse_condition_schema") != SCHEMA for _, meta in dataset.rows):
        raise ValueError("Sparse dataset and model goal origin differ")


def profile_probabilities(values):
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("Profile probabilities require dense/intermediate/sparse")
    if any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Profile probabilities must be finite and nonnegative")
    if not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Profile probabilities must sum to one")
    return tuple(float(x) for x in values)


def localization_noise_level(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Localization noise must be finite nonnegative metres")
    return float(value)


def require_localization_noise(dataset, expected):
    expected = localization_noise_level(expected)
    if any(localization_noise_level(meta.get("sparse_localization_noise_m", 0.0)) != expected
           for _, meta in dataset.rows):
        raise ValueError("Sparse data localization noise differs from configuration")


def sparse_field_shapes(c):
    return dict(
        sparse_dense_values=(5, c.num_links, 9),
        sparse_dense_valid=(5,),
        sparse_prior_values=(5, c.num_links, 9),
        sparse_offsets=(5,),
        sparse_valid=(5,),
        sparse_visible=(5,),
        sparse_profile=(),
        sparse_noise=(LATENT_DIM,),
    )


def pack_goals(values, offsets, valid, mode, visible=None):
    return mask_commands(values, offsets, valid, mode, locomotion_eligible=False,
                         visible=visible)[:, :-1]


def pack_goals_tensor(values, offsets, valid, body_masks, visible=None):
    mask = body_masks[:, None, :] * valid[..., None]
    if visible is not None:
        mask = mask * visible[..., None]
    poses = torch.where(mask[..., None] > 0, values, 0.0).flatten(2)
    return torch.cat((poses, mask, offsets[..., None], valid[..., None]), -1)




def renew_temporal_targets(targets, frames, lengths, visible, gaps, slots):
    # Renew when the earliest visible valid goal expires, with slot one as fallback.
    sentinel = torch.iinfo(targets.dtype).max
    first = targets.masked_fill(~(visible & (targets < lengths[:, None])), sentinel).min(-1).values
    first = torch.where(first == sentinel, targets[:, 0], first)
    return torch.where((frames >= first)[:, None], frames[:, None] + gaps[:, None] * slots, targets)
