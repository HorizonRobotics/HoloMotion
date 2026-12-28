"""Native task configuration and observation capture for sparse goals."""
from dataclasses import dataclass
import torch
from holomotion.src.core.representation.command_masks import MODES
from holomotion.src.core.representation.sparse_goals import native_spatial_modes
from holomotion.src.data.reference.temporal_goals import gather_goal_values


def configure_native_spatial_modes(config, weights=None):
    """Configure the native command sampler used by collection and imagined replay."""
    from omegaconf import open_dict

    modes, weights = native_spatial_modes(weights)
    links = list(config.link_observation.link_names)
    candidates = {name: [links[index] for index in MODES[name]] for name in modes}
    with open_dict(config):
        masks = [config.link_observation.mask]
        if "link_observation" in config.env.config:
            masks.append(config.env.config.link_observation.mask)
        for mask in masks:
            if mask.strategy != "modes":
                raise ValueError("Model-Based RL requires named link mode sampling")
            mask.mode_candidates = candidates
            mask.mode_weights = weights


@dataclass(frozen=True)
class _GoalNoiseFeatures:
    target_pos: torch.Tensor
    target_rot6d: torch.Tensor
    effective_mask: torch.Tensor
    position_error: None = None
    rotation_error6d: None = None


def capture_goals(env, contract, plan, qpos, proprio=None):
    from holomotion.src.core.representation.link_observation.link_observation import root_orientation_from_gravity
    from holomotion.src.core.representation.link_observation.feature_noise import add_link_feature_noise

    batch = env.cache.current_batch
    clips, frames = env.command._clip_indices, env.command._frame_indices
    lengths = batch.lengths.index_select(0, clips)
    offsets, valid = plan.update(frames, lengths)
    orientation = qpos[:, 3:7]
    if proprio is not None:
        orientation = root_orientation_from_gravity(orientation, proprio[:, :3])
    names = list(env.observation.fk.body_names)
    ids = torch.tensor([names.index(name) for name in contract.link_names], device=frames.device)
    dense_frames = frames[:, None] + plan.slots
    enabled = not getattr(env.command, "_is_evaluating", False)
    root_position = qpos[:, :3]
    if enabled and plan.localization_noise_m:
        # Share one position reading across bodies and both goal streams.
        draw = torch.rand(root_position.shape, device=root_position.device, dtype=root_position.dtype,
                          generator=plan.localization_generator)
        root_position = root_position + (2 * draw - 1) * plan.localization_noise_m
    prior, prior_valid = gather_goal_values(batch, clips, plan.targets, ids, root_position, orientation)
    noise_config = getattr(env.observation, "config", {}).get("command_noise")

    def corrupt(values, valid):
        mask = valid[..., None].expand(-1, -1, contract.num_links)
        features = _GoalNoiseFeatures(values[..., :3], values[..., 3:], mask)
        result = add_link_feature_noise(features, noise_config, enabled=enabled, generator=plan.generator)
        return torch.cat((result.target_pos, result.target_rot6d), -1)

    dense, dense_valid = gather_goal_values(batch, clips, dense_frames, ids, root_position, orientation)
    dense = corrupt(dense, dense_valid)
    prior = corrupt(prior, prior_valid)
    # Dense prior/posterior share the same observed five-frame reference.
    prior = torch.where((plan.profiles == 0)[:, None, None, None], dense, prior)
    return dict(
        sparse_dense_values=dense,
        sparse_dense_valid=dense_valid.float(),
        sparse_prior_values=prior,
        sparse_offsets=offsets.float(),
        sparse_valid=(valid & prior_valid).float(),
        sparse_visible=plan.visible.float(),
        sparse_profile=plan.profiles.float(),
        sparse_noise=plan.noise.clone(),
    )
