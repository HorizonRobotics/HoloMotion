"""Prior-only Model-Based RL inputs derived from the replayed temporal goal plan."""

import torch

from holomotion.src.core.representation.link_observation.feature_noise import add_link_feature_noise
from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_multiply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_to_rot6d_xz_wxyz
from holomotion.src.core.representation.link_observation.link_observation import root_orientation_from_gravity
from holomotion.src.env.mjlab.components.sparse_goals import _GoalNoiseFeatures
from holomotion.src.core.representation.sparse_goals import pack_goals_tensor
from holomotion.src.core.representation.sparse_goals import renew_temporal_targets


def prior_commands(state, proprio, reference, targets, offsets, visible, command_noise, localization_noise_m):
    envs = torch.arange(state.shape[0], device=state.device)[:, None]
    safe = targets.clamp(0, reference.link_pos.shape[1] - 1)
    valid = reference.valid[envs, safe] & (offsets > 0)
    position = state[:, :3]
    if localization_noise_m:
        position = position + torch.empty_like(position).uniform_(-localization_noise_m, localization_noise_m)
    orientation = root_orientation_from_gravity(state[:, 3:7], proprio[:, :3])
    inverse = quat_conjugate_wxyz(orientation)[:, None, None]
    local_pos = quat_apply_wxyz(inverse, reference.link_pos[envs, safe] - position[:, None, None])
    local_rot = quat_to_rot6d_xz_wxyz(quat_multiply_wxyz(inverse, reference.link_quat_wxyz[envs, safe]))
    features = _GoalNoiseFeatures(local_pos, local_rot, valid[..., None].expand_as(local_pos[..., 0]))
    features = add_link_feature_noise(features, command_noise, enabled=True)
    values = torch.cat((features.target_pos, features.target_rot6d), -1)
    return pack_goals_tensor(values, offsets.to(state), valid.to(state), reference.mask, visible)


class ImaginedTemporalGoals:
    def __init__(self, batch):
        self.targets = batch["sparse_goal_targets"]
        self.lengths = batch["sparse_goal_length"]
        self.visible = batch["sparse_goal_visible"]
        self.gaps = batch["sparse_goal_gap"]
        self.slots = torch.arange(1, 6, device=self.targets.device)
        self.frames = torch.zeros_like(self.lengths)

    def commands(self, state, proprio, reference, step, observation_noise, localization_noise_m):
        frame = self.frames + step
        self.targets = renew_temporal_targets(self.targets, frame, self.lengths, self.visible, self.gaps, self.slots)
        return prior_commands(state, proprio, reference, self.targets, self.targets - frame[:, None],
                              self.visible, observation_noise, localization_noise_m)
