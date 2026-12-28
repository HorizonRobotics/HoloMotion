"""Episode-held target sampling and reference-frame lookup."""
import torch
from holomotion.src.core.representation.sparse_goals import (
    SCHEMA, LATENT_DIM, PROFILE_NAMES, profile_probabilities,
    localization_noise_level, renew_temporal_targets,
)


class TemporalGoalPlan:
    schema = SCHEMA

    def __init__(self, count, *, device="cpu", seed=0, policy_hz=50, localization_noise_m=0.0,
                 target_profile_probabilities=(0.2, 0.6, 0.2)):
        if policy_hz != 50 or count < 1:
            raise ValueError("Sparse A requires the original 50Hz control rate")
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.profile_probabilities = profile_probabilities(target_profile_probabilities)
        self.profile_weights = torch.tensor(self.profile_probabilities, device=self.device)
        self.localization_noise_m = localization_noise_level(localization_noise_m)
        self.localization_generator = torch.Generator(device=self.device).manual_seed(seed + 17389)
        self.profiles = torch.zeros(count, dtype=torch.long, device=self.device)
        self.gaps = torch.ones_like(self.profiles)
        self.targets = self.profiles.new_zeros((count, 5))
        self.visible = self.targets.bool()
        self.noise = torch.zeros(count, LATENT_DIM, device=self.device)
        self.initialized = self.profiles.bool()
        self.slots = torch.arange(1, 6, device=self.device)
        self.episode_counts = self.profiles.new_zeros((3,))
        self.frame_counts = torch.zeros_like(self.episode_counts)

    def clear(self, indices):
        self.initialized[torch.as_tensor(indices, device=self.device, dtype=torch.long)] = False

    def profile_counts(self):
        return dict(order=list(PROFILE_NAMES), episodes=self.episode_counts.tolist(),
                    captured_frames=self.frame_counts.tolist())

    def update(self, frames, lengths):
        frames = frames.to(device=self.device, dtype=torch.long)
        lengths = lengths.to(device=self.device, dtype=torch.long)
        ids = (~self.initialized).nonzero().flatten()
        n = len(ids)
        if n:
            rng = dict(device=self.device, generator=self.generator)
            profile = torch.multinomial(self.profile_weights, n, replacement=True, generator=self.generator)
            self.profiles[ids] = profile
            self.episode_counts += torch.bincount(profile, minlength=3)
            mid, sparse = torch.randint(2, 6, (n,), **rng), torch.randint(6, 11, (n,), **rng)
            self.gaps[ids] = torch.where(profile == 0, 1, torch.where(profile == 1, mid, sparse))
            visible = torch.rand(n, 5, **rng) < 0.8
            visible[profile == 0] = True
            rows = (profile == 2).nonzero().flatten()
            visible[rows] = False
            visible[rows, torch.randint(5, (len(rows),), **rng)] = True
            self.visible[ids] = visible
            self.noise[ids] = torch.randn(n, LATENT_DIM, **rng)
            self.targets[ids] = frames[ids, None] + self.gaps[ids, None] * self.slots
            self.initialized[ids] = True

        self.targets = renew_temporal_targets(self.targets, frames, lengths, self.visible, self.gaps, self.slots)
        offsets = self.targets - frames[:, None]
        self.frame_counts += torch.bincount(self.profiles, minlength=3)
        return offsets, (self.targets < lengths[:, None]) & (offsets > 0)


def gather_goal_values(batch, clips, target_frames, body_ids, root_position, root_quat, *, hold_last_valid=False):
    """Read held reference frames without making clamped frames valid."""
    from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
    from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
    from holomotion.src.core.representation.link_observation.link_observation import quat_multiply_wxyz
    from holomotion.src.core.representation.link_observation.link_observation import quat_to_rot6d_xz_wxyz
    from holomotion.src.core.representation.reference_prefix import resolve_reference_tensor_key

    lengths = batch.lengths.index_select(0, clips)
    valid = (target_frames >= 0) & (target_frames < lengths[:, None])
    safe = torch.minimum(target_frames.clamp_min(0), (lengths - 1)[:, None])
    if hold_last_valid:
        valid = (lengths > 0)[:, None] & (target_frames >= 0)

    def gather(key):
        name = resolve_reference_tensor_key(batch_tensors=batch.tensors, base_key=key, prefix="ref_")
        return batch.tensors[name][clips[:, None], safe].index_select(2, body_ids)

    positions = gather("rg_pos")
    rotations_xyzw = gather("rb_rot")
    rotations = torch.cat((rotations_xyzw[..., 3:], rotations_xyzw[..., :3]), dim=-1)
    inverse = quat_conjugate_wxyz(root_quat)[:, None, None, :]
    pos = quat_apply_wxyz(inverse, positions - root_position[:, None, None, :])
    rot = quat_to_rot6d_xz_wxyz(quat_multiply_wxyz(inverse, rotations))
    values = torch.cat((pos, rot), -1)
    return torch.where(valid[..., None, None], values, 0.0), valid
