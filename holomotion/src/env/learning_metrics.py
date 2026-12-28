# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Raw, mergeable native tracking learning windows with explicit denominators."""

import torch


class TrackingLearningMetrics:
    def __init__(self, num_envs, device, reward_specs, policy_dt, max_episode_steps, mode_names=()):
        self.num_envs = num_envs
        self.specs = {name: spec for name, spec in reward_specs.items()
                      if not name.startswith("_") and float(spec.get("weight", 0)) != 0}
        self.dt = float(policy_dt)
        self.horizon = int(max_episode_steps)
        self.episode_returns = torch.zeros(num_envs, device=device)
        self.device = device
        self.mode_names = tuple(mode_names)
        if len(set(self.mode_names)) != len(self.mode_names):
            raise ValueError('Duplicate metric mode names')
        self._clear_window()

    def _clear_window(self):
        self.sums = torch.zeros(9, dtype=torch.float64, device=self.device)
        self.components = {name: torch.zeros((), dtype=torch.float64, device=self.device) for name in self.specs}
        self.max_speed = torch.zeros((), device=self.device)
        self.velocity_termination_counts = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.mode_sums = torch.zeros((len(self.mode_names), 4), dtype=torch.float64, device=self.device)

    def reset(self):
        self.episode_returns.zero_()

    @torch.no_grad()
    def record(self, reward, done, timeout, info, *, step_mode_indices=None):
        if self.mode_names:
            if step_mode_indices is None or step_mode_indices.shape != reward.shape:
                raise ValueError('Mode metrics require pre-reset indices for each step row')
            # Attribute to the mode that produced the transition, before lifecycle
            # reset/clip realignment can assign the next mode. No host sync/RNG.
            values = torch.stack((torch.ones_like(reward), reward,
                                  info['terminated'].to(reward.dtype), timeout.to(reward.dtype)), dim=1)
            self.mode_sums.index_add_(0, step_mode_indices, values.double())
        terms = info.get('termination_terms', {})
        velocity = terms.get('joint_vel_out_of_manual_limit', torch.zeros_like(done))
        other = torch.zeros_like(done)
        for name, mask in terms.items():
            if name != 'joint_vel_out_of_manual_limit':other |= mask
        height = terms.get('anchor_ref_z_far', torch.zeros_like(done))
        self.velocity_termination_counts[0] += velocity.sum()
        self.velocity_termination_counts[1] += (velocity & ~other).sum()
        self.velocity_termination_counts[2] += (velocity & height).sum()
        self.episode_returns += reward
        ids = info["terminal_env_ids"]
        lengths = info["terminal_episode_steps"].to(torch.float64)
        returns = self.episode_returns[ids].to(torch.float64)
        self.sums[0] += self.num_envs
        self.sums[1] += reward.double().sum()
        self.sums[2] += ids.numel()
        self.sums[3] += returns.sum()
        self.sums[4] += lengths.sum()
        self.sums[5] += (returns / lengths.clamp_min(1)).sum()
        self.sums[6] += info["terminated"].sum()
        self.sums[7] += timeout.sum()
        self.sums[8] += info["reference_reset_ids"].numel()
        for name, value in info["reward_terms"].items():
            self.components[name] += value.double().sum()
        self.max_speed = torch.maximum(self.max_speed, info["max_abs_joint_velocity"])
        # Clip exhaustion is not a completed episode and must not clear return.
        self.episode_returns[ids] = 0

    def pop_window(self):
        values = self.sums.cpu().tolist()
        steps, reward, count, returns, lengths, per_step, failures, timeouts, clips = values
        result = {"environment_steps": int(steps), "reward_sum": reward,
            "completed_episodes": int(count), "completed_episode_return_sum": returns,
            "completed_episode_length_steps_sum": lengths,
            "completed_episode_reward_per_step_sum": per_step,
            "failure_count": int(failures), "timeout_count": int(timeouts),
            "clip_realign_count": int(clips), "policy_dt_s": self.dt,
            "configured_horizon_steps": self.horizon,
            "configured_horizon_s": self.horizon * self.dt,
            "reward_per_step_mean": reward / steps if steps else None,
            "reward_per_second_mean": reward / (steps * self.dt) if steps else None,
            "completed_episode_return_mean": returns / count if count else None,
            "completed_episode_length_steps_mean": lengths / count if count else None,
            "completed_episode_length_s_mean": lengths * self.dt / count if count else None,
            "completed_episode_reward_per_step_mean": per_step / count if count else None,
            "max_abs_joint_velocity_rad_s": float(self.max_speed)}
        result["reward_components"] = {name: {"raw_sum": float(value),
            "raw_per_step_mean": float(value) / steps if steps else None,
            "weighted_dt_per_step_mean": float(value) * float(self.specs[name]["weight"]) * self.dt / steps if steps else None}
            for name, value in self.components.items()}
        if self.mode_names:
            result['step_mode_metrics'] = {
                name: {'environment_steps': int(row[0]), 'reward_sum': row[1],
                       'reward_per_step_mean': row[1] / row[0] if row[0] else None,
                       'failure_count': int(row[2]), 'timeout_count': int(row[3])}
                for name, row in zip(self.mode_names, self.mode_sums.cpu().tolist())}
            result['step_mode_metrics_scope'] = 'Pre-reset transition mode; failure/timeout may overlap. Not whole-episode return attribution.'
        # All ranks enter pop_window once per PPO update. Reduce the raw
        # numerator/denominators together; mean-of-rank-ratios is biased.
        global_totals = torch.cat((self.velocity_termination_counts, self.sums[[0, 2]]))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(global_totals, op=torch.distributed.ReduceOp.SUM)
        hits, exclusive, with_height, global_steps, global_episodes = global_totals.cpu().tolist()
        result.update(joint_velocity_termination_count=int(hits),
            joint_velocity_only_termination_count=int(exclusive),
            joint_velocity_and_height_termination_count=int(with_height),
            joint_velocity_termination_episode_fraction=hits/global_episodes if global_episodes else None,
            joint_velocity_termination_step_fraction=hits/global_steps if global_steps else None,
            joint_velocity_termination_global_episode_denominator=int(global_episodes),
            joint_velocity_termination_global_step_denominator=int(global_steps),
            joint_velocity_termination_scope='All-rank summed counts per PPO update. Overlapping height/tilt/timeouts count once in the velocity numerator. Clip realignment is excluded from completed episodes.')
        self._clear_window()
        return result
