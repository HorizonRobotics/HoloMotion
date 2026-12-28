"""Source-conditioned adaptation of SuperMimic ReturnSampler (abc124c).

Official gamma/.99, horizon20, memory256, steepness25, explore.5/keep.1.
Track real (dt-scaled) rewards, not imagined returns or Critic predictions.
Only current cache-window bins and a 20-step buffer live on the device.
Window/mirror-keyed CPU history survives cache swaps. No reference payloads.
"""
from __future__ import annotations

import math
import torch


DEFAULTS = dict(gamma=.99, horizon=20, memory=256, steepness=25.,
                explore=.5, keep=.1, bin_frames=50)


def real_reward_upper_bound(specs, policy_dt):
    """Native alive and exponential rewards are <=1 before weight/dt scaling."""
    positive = {name: term for name, term in specs.items()
                if not name.startswith('_') and float(term.get('weight', 0)) > 0}
    if any(name != 'is_alive' and not name.endswith('_exp') for name in positive):
        raise ValueError('Low-return reward bound requires bounded positive native terms')
    return sum(float(term['weight']) for term in positive.values()) * policy_dt


class LowReturnSampler:
    def __init__(self, cache, config, num_envs, max_step_reward, n_future_frames=5, device='cpu'):
        unknown = set(config) - {'enabled', *DEFAULTS}
        if unknown:
            raise ValueError('Unknown low-return settings: ' + str(sorted(unknown)))
        self.config = {k: config.get(k, v) for k, v in DEFAULTS.items()}
        c = self.config
        if not all(type(c[k]) is int and c[k] > 0 for k in ('horizon', 'memory', 'bin_frames')):
            raise ValueError('Low-return horizon, memory and bin size must be positive integers')
        if not all(type(c[k]) in (int, float) and math.isfinite(c[k]) for k in ('gamma', 'steepness', 'explore', 'keep')):
            raise ValueError('Low-return scalar settings must be finite numbers')
        if not (0 < c['gamma'] < 1 and c['steepness'] > 0 and c['explore'] >= 0 and c['keep'] >= 0 and c['explore'] + c['keep'] < 1):
            raise ValueError('Invalid low-return mixture or discount')
        if not math.isfinite(max_step_reward) or max_step_reward <= 0:
            raise ValueError('Low-return sampling requires a positive real step reward bound')
        self.cache, self.future, self.device = cache, n_future_frames, torch.device(device)
        self.v_max = float(max_step_reward) / (1 - c['gamma'])
        self.batch, self.history = None, {}
        self.step, self.updates, self.samples = 0, 0, 0
        shape = (num_envs, c['horizon'])
        self.slots = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.next_slots = torch.zeros_like(self.slots)
        self.rewards = torch.zeros(shape, device=self.device)
        self.terminated = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.clip_end = torch.zeros_like(self.terminated)
        self.timed_out = torch.zeros_like(self.terminated)
        self.refresh()

    def _archive(self):
        if self.batch is not None:
            self.flush()
            for key, value, count, effort in zip(self.keys, self.value.cpu(), self.count.cpu(), self.effort.cpu()):
                self.history[key] = (value.clone(), count.clone(), effort.clone())

    def refresh(self):
        batch = self.cache.current_batch
        if batch is self.batch:
            return
        self._archive()
        indices = batch.window_indices.cpu().tolist()
        flags = getattr(batch, 'mirror_flags', None)
        flags = [False] * len(indices) if flags is None else flags.cpu().tolist()
        lookup, rows, first, lengths = {}, [], [], []
        for slot, (key, length) in enumerate(zip(zip(indices, flags), batch.lengths.cpu().tolist())):
            if key not in lookup:
                lookup[key] = len(first); first.append(slot); lengths.append(length)
            elif lengths[lookup[key]] != length:
                raise ValueError('Duplicate reference-window lengths differ')
            rows.append(lookup[key])
        self.keys = list(lookup)
        self.bins = math.ceil(batch.max_frame_length / self.config['bin_frames'])
        self.clip_rows = torch.tensor(rows, device=self.device)
        self.first_clip = torch.tensor(first, device=self.device)
        self.max_start = (torch.tensor(lengths, device=self.device) - 1 - self.future).clamp_min(0)
        self.valid = torch.arange(self.bins, device=self.device)[None] * self.config['bin_frames'] <= self.max_start[:, None]
        self.num_sources = len(self.cache.source_names) if getattr(self.cache, 'source_sampling_enabled', False) else 1
        self.row_sources = (self.cache.source_indices_for_indices(self.first_clip) if self.num_sources > 1
                            else torch.zeros(len(first), dtype=torch.long, device=self.device))
        restored = [self.history.get(key, (torch.full((self.bins,), self.v_max),
                     torch.zeros(self.bins), torch.zeros(self.bins, dtype=torch.float64))) for key in self.keys]
        if any(any(t.shape != (self.bins,) for t in item) for item in restored):
            raise ValueError('Low-return reference-window bin shape changed')
        self.value, self.count, self.effort = [torch.stack([item[i] for item in restored]).to(self.device) for i in range(3)]
        self.batch = batch
        self.probabilities = None
        self._distribution(add_effort=False)

    @torch.no_grad()
    def record(self, clips, frames, rewards, terminated, clip_end, timed_out):
        self.refresh()
        expected = (self.slots.shape[0],)
        if any(t.shape != expected for t in (clips, frames, rewards, terminated, clip_end, timed_out)):
            raise ValueError('Low-return observations must be complete aligned environment vectors')
        if any(t.dtype != torch.bool for t in (terminated, clip_end, timed_out)):
            raise ValueError('Low-return episode boundaries must be boolean')
        if not torch.isfinite(rewards).all():
            raise FloatingPointError('Nonfinite real reward for low-return sampling')
        rows = self.clip_rows[clips]
        self.slots[:, self.step] = rows * self.bins + (frames // self.config['bin_frames']).clamp(max=self.bins - 1)
        next_frames = torch.minimum(frames + 1, self.max_start[rows])
        self.next_slots[:, self.step] = rows * self.bins + next_frames // self.config['bin_frames']
        for name, value in [('rewards', rewards), ('terminated', terminated), ('clip_end', clip_end), ('timed_out', timed_out)]:
            getattr(self, name)[:, self.step] = value
        self.step += 1
        if self.step == self.config['horizon']:
            self.flush()

    def _returns(self):
        n = self.step
        slots = self.slots[:, :n]
        next_value = self.value.flatten()[self.next_slots[:, :n]]
        # Clip successors have no timeline bin. Bootstrap from the same source's
        # mean bin value, preserving the official truncation/failure distinction.
        means = torch.stack([self.value[self.valid & (self.row_sources[:, None] == s)].mean()
                             if bool((self.row_sources == s).any()) else self.value[self.valid].mean()
                             for s in range(self.num_sources)])
        sources = self.row_sources[slots // self.bins]
        next_value = torch.where(self.clip_end[:, :n], means[sources], next_value)
        next_value = torch.where(self.terminated[:, :n], 0., next_value)
        dones = self.terminated[:, :n] | self.clip_end[:, :n] | self.timed_out[:, :n]
        returns = torch.empty_like(self.rewards[:, :n])
        value = next_value[:, -1]
        for t in reversed(range(n)):
            value = torch.where(dones[:, t], next_value[:, t], value)
            value = self.rewards[:, t] + self.config['gamma'] * value
            returns[:, t] = value
        return returns, dones

    @torch.no_grad()
    def flush(self):
        if not self.step:
            return
        returns, dones = self._returns()
        # Exactly one sample per (environment, episode, bin), as in upstream.
        episode = dones.long().cumsum(1) - dones.long()
        envs = torch.arange(dones.shape[0], device=self.device)[:, None]
        keys = (envs * self.config['horizon'] + episode) * self.value.numel() + self.slots[:, :self.step]
        unique, inverse, visits = torch.unique(keys.flatten(), return_inverse=True, return_counts=True)
        samples = torch.zeros(unique.numel(), device=self.device).scatter_add_(0, inverse, returns.flatten()) / visits
        bins = unique % self.value.numel()
        new = torch.zeros(self.value.numel(), device=self.device).scatter_add_(0, bins, torch.ones_like(samples)).reshape_as(self.value)
        total = torch.zeros_like(new).flatten().scatter_add_(0, bins, samples).reshape_as(self.value)
        self.count = self.count.clamp(max=self.config['memory']) + new
        self.value.copy_(torch.where(new > 0, self.value + (total - new * self.value) / self.count.clamp_min(1), self.value))
        self.samples += int(unique.numel())
        self.updates += 1
        self.step = 0
        self._distribution(add_effort=True)

    def _distribution(self, *, add_effort):
        weights = torch.zeros_like(self.value)
        for source in range(self.num_sources):
            active = self.valid & (self.row_sources[:, None] == source)
            if not bool(active.any()):
                continue
            focus = torch.softmax(-self.config['steepness'] * self.value[active] / self.v_max, 0)
            if add_effort:
                self.effort[active] += focus.double().square()
            effort = self.effort[active]
            keep = (effort / effort.sum()).float() if bool(effort.sum() > 0) else torch.full_like(focus, 1 / focus.numel())
            weights[active] = (self.config['explore'] / focus.numel() +
                (1 - self.config['explore'] - self.config['keep']) * focus + self.config['keep'] * keep)
        self.probabilities = weights

    @torch.no_grad()
    def sample(self, base_clips, base_frames):
        self.refresh()
        # Before measurements, retain the original assignments and RNG exactly.
        if self.updates == 0:
            return base_clips, base_frames
        clips, frames = base_clips.clone(), base_frames.clone()
        sources = self.row_sources[self.clip_rows[base_clips]]
        for source in range(self.num_sources):
            ids = (sources == source).nonzero().flatten()
            if not ids.numel():
                continue
            weights = self.probabilities * (self.row_sources[:, None] == source)
            draws = torch.multinomial(weights.flatten(), ids.numel(), replacement=True)
            rows, bins = draws // self.bins, draws % self.bins
            lo = bins * self.config['bin_frames']
            hi = torch.minimum(lo + self.config['bin_frames'], self.max_start[rows] + 1)
            clips[ids] = self.first_clip[rows]
            frames[ids] = lo + (torch.rand(lo.shape, device=self.device) * (hi - lo).float()).long()
        return clips, frames

    def receipt(self):
        arrays = ('value', 'count', 'effort', 'slots', 'next_slots', 'rewards', 'terminated', 'clip_end', 'timed_out', 'probabilities', 'valid', 'clip_rows', 'first_clip', 'max_start', 'row_sources')
        return dict(enabled=True, config=self.config, upstream='HybridRobotics/supermimic@abc124c1bd5976341034668af3d12c087f2f1f55',
                    updates=self.updates, samples=self.samples, v_max=self.v_max,
                    source_conditioned=True, source_count=self.num_sources, active_windows=len(self.keys),
                    archived_windows=len(self.history), active_device_statistics_bytes=sum(getattr(self, k).numel() * getattr(self, k).element_size() for k in arrays),
                    real_dt_scaled_rewards=True, reward_and_failure_rules_unchanged=True,
                    measured_bins=int((self.count > 0).sum()), min_return=float(self.value[self.valid].min()),
                    max_return=float(self.value[self.valid].max()))

    def state_dict(self):
        self._archive()
        return dict(config=self.config, v_max=self.v_max, history=self.history,
                    updates=self.updates, samples=self.samples)

    def load_state_dict(self, state):
        if state['config'] != self.config or state['v_max'] != self.v_max:
            raise ValueError('Continuation low-return configuration differs')
        self.history, self.updates, self.samples = state['history'], int(state['updates']), int(state['samples'])
        self.batch, self.step = None, 0
        self.refresh()
