"""Optional recent-failure reset mixture for fixed HDF5 reference windows.

Follows BlinkMimic2's basic fail_reset path (env.py, commit 850de91): a
per-bin termination-rate EMA, shifted to the previous one-second bin, mixed
with the unchanged base reset distribution. No exams or reward changes.
Only active-window bins live on GPU; sparse CPU statistics survive cache swaps.
"""
import math
import torch


class FailureGuidance:
    def __init__(self, cache, config, n_future_frames, device):
        unknown = set(config) - {'enabled', 'probability', 'bin_frames'}
        if unknown:
            raise ValueError('Unknown failure guidance settings: ' + str(sorted(unknown)))
        self.probability = config.get('probability', 0.3)
        self.bin_frames = config.get('bin_frames', 50)
        if isinstance(self.probability, bool) or not isinstance(self.probability, (int, float)) or not math.isfinite(self.probability) or not 0 < self.probability <= 1:
            raise ValueError('Failure guidance probability must be in (0,1]')
        if type(self.bin_frames) is not int or self.bin_frames <= 0:
            raise ValueError('Failure guidance bin_frames must be positive')
        self.cache, self.future, self.device = cache, n_future_frames, torch.device(device)
        self.batch = None
        self.history = {}
        self.events = 0
        self.guided = torch.zeros((), dtype=torch.long, device=self.device)
        self.total = torch.zeros_like(self.guided)
        self.refresh()

    def _archive(self):
        if self.batch is not None:
            for key, rate in zip(self.keys, self.rates.detach().cpu()):
                self.history[key] = (self.events, rate.clone())

    def refresh(self):
        batch = self.cache.current_batch
        if batch is self.batch:
            return
        self._archive()
        indices = batch.window_indices.detach().cpu().tolist()
        flags = getattr(batch, 'mirror_flags', None)
        flags = [False] * len(indices) if flags is None else flags.detach().cpu().tolist()
        keys = list(zip(indices, flags))
        rows, first, lengths, lookup = [], [], [], {}
        cpu_lengths = batch.lengths.detach().cpu().tolist()
        for slot, key in enumerate(keys):
            if key not in lookup:
                lookup[key] = len(first); first.append(slot); lengths.append(cpu_lengths[slot])
            elif lengths[lookup[key]] != cpu_lengths[slot]:
                raise ValueError('Duplicate reference window has inconsistent lengths')
            rows.append(lookup[key])
        self.keys = list(lookup)
        self.bins = math.ceil(batch.max_frame_length / self.bin_frames)
        rates = []
        for key in self.keys:
            event, rate = self.history.get(key, (self.events, torch.zeros(self.bins)))
            if rate.shape != (self.bins,):
                raise ValueError('Failure guidance reference-window shape changed')
            rates.append(rate * (0.999 ** (self.events - event)))
        self.rates = torch.stack(rates).to(self.device)
        self.clip_rows = torch.tensor(rows, dtype=torch.long, device=self.device)
        self.first_clip = torch.tensor(first, dtype=torch.long, device=self.device)
        self.max_start = (torch.tensor(lengths, device=self.device) - 1 - self.future).clamp_min(0)
        self.num_sources = len(self.cache.source_names) if getattr(self.cache, 'source_sampling_enabled', False) else 1
        self.row_sources = (self.cache.source_indices_for_indices(self.first_clip)
                            if self.num_sources > 1 else torch.zeros(len(self.keys), device=self.device, dtype=torch.long))
        self.batch = batch

    @torch.no_grad()
    def record(self, clips, frames, failed):
        if clips.numel() == 0:
            return
        self.refresh()
        if clips.shape != frames.shape or failed.shape != clips.shape or failed.dtype != torch.bool:
            raise ValueError('Failure guidance observations must align')
        bins = (frames // self.bin_frames).clamp(0, self.bins - 1)
        slots = self.clip_rows[clips] * self.bins + bins
        count = torch.bincount(slots, minlength=self.rates.numel()).reshape_as(self.rates)
        failures = torch.bincount(slots, weights=failed.float(), minlength=self.rates.numel()).reshape_as(self.rates)
        self.rates.mul_(0.999)
        self.rates.copy_(torch.where(count > 0, 0.9 * self.rates + 0.1 * failures / count.clamp_min(1), self.rates))
        self.events += 1

    @torch.no_grad()
    def sample(self, base_clips, base_frames):
        self.refresh()
        previous = (torch.arange(self.bins, device=self.device) - 1).clamp_min(0)
        weights = torch.zeros_like(self.rates).index_add_(1, previous, self.rates)
        starts = torch.arange(self.bins, device=self.device) * self.bin_frames
        weights *= starts[None] <= self.max_start[:, None]
        self.total.add_(base_clips.numel())
        if not bool(weights.sum() > 0):
            return base_clips, base_frames
        def draw(source_weights, n):
            indices = torch.multinomial(source_weights.flatten(), n, replacement=True)
            rows, bins = indices // self.bins, indices % self.bins
            lo = bins * self.bin_frames
            hi = torch.minimum(lo + self.bin_frames, self.max_start[rows] + 1)
            frames = lo + (torch.rand(lo.shape, device=self.device) * (hi - lo).float()).long()
            choose = torch.rand(lo.shape, device=self.device) < self.probability
            self.guided.add_(choose.sum())
            return self.first_clip[rows], frames, choose
        if self.num_sources == 1:
            clips, frames, choose = draw(weights, base_clips.numel())
            return torch.where(choose, clips, base_clips), torch.where(choose, frames, base_frames)
        # Keep each reset's already selected source. The failure mixture only
        # changes the window/start inside that source, preserving Beta priors.
        result_clips, result_frames = base_clips.clone(), base_frames.clone()
        sources = self.row_sources[self.clip_rows[base_clips]]
        for source in range(self.num_sources):
            ids = (sources == source).nonzero().flatten()
            source_weights = weights * (self.row_sources[:, None] == source)
            if ids.numel() and bool(source_weights.sum() > 0):
                clips, frames, choose = draw(source_weights, ids.numel())
                result_clips[ids] = torch.where(choose, clips, base_clips[ids])
                result_frames[ids] = torch.where(choose, frames, base_frames[ids])
        return result_clips, result_frames

    def receipt(self):
        return dict(enabled=True, probability=float(self.probability), bin_frames=self.bin_frames,
                    termination_ema=0.9, inactive_decay=0.999, events=self.events,
                    guided_resets=int(self.guided), total_resets=int(self.total),
                    active_windows=len(self.keys), archived_windows=len(self.history),
                    active_gpu_statistics_bytes=self.rates.numel() * self.rates.element_size(),
                    reference_windows_unchanged=True, whole_clip_exams=False,
                    source_conditioned=True, num_sources=self.num_sources)

    def state_dict(self):
        self._archive()
        return dict(probability=self.probability, bin_frames=self.bin_frames,
                    events=self.events, history=self.history)

    def load_state_dict(self, state):
        if state['probability'] != self.probability or state['bin_frames'] != self.bin_frames:
            raise ValueError('Continuation failure guidance configuration differs')
        self.events, self.history = int(state['events']), state['history']
        self.batch = None
        self.refresh()


def configure_failure_guidance(config, spec):
    """Set both composed and resolved environment views after physics defaults."""
    raw = spec.get('failure_guidance')
    if not raw:
        return
    if type(raw.get('enabled', False)) is not bool:
        raise ValueError('failure_guidance.enabled must be boolean')
    if not raw.get('enabled', False):
        return
    from copy import deepcopy
    from omegaconf import open_dict
    for motion in (config.robot.motion, config.env.config.robot.motion):
        with open_dict(motion):
            motion.failure_guidance = deepcopy(raw)
