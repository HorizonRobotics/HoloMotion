# Adapted from HybridRobotics/supermimic, revision
# 5efbf114e11f725c31d83e217be987c13c0e4ce2, runners/reset_sampling.py.
# Licensed under Apache-2.0; see LICENSE.supermimic.
"""Official return-based reset statistics on a fixed reference bin lattice.

The default mapping reproduces the released global frame-to-bin formula.
An explicit mapping preserves a host task's existing per-clip reset bins.
Only training resets use this state; policy inputs and evaluation do not.
"""

import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class ReturnSamplerConfig:
    gamma: float = 0.99
    horizon: int = 20
    memory: int = 256
    steepness: float = 25.0
    explore: float = 0.5
    keep: float = 0.1
    mixture: str = "global"

    def validate(self):
        if self.mixture not in ("global", "eligible-components"):
            raise ValueError("Unknown return sampler mixture")
        if not math.isfinite(self.gamma) or not 0 < self.gamma < 1:
            raise ValueError("Return sampler gamma must be in (0, 1)")
        for name in ("horizon", "memory"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(
                    f"Return sampler {name} must be a positive integer"
                )
        if not math.isfinite(self.steepness) or self.steepness < 0:
            raise ValueError(
                "Return sampler steepness must be finite and nonnegative"
            )
        if (
            not math.isfinite(self.explore)
            or not math.isfinite(self.keep)
            or self.explore < 0
            or self.keep < 0
            or self.explore + self.keep >= 1
        ):
            raise ValueError(
                "Explore and keep must leave positive focus weight"
            )


class OfficialReturnSampler:
    """Bin-V bootstrapping, per-episode visit aggregation and cumulative keep.

    ``memory`` caps the weight of prior samples before adding the new batch.
    Thus a stored count may exceed memory after many simultaneous visits.
    ``restart_after`` marks recovery boundaries.
    It does not rewrite physical labels.
    """

    FORMAT = "supermimic_official_return_sampler_v1"
    TENSORS = (
        "value",
        "count",
        "effort",
        "weights",
        "frames",
        "rewards",
        "terminated",
        "clip_end",
        "timed_out",
        "restart_after",
    )

    def __init__(
        self,
        cfg,
        bin_count,
        frame_count,
        num_envs,
        max_step_reward,
        device="cpu",
        *,
        frame_to_bin=None,
        frame_to_bin_is_immutable=False,
    ):
        cfg.validate()
        for name, value in (
            ("bin_count", bin_count),
            ("frame_count", frame_count),
            ("num_envs", num_envs),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(max_step_reward) or max_step_reward <= 0:
            raise ValueError("Maximum step reward must be finite and positive")
        self.cfg = cfg
        self.bin_count, self.frame_count, self.num_envs = (
            bin_count,
            frame_count,
            num_envs,
        )
        self.v_max = max_step_reward / (1.0 - cfg.gamma)
        self.value = torch.full((bin_count,), self.v_max, device=device)
        self.count = torch.zeros(bin_count, device=device)
        self.effort = torch.zeros(
            bin_count, dtype=torch.float64, device=device
        )
        self.weights = torch.full((bin_count,), 1.0 / bin_count, device=device)
        shape = (num_envs, cfg.horizon)
        self.frames = torch.zeros(shape, dtype=torch.long, device=device)
        self.rewards = torch.zeros(shape, device=device)
        self.terminated = torch.zeros(shape, dtype=torch.bool, device=device)
        self.clip_end = torch.zeros_like(self.terminated)
        self.timed_out = torch.zeros_like(self.terminated)
        self.restart_after = torch.zeros_like(self.terminated)
        self.frame_to_bin = None
        if frame_to_bin is not None:
            mapping = frame_to_bin.to(device=device)
            if mapping.shape != (frame_count,) or mapping.dtype != torch.long:
                raise ValueError(
                    "Frame-to-bin mapping has wrong shape or dtype"
                )
            if mapping.min() < 0 or mapping.max() >= bin_count:
                raise ValueError(
                    "Frame-to-bin mapping contains an invalid bin"
                )
            self.frame_to_bin = (
                mapping.detach()
                if frame_to_bin_is_immutable
                else mapping.detach().clone()
            )
        self.pending_steps = 0
        self.updates = 0

    def _bins(self, frames):
        if self.frame_to_bin is not None:
            return self.frame_to_bin[frames]
        return frames * self.bin_count // self.frame_count

    @torch.no_grad()
    def record(self, frames, rewards, terminated, clip_end, timed_out):
        """Record pre-step frames and update weights every horizon steps."""
        values = (frames, rewards, terminated, clip_end, timed_out)
        if any(value.shape != (self.num_envs,) for value in values):
            raise ValueError(
                "Return sampler expects one value per environment"
            )
        if frames.dtype != torch.long or any(
            value.dtype != torch.bool
            for value in (terminated, clip_end, timed_out)
        ):
            raise ValueError("Return sampler frame/termination dtypes changed")
        col = self.pending_steps
        for name, value in zip(
            ("frames", "rewards", "terminated", "clip_end", "timed_out"),
            values,
            strict=True,
        ):
            getattr(self, name)[:, col] = value
        self.restart_after[:, col] = False
        self.pending_steps += 1
        if self.pending_steps < self.cfg.horizon:
            return None
        self.pending_steps = 0
        self._update()
        self.weights = self._distribution()
        self.updates += 1
        return self.weights

    def _dones(self):
        return (
            self.terminated
            | self.clip_end
            | self.timed_out
            | self.restart_after
        )

    def _returns(self):
        next_frames = (self.frames + 1).clamp(max=self.frame_count - 1)
        next_value = torch.where(
            self.terminated,
            0.0,
            torch.where(
                self.clip_end,
                self.value.mean(),
                self.value[self._bins(next_frames)],
            ),
        )
        dones = self._dones()
        returns = torch.empty_like(self.rewards)
        next_return = next_value[:, -1]
        for t in reversed(range(self.cfg.horizon)):
            next_return = torch.where(
                dones[:, t], next_value[:, t], next_return
            )
            returns[:, t] = self.rewards[:, t] + self.cfg.gamma * next_return
            next_return = returns[:, t]
        return returns

    def _update(self):
        returns, dones = self._returns(), self._dones()
        num_envs, horizon = dones.shape
        episode = torch.cumsum(dones.long(), dim=1) - dones.long()
        envs = torch.arange(num_envs, device=dones.device).unsqueeze(1)
        key = (envs * horizon + episode) * self.bin_count + self._bins(
            self.frames
        )
        keys, inverse, visits = torch.unique(
            key.reshape(-1), return_inverse=True, return_counts=True
        )
        samples = torch.zeros(keys.numel(), device=returns.device)
        samples.scatter_add_(0, inverse, returns.reshape(-1))
        samples /= visits
        bins = keys % self.bin_count
        new = torch.zeros_like(self.count).scatter_add_(
            0, bins, torch.ones_like(samples)
        )
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count = self.count.clamp(max=self.cfg.memory) + new
        self.value = torch.where(
            new > 0,
            self.value + (total - new * self.value) / self.count,
            self.value,
        )

    def _distribution(self):
        cfg = self.cfg
        focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
        self.effort += focus.double().square()
        keep = (self.effort / self.effort.sum()).float()
        return (
            cfg.explore / self.bin_count
            + (1.0 - cfg.explore - cfg.keep) * focus
            + cfg.keep * keep
        )

    def eligible_distribution(
        self, global_bins, eligible, *, diagnostics=False, group_ends=None, group_mass=None
    ):
        """Normalize each component on ready, source-deduplicated bins.

        The caller supplies the existing readiness/unique-source mask.
        Values, counts and cumulative global effort are read-only here.
        An empty mask produces an invalid distribution, so multinomial fails
        instead of sampling unready data. Zero eligible keep effort falls back
        to uniform eligible bins, preserving its configured component mass.
        """
        if eligible.dtype != torch.bool or eligible.shape != global_bins.shape:
            raise ValueError("Eligible bins must have a matching Boolean mask")
        value, effort = self.value[global_bins], self.effort[global_bins]
        uniform = eligible.to(value.dtype) / eligible.sum()
        logits = (-self.cfg.steepness * value / self.v_max).masked_fill(
            ~eligible, -torch.inf
        )
        focus = torch.softmax(logits, dim=0)
        effort = effort * eligible
        total = effort.sum()
        keep = torch.where(
            total > 0, effort / total.clamp_min(1e-300), uniform.double()
        ).to(value.dtype)
        components = (
            self.cfg.explore * uniform,
            (1 - self.cfg.explore - self.cfg.keep) * focus,
            self.cfg.keep * keep,
        )
        groups = None
        if group_ends is not None and group_ends.numel():
            groups = torch.bucketize(global_bins, group_ends[:-1], right=True)
            count = group_ends.numel()
            mass = torch.zeros(count, dtype=value.dtype, device=value.device)
            counts = mass.scatter_add(0, groups, eligible.to(value.dtype))
            torch._assert_async((counts > 0).all(), "Every dataset group needs ready reset bins")
            uniform = eligible.to(value.dtype) / counts[groups] / count
            logits = (-self.cfg.steepness * value / self.v_max).masked_fill(~eligible, -torch.inf)
            maxima = torch.full_like(mass, -torch.inf).scatter_reduce(0, groups, logits, reduce="amax", include_self=True)
            focus = torch.where(eligible, torch.exp(logits - maxima[groups]), 0)
            focus = focus / mass.scatter_add(0, groups, focus)[groups] / count
            totals = torch.zeros(count, dtype=effort.dtype, device=value.device).scatter_add(0, groups, effort)
            keep = torch.where(totals[groups] > 0, effort / totals[groups].clamp_min(1e-300) / count, uniform.double()).to(value.dtype)
            components = (self.cfg.explore * uniform, (1-self.cfg.explore-self.cfg.keep) * focus, self.cfg.keep * keep)
            if group_mass is not None:
                scale = group_mass[groups] * count
                components = tuple(component * scale for component in components)
        probability = sum(components)
        if not diagnostics:
            return probability
        total_probability = probability.sum()
        normalized = probability / total_probability
        # One small reporting-boundary readback, never a per-reset host fence.
        observed = (
            torch.stack(
                [
                    *(x.sum() / total_probability for x in components),
                    eligible.sum().to(value.dtype),
                    -(normalized * normalized.clamp_min(1e-30).log()).sum(),
                    1 / normalized.square().sum(),
                    normalized.max(),
                    ((self.count[global_bins] > 0) & eligible)
                    .sum()
                    .to(value.dtype),
                    (total == 0).to(value.dtype),
                ]
            )
            .detach()
            .cpu()
            .tolist()
        )
        grouped = {}
        if groups is not None:
            group_mass = torch.zeros(group_ends.numel(), dtype=probability.dtype, device=probability.device)
            grouped = dict(dataset_reset_mass=group_mass.scatter_add(0, groups, normalized).cpu().tolist(),
                           dataset_component_mass=[group_mass.scatter_add(0, groups, component / total_probability).cpu().tolist() for component in components])
        return dict(
            **grouped,
            explore_mass=observed[0],
            focus_mass=observed[1],
            keep_mass=observed[2],
            eligible_unique_bins=int(observed[3]),
            entropy_nats=observed[4],
            effective_support=observed[5],
            largest_bin_probability=observed[6],
            measured_eligible_bins=int(observed[7]),
            keep_uniform_fallback=bool(observed[8]),
            scope="Projected ready/deduplicated reset bins, after component normalization",
        )

    def mark_physical_restart(self):
        """Cut pending chains at a physical recovery reset."""
        if self.pending_steps:
            self.restart_after[:, self.pending_steps - 1] = True

    def state_dict(self):
        return dict(
            format=self.FORMAT,
            configuration=asdict(self.cfg),
            dimensions=(self.bin_count, self.frame_count, self.num_envs),
            v_max=self.v_max,
            pending_steps=self.pending_steps,
            updates=self.updates,
            frame_to_bin=None
            if self.frame_to_bin is None
            else self.frame_to_bin.cpu().clone(),
            **{
                name: getattr(self, name).cpu().clone()
                for name in self.TENSORS
            },
        )

    def load_state_dict(self, state):
        expected = self.state_dict()
        for key in ("format", "configuration", "dimensions", "v_max"):
            if state.get(key) != expected[key]:
                raise ValueError(f"Return sampler checkpoint changed: {key}")
        before, after = state.get("frame_to_bin"), expected["frame_to_bin"]
        if (before is None) != (after is None) or (
            before is not None and not torch.equal(before.cpu(), after)
        ):
            raise ValueError("Return sampler frame mapping changed")
        if (
            type(state.get("pending_steps")) is not int
            or not 0 <= state["pending_steps"] < self.cfg.horizon
            or type(state.get("updates")) is not int
            or state["updates"] < 0
        ):
            raise ValueError("Invalid return sampler clock")
        for name in self.TENSORS:
            source, target = state[name], getattr(self, name)
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(f"Return sampler tensor changed: {name}")
            if not torch.isfinite(source).all():
                raise ValueError(f"Nonfinite return sampler state: {name}")
        if (state["count"] < 0).any() or (state["effort"] < 0).any():
            raise ValueError("Negative return sampler counts or effort")
        if (state["weights"] < 0).any() or not torch.isclose(
            state["weights"].sum(),
            torch.tensor(1.0, dtype=state["weights"].dtype),
        ):
            raise ValueError("Invalid return sampler distribution")
        for name in self.TENSORS:
            getattr(self, name).copy_(state[name])
        self.pending_steps, self.updates = (
            state["pending_steps"],
            state["updates"],
        )

    def summary(self):
        return dict(
            format=self.FORMAT,
            configuration=asdict(self.cfg),
            v_max=self.v_max,
            updates=self.updates,
            pending_steps=self.pending_steps,
            measured_bins=int((self.count > 0).sum()),
            total_bins=self.bin_count,
            frame_mapping="native_per_clip_bins"
            if self.frame_to_bin is not None
            else "official_global_uniform_bins",
            bootstrap=(
                "bin-V; clip end mean-V; timeout next-bin-V; "
                "physical termination zero"
            ),
            distribution_clock=(
                "After the current step resets; applied to subsequent resets"
            ),
        )


def record_native_transition(sampler, transition, motion, max_episode_steps):
    """Preserve native labels while applying released timeout precedence."""
    frame = transition["f"]
    clip_end = frame + 1 >= motion.clip_end[motion.clip_id[frame]]
    timed_out = transition.get("timed_out")
    if timed_out is None:
        timed_out = transition["ep_step"] + 1 >= max_episode_steps
    truncated = clip_end | timed_out
    return sampler.record(
        frame,
        transition["r"],
        transition["term"] & ~truncated,
        clip_end,
        timed_out & ~clip_end,
    )
