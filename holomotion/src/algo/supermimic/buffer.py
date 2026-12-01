# Adapted from zita-ch/supermimic_vibed, commit a1508d42c9d1699a52e8233ab16d08c488441ab9.
# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see LICENSE.vibed.

"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from holomotion.src.env.reference_tracking.mdp import STATE_DIM, XI_DIM

FIELDS = {
    "s": (STATE_DIM, torch.float32),
    "s1": (STATE_DIM, torch.float32),
    "a": (29, torch.float32),
    "a_prev": (29, torch.float32),
    "xi": (XI_DIM, torch.float32),
    "r": ((), torch.float32),
    "f": ((), torch.long),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
}


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        device: str,
        *,
        mixed_actuators: bool = False,
        protection=None,
        environment_domains=None,
        sonic_height=False,
        heft=False,
    ):
        self.T, self.N, self.device = T, N, device
        self.mixed_actuators = mixed_actuators
        self.protection = protection
        self.sample_valid = (
            torch.zeros(T, N, dtype=torch.bool, device=device)
            if protection is not None
            else None
        )
        self.protection_audit = None
        self.environment_domains = None
        if environment_domains is not None:
            if len(environment_domains) != N or not mixed_actuators:
                raise ValueError("Plant assignment must cover the mixed replay batch")
            self.environment_domains = torch.tensor(environment_domains, dtype=torch.long, device=device)
        if environment_domains is None and mixed_actuators and N % 2:
            raise ValueError("Mixed actuator replay needs even environment count")
        self.data = {}
        for k, (shape, dt) in FIELDS.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        if sonic_height:
            self.data["sonic_height"] = torch.zeros(T, N, device=device)
        self.heft_xy = None
        if heft:
            self.data["heft_counts"] = torch.zeros(T, N, 2, dtype=torch.int32, device=device)
            # Keep the 49 preceding rows even for the oldest sample in the replay ring.
            self.heft_xy = torch.zeros(T+50, N, 2, device=device)
            self.heft_xy_ptr = 0
        self.ptr, self.size = 0, 0
        self._complete_cache = {}
        self.break_after = torch.zeros(T, N, dtype=torch.bool, device=device)

    def enable_protection(self, protection):
        """Attach a policy to an empty owner-bound replay without replacing it."""
        if protection is None or self.size or self.ptr or self.protection is not None:
            raise ValueError("Protection attachment requires an empty unprotected replay")
        self.protection = protection
        self.sample_valid = torch.zeros(self.T, self.N, dtype=torch.bool, device=self.device)

    def add(self, tr: dict):
        self._complete_cache.clear()
        self.break_after[self.ptr].zero_()
        if self.protection is not None:
            valid = self._transition_valid(tr)
            if "valid" not in tr:
                raise ValueError(
                    "Protected collection lacks explicit transition validity"
                )
            valid &= tr["valid"]
            self.sample_valid[self.ptr].copy_(valid)
            if self.size:
                previous = (self.ptr - 1) % self.T
                adjacent = (
                    tr["ep_step"] == self.data["ep_step"][previous] + 1
                ) & ~self.data["done"][previous]
                adjacent &= tr["f"] == self.data["f"][previous] + 1
                self.break_after[previous] |= ~adjacent

        if self.heft_xy is not None:
            self.heft_xy[self.heft_xy_ptr].copy_(tr["heft_xy"])
            self.heft_xy_ptr = (self.heft_xy_ptr + 1) % len(self.heft_xy)
        for k in self.data:
            self.data[k][self.ptr] = tr[k]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        return valid if self.protection is not None else None

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        return (self.ptr - self.size + age) % self.T

    def _attach_actuator_mode(self, xi, environment):
        if not self.mixed_actuators:
            return xi
        assignment = environment % 2 if self.environment_domains is None else self.environment_domains[environment]
        mode = assignment.to(dtype=xi.dtype).unsqueeze(-1)
        return torch.cat((xi, mode), dim=-1)

    def physical_context(self, xi):
        """Add mode just for the world model without expanding replay storage."""
        if not self.mixed_actuators:
            return xi
        environment = torch.arange(self.N, device=xi.device)
        return self._attach_actuator_mode(xi, environment)

    def sample_windows(self, B: int, k: int, *, generator=None):
        """k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."""
        t0 = torch.randint(
            0, self.size - k + 1, (B,), device=self.device, generator=generator
        )
        env = torch.randint(
            0, self.N, (B,), device=self.device, generator=generator
        )
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        fields = ("s", "s1", "a", "xi", "done")
        out = {key: self.data[key][rows, e] for key in fields}
        out["xi"] = self._attach_actuator_mode(out["xi"], e)
        # transition j is valid if no episode ended at transitions 0..j-1
        d = (out["done"] | self.break_after[rows, e]).float()
        if self.protection is not None:
            d = torch.maximum(d, (~self.sample_valid[rows, e]).float())
        mask = torch.cumprod(
            torch.cat(
                (torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1
            ),
            -1,
        )
        if self.protection is not None:
            mask = mask * self.sample_valid[rows, e]
        out["mask"] = mask
        if self.protection is not None:
            valid = self.sample_valid[rows, e]
            # A zero loss mask does not neutralize NaN arithmetic. Keep raw
            # stored evidence; use explicit finite placeholders for invalid rows.
            for name in ("s", "s1", "a", "xi"):
                value = out[name]
                replacement = torch.zeros_like(value)
                if name in ("s", "s1"):
                    replacement[..., 2] = 1.0
                    replacement[..., 3] = 1.0
                out[name] = torch.where(valid[..., None], value, replacement)
        return out

    def sample_complete_windows(self, B: int, k: int, *, generator=None):
        """Uniform full windows; a terminal transition may be the last row."""
        if not 1 <= k <= self.size:
            raise ValueError("Insufficient replay for complete windows")
        if k not in self._complete_cache:
            rows = self._row(torch.arange(self.size, device=self.device))
            boundaries = self.data["done"][rows] | self.break_after[rows]
            valid = torch.ones(
                self.size - k + 1, self.N, dtype=torch.bool, device=self.device
            )
            if k > 1:
                valid &= ~boundaries.unfold(0, k, 1)[..., :-1].any(-1)
            if self.protection is not None:
                valid &= self.sample_valid[rows].unfold(0, k, 1).all(-1)
            candidates = valid.nonzero(as_tuple=False)
            if not len(candidates):
                raise ValueError("No complete valid replay windows")
            self._complete_cache[k] = candidates
        candidates = self._complete_cache[k]
        chosen = candidates[
            torch.randint(
                len(candidates), (B,), device=self.device, generator=generator
            )
        ]
        rows = self._row(chosen[:, :1] + torch.arange(k, device=self.device))
        out = {
            key: self.data[key][rows, chosen[:, 1:2]]
            for key in ("s", "s1", "a", "xi", "done")
        }
        out["xi"] = self._attach_actuator_mode(out["xi"], chosen[:, 1:2].expand_as(rows))
        out["mask"] = torch.ones(B, k, device=self.device)
        return out

    def sample_starts(self, B: int, hist: int):
        """Start points for imagination plus the indices of their observation history (oldest first)."""
        age = torch.randint(0, self.size, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        if self.protection is not None:
            # Healthy replay preserves original draws exactly. Rejection only
            # changes lanes whose selected transition is explicitly invalid.
            for _ in range(8):
                invalid = ~self.sample_valid[self._row(age), env]
                if not invalid.any():
                    break
                count = int(invalid.sum())
                age[invalid] = torch.randint(
                    0, self.size, (count,), device=self.device
                )
                env[invalid] = torch.randint(
                    0, self.N, (count,), device=self.device
                )
            else:
                candidates = self.sample_valid[
                    self._row(torch.arange(self.size, device=self.device))
                ].nonzero()
                if not len(candidates):
                    raise ValueError("No valid actor replay starts")
                selected = candidates[
                    torch.randint(
                        len(candidates),
                        (int(invalid.sum()),),
                        device=self.device,
                    )
                ]
                age[invalid], env[invalid] = selected[:, 0], selected[:, 1]
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(
            hist - 1, -1, -1, device=self.device
        )  # hist-1 ... 0
        back = torch.minimum(
            back.unsqueeze(0), ep_step.unsqueeze(-1)
        )  # stay inside the episode
        back = torch.minimum(back, age.unsqueeze(-1))  # stay inside the buffer
        if self.protection is not None and hist > 1:
            offsets = torch.arange(1, hist, device=self.device)[None]
            prior_age = age[:, None] - offsets
            previous = self._row(prior_age.clamp_min(0))
            following = self._row((prior_age + 1).clamp_min(0))
            linked = (prior_age >= 0) & self.sample_valid[
                previous, env[:, None]
            ]
            linked &= (
                ~self.break_after[previous, env[:, None]]
                & ~self.data["done"][previous, env[:, None]]
            )
            linked &= (
                self.data["ep_step"][previous, env[:, None]] + 1
                == self.data["ep_step"][following, env[:, None]]
            )
            linked &= (
                self.data["f"][previous, env[:, None]] + 1
                == self.data["f"][following, env[:, None]]
            )
            contiguous = torch.cumprod(linked.long(), -1).sum(-1)
            back = torch.minimum(back, contiguous[:, None])
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {
            k: self.data[k][row, env]
            for k in ("s", "a_prev", "xi", "f", "ep_step")
        }
        if "sonic_height" in self.data:
            start["sonic_height"] = self.data["sonic_height"][row, env]
        if self.heft_xy is not None:
            lag = torch.minimum(torch.arange(49,-1,-1,device=self.device)[None], ep_step[:,None])
            rows = (self.heft_xy_ptr - self.size + age[:,None] - lag) % len(self.heft_xy)
            start["heft_xy_history"] = self.heft_xy[rows, env[:,None]]
            start["heft_counts"] = self.data["heft_counts"][row,env]
        hist_d = {
            k: self.data[k][hrows, henv]
            for k in ("s", "a_prev", "xi", "f", "ep_step")
        }
        start["xi"] = self._attach_actuator_mode(start["xi"], env)
        hist_d["xi"] = self._attach_actuator_mode(hist_d["xi"], henv)
        return start, hist_d

    def state_dict(self):
        """Copy only populated storage rows to CPU, without a full GPU clone."""
        value = dict(
            capacity=self.T,
            environments=self.N,
            mixed_actuators=self.mixed_actuators,
            environment_domains=None if self.environment_domains is None else self.environment_domains.tolist(),
            ptr=self.ptr,
            size=self.size,
            data={
                key: value[: self.size].to("cpu", copy=True)
                for key, value in self.data.items()
            },
            break_after=self.break_after[: self.size].to("cpu", copy=True),
        )
        if self.heft_xy is not None:
            value["heft_xy"] = self.heft_xy.to("cpu",copy=True)
            value["heft_xy_ptr"] = self.heft_xy_ptr
        if self.protection is not None:
            value["sample_valid"] = self.sample_valid[: self.size].to(
                "cpu", copy=True
            )
            value["protection"] = self.protection.metadata()
            value["protection_audit"] = self.protection_audit
        return value

    def load_state_dict(self, value):
        self._complete_cache.clear()
        if value.get("environment_domains") != (None if self.environment_domains is None else self.environment_domains.tolist()):
            raise ValueError("Replay robot/actuator assignment changed")
        if value.get("mixed_actuators", False) != self.mixed_actuators:
            raise ValueError("Replay actuator assignment changed")
        if value["capacity"] != self.T or value["environments"] != self.N:
            raise ValueError("Replay capacity or environment count changed")
        size, ptr = value["size"], value["ptr"]
        if (
            type(size) is not int
            or type(ptr) is not int
            or not 0 <= size <= self.T
            or not 0 <= ptr < self.T
            or (size < self.T and ptr != size)
        ):
            raise ValueError("Invalid replay storage cursor")
        if value["data"].keys() != self.data.keys():
            raise ValueError("Replay field schema changed")
        pairs = [
            (value["data"][key], target) for key, target in self.data.items()
        ]
        if self.heft_xy is not None:
            if value["heft_xy"].shape != self.heft_xy.shape or value["heft_xy"].dtype != self.heft_xy.dtype:
                raise ValueError("Invalid HEFT root history")
            self.heft_xy.copy_(value["heft_xy"])
            self.heft_xy_ptr = value["heft_xy_ptr"]
            if not 0 <= self.heft_xy_ptr < len(self.heft_xy):
                raise ValueError("Invalid HEFT history cursor")
        pairs.append((value["break_after"], self.break_after))
        for source, target in pairs:
            if (
                source.shape != target[:size].shape
                or source.dtype != target.dtype
            ):
                raise ValueError("Replay tensor shape or dtype changed")
        for source, target in pairs:
            target[:size].copy_(source)
        self.ptr, self.size = ptr, size
        if self.protection is None:
            if "sample_valid" in value:
                raise ValueError(
                    "Protected replay cannot load into an unprotected sampler"
                )
        else:
            saved_valid = value.get("sample_valid")
            if saved_valid is not None:
                if value.get("protection") != self.protection.metadata():
                    raise ValueError("Replay protection policy changed")
                if saved_valid.dtype != torch.bool or saved_valid.shape != (
                    size,
                    self.N,
                ):
                    raise ValueError("Invalid restored validity mask")
                self.sample_valid[:size].copy_(saved_valid)
            else:
                self.sample_valid[:size].fill_(True)
            before = int((~self.sample_valid[:size]).sum())
            failed_s = failed_s1 = 0
            for begin in range(0, size, 16):
                end = min(size, begin + 16)
                tr = {k: v[begin:end] for k, v in self.data.items()}
                failed_s += int((~self.protection.flat_valid(tr["s"])).sum())
                failed_s1 += int((~self.protection.flat_valid(tr["s1"])).sum())
                self.sample_valid[begin:end] &= self._transition_valid(tr)
            # Explicitly cut any previously unmarked episode discontinuity.
            if size > 1:
                ages = torch.arange(size, device=self.device)
                ordered = self._row(ages)
                previous, following = ordered[:-1], ordered[1:]
                adjacent = (
                    self.data["ep_step"][following]
                    == self.data["ep_step"][previous] + 1
                ) & ~self.data["done"][previous]
                adjacent &= (
                    self.data["f"][following] == self.data["f"][previous] + 1
                )
                self.break_after[previous] |= ~adjacent
            after = int((~self.sample_valid[:size]).sum())
            self.protection_audit = dict(
                policy=self.protection.metadata(),
                restored_transitions=size * self.N,
                previously_invalid=before,
                invalid_after_scan=after,
                newly_quarantined=after - before,
                invalid_s=failed_s,
                invalid_s1=failed_s1,
                treatment="Keep original tensor values and weights/optimizers/statistics; exclude invalid rows in all samplers. Do not delete episodes or clips.",
            )

    def _transition_valid(self, tr):
        valid = self.protection.flat_valid(
            tr["s"]
        ) & self.protection.flat_valid(tr["s1"])
        for name in ("a", "a_prev", "xi"):
            valid &= torch.isfinite(tr[name]).all(-1)
        return valid & torch.isfinite(tr["r"])

    def prepare_reference_retirement(self, *, pending_capacity=0):
        """Allocate and warm probe storage before collection; setup may wait.

        Repeated preparation is deliberately forbidden once a probe exists.
        Runtime capture/readiness checks do not allocate pinned memory.
        """
        from holomotion.src.algo.supermimic.reference_retirement import (
            ReferenceUseWorkspace,
        )

        if hasattr(self, "_reference_retirement_workspace"):
            raise ValueError("Reference retirement was already prepared")
        if type(pending_capacity) is not int or pending_capacity < 0:
            raise ValueError("Pending reference capacity must be nonnegative")
        if torch.device(self.device).type != "cuda":
            return
        workspace = ReferenceUseWorkspace(
            max(self.T * self.N, pending_capacity), self.data["f"].device
        )
        # Warm comparison/reduction kernels and event readback before there
        # is any training work to interrupt. This synchronization is setup.
        full = self.data["f"]
        probe = workspace.capture((full, full[:1], full[:1, :0]), 0, 1, 0, ())
        probe._event.synchronize()
        probe.poll()
        self._reference_retirement_workspace = workspace

    def reference_use_snapshot(
        self, active_frames, *, frame_start, frame_stop, lookahead,
        return_sampler=None, execution_leases=(),
    ):
        """Capture retirement evidence without changing replay or episodes.

        Only populated rows count. Call after closing this bank's reset
        admission, on the stream ordering collection and replay writes.
        Include every outstanding external execution lease. The bank owner
        must keep admission closed until replacement or explicitly cancel
        retirement and discard this snapshot.
        """
        from holomotion.src.algo.supermimic.reference_retirement import (
            ReferenceUseSnapshot,
        )

        pending = active_frames[:0]
        if return_sampler is not None:
            pending = return_sampler.frames[:, :return_sampler.pending_steps]
        return ReferenceUseSnapshot.capture(
            (active_frames, self.data["f"][:self.size], pending),
            frame_start=frame_start, frame_stop=frame_stop,
            lookahead=lookahead, execution_leases=execution_leases,
            workspace=getattr(self, "_reference_retirement_workspace", None),
        )

    def mark_episode_boundary(self):
        """Cut model windows at a physical restart without relabelling data."""
        self._complete_cache.clear()
        if self.size:
            self.break_after[(self.ptr - 1) % self.T].fill_(True)
