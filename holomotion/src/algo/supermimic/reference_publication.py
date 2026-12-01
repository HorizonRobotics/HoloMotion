"""Incremental ready-only publication into two lifetime-protected regions."""

import time
from dataclasses import dataclass, field

import torch

from holomotion.src.algo.supermimic.reference_capacity import (
    CPU_PREPARATION_BYTES_PER_FRAME,
    cpu_memory_snapshot,
)
from holomotion.src.algo.supermimic.reference_pages import (
    CPUPageProducer,
    ReadyPageQueue,
    SourcePageReader,
    coalesce_pages,
    halo_slabs,
    take_prepared_page,
)
from holomotion.src.training.h5_dataloader import InfiniteRandomSampler


@dataclass
class Region:
    frame: int
    bins: int
    clips: int
    frame_limit: int
    bin_limit: int
    clip_limit: int
    tokens: list = field(default_factory=list)
    retiring: bool = False

    def remaining(self):
        return (
            self.frame_limit - self.frame,
            self.bin_limit - self.bins,
            self.clip_limit - self.clips,
        )


def queue_budget(supply):
    plan = supply.capacity_plan
    if not plan.get("automatic"):
        return dict(
            capacity_bytes=2
            * supply.motion.bank_frames
            * CPU_PREPARATION_BYTES_PER_FRAME,
            automatic=False,
            scope="Explicit fixture: existing two-region preparation bound",
        )
    memory, estimate = plan["available"], plan["estimate"]
    maximum = supply.source.max_clip_frames
    fixed = estimate["host_total_peak_bound_bytes"]
    budget = (
        memory["cpu_available_bytes"] - memory["cpu_reserve_bytes"] - fixed
    )
    minimum = CPU_PREPARATION_BYTES_PER_FRAME * (maximum + supply.lookahead)
    if budget < minimum:
        raise ValueError(
            "Insufficient bounded RAM for one complete ready page"
        )
    return dict(
        capacity_bytes=int(budget),
        automatic=True,
        fixed_host_bound_bytes=fixed,
        worker_hdf5_cache_bound_bytes=estimate["host_hdf5_cache_bound_bytes"],
        cpu_reserve_bytes=memory["cpu_reserve_bytes"],
        scope="Observed container RAM less existing reserve and fixed costs",
    )


class PagePublication:
    def __init__(self, supply, kin):
        self.supply = supply
        self.reader = (
            SourcePageReader(
                supply.dataset,
                supply.source,
                kin,
                supply.motion.goal_stride,
                supply.lookahead,
            )
            if supply._page_transform is None
            else None
        )
        self.plan = queue_budget(supply)
        retain = len(supply.dataset) if supply.ram_reuse == "auto" else 0
        if retain and type(supply.cache._sampler) is not InfiniteRandomSampler:
            raise ValueError(
                "RAM reuse requires the existing random source passes"
            )
        self._ram_seed = supply.cache._sampler.seed if retain else None
        ready_bounds = (
            self._empty_region(0).remaining()
            if supply.read_ahead == "region"
            else None
        )
        if ready_bounds is not None:
            self.plan.update(
                read_ahead="region",
                max_ready_bounds=ready_bounds,
                read_ahead_scope=(
                    "FIFO staging for the next GPU region, derived from its "
                    "existing frame/bin/clip capacity; "
                    "byte budget still applies"
                ),
            )
        self.queue = ReadyPageQueue(
            self.plan["capacity_bytes"],
            supply.lookahead,
            retain_source_pages=retain,
            max_ready_bounds=ready_bounds,
        )
        self.producer = CPUPageProducer(
            supply.cache,
            self.queue,
            self.reader.prepare
            if self.reader is not None
            else take_prepared_page,
            self.reader.close if self.reader is not None else lambda: None,
            replay_order=self._replay_order if retain else None,
            resource_gate=supply.resource_gate,
        )
        pinned = torch.device(supply.device).type == "cuda"
        self.halo_stage = halo_slabs(supply.lookahead, pinned=pinned)
        self.mask_host = torch.empty(
            supply.motion.num_bins,
            dtype=torch.bool,
            device="cpu",
            pin_memory=pinned,
        )
        self.mask_event = torch.cuda.Event() if pinned else None
        self.mask_pending = False
        self.regions = [self._empty_region(i) for i in (0, 1)]
        self.filling = 0
        self.rotation_pending = False
        self.future = self.installation = None
        self.copy_region = None
        self.observations = dict(
            tick_calls=0,
            tick_wall_s=0.0,
            tick_max_wall_s=0.0,
            preparation_calls=0,
            preparation_wall_s=0.0,
            retirement_poll_wall_s=0.0,
            reset_reconcile_wall_s=0.0,
            mask_pending_polls=0,
            copy_pending_polls=0,
            empty_ready_polls=0,
        )

    def _replay_order(self):
        # The first logical source pass was captured, including bootstrap.
        # Resume the existing reshuffled passes without using training RNG or
        # the disk iterator's already-dispatched prefetch position.
        sampler = InfiniteRandomSampler(
            self.supply.dataset, seed=self._ram_seed
        )
        sampler.epoch = 1
        return sampler

    def _empty_region(self, index):
        m = self.supply.motion
        return Region(
            index * m.bank_frames,
            index * m.bin_capacity,
            index * m.clip_capacity,
            (index + 1) * m.bank_frames,
            (index + 1) * m.bin_capacity,
            (index + 1) * m.clip_capacity,
        )

    def first(self, batch):
        page = (self.reader.prepare(batch) if self.reader is not None else take_prepared_page(batch))
        pages = [page]
        group_count = len(self.supply.source.dataset_groups)
        # Startup may wait for one complete page per declared group. Runtime
        # tick remains nonblocking. Consume the same cache stream, without
        # rereading or inventing an independently seeded bootstrap order.
        from contextlib import nullcontext
        gate = self.supply.resource_gate
        with gate.foreground("reference_required") if gate else nullcontext():
            for _ in range(max(0, group_count - 1)):
                while not self.supply.cache.try_advance():
                    time.sleep(0.001)
                batch = self.supply.cache.current_batch
                pages.append(self.reader.prepare(batch) if self.reader is not None else take_prepared_page(batch))
        for page in pages:
            self.queue.remember(page)
        return coalesce_pages(pages, self.supply.lookahead, self.supply._slabs, self.halo_stage), None

    def reserve(self, prepared, index):
        region, s = self.regions[index], self.supply
        token = s.motion.page_reservation(
            s.owner,
            prepared,
            frame_start=region.frame,
            bin_start=region.bins,
            clip_start=region.clips,
        )
        if (
            token.frame_stop > region.frame_limit
            or token.bin_stop > region.bin_limit
            or token.clip_stop > region.clip_limit
        ):
            raise ValueError("Ready chunk exceeds its bounded region")
        region.frame, region.bins, region.clips = (
            token.frame_stop,
            token.bin_stop,
            token.clip_stop,
        )
        return token

    def first_admitted(self, token):
        self.regions[0].tokens.append(token)

    def start(self):
        if not self.supply._fully_resident:
            self.producer.start()

    def _prepare(self, limits):
        started = time.monotonic()
        try:
            pages, blocked = self.queue.take_ready(
                limits, self.supply.capacity_plan["cache_clips"]
            )
            result = coalesce_pages(
                pages,
                self.supply.lookahead,
                self.supply._slabs,
                self.halo_stage,
                resource_gate=self.supply.resource_gate,
            )
            return result, blocked
        finally:
            self.observations["preparation_calls"] += 1
            self.observations["preparation_wall_s"] += (
                time.monotonic() - started
            )

    def _reconcile_resets(self):
        # Exactly one CPU mask is in flight; tick polls its event before any
        # later mutation. No new source gets extra mass from duplicate slots.
        s = self.supply
        mask = self.mask_host.numpy()
        mask.fill(False)
        seen = set()
        for generation in sorted(s.owner._reset_banks, reverse=True):
            token = s.owner._banks[generation]
            cursor = token.bin_start
            for index in token.source_windows:
                bins = int(s.source.prefix[index + 1] - s.source.prefix[index])
                if index not in seen:
                    mask[cursor : cursor + bins] = True
                    seen.add(index)
                cursor += bins
        s.motion.reset_bin_mask.copy_(self.mask_host, non_blocking=True)
        if self.mask_event is not None:
            self.mask_event.record(torch.cuda.current_stream(s.device))
            self.mask_pending = True

    def _retire(self, active_frames, leases):
        s = self.supply
        for index, region in enumerate(self.regions):
            if region.retiring and s.owner.poll_reclaim_group(
                region.tokens, active_frames, execution_leases=leases
            ):
                start = min(t.frame_start for t in region.tokens)
                stop = max(t.frame_stop for t in region.tokens)
                visited = s.motion._region_visited[start:stop]
                sampled_slots = int(visited.sum())
                visited.zero_()
                for token in region.tokens:
                    del s._live[token.generation]
                s._events.append(
                    dict(
                        phase="cohort_reclaimed",
                        sampled_storage_frames=sampled_slots,
                        sampled_storage_scope="Unique physical-consumption slots in this retiring cohort; not global source deduplication",
                        frame_start=start,
                        frame_stop=stop,
                        tick=s._tick_count,
                        generations=[b.generation for b in region.tokens],
                        elapsed_s=time.monotonic() - s._started,
                    )
                )
                self.regions[index] = self._empty_region(index)

    def _rotate(self):
        other = 1 - self.filling
        region = self.regions[other]
        if not region.tokens:
            self.filling = other
            self.rotation_pending = False
            return False
        if not region.retiring:
            groups = self.supply.source.group_ranges
            if groups:
                ready = {i for token in self.regions[self.filling].tokens
                         for index in token.source_windows
                         for i, (a, b) in enumerate(groups) if a <= index < b}
                if len(ready) != len(groups):
                    raise RuntimeError("Cannot retire the last ready reset payload of a dataset group")
            self.supply.owner.close_reset_admission(region.tokens)
            region.retiring = True
            self.supply._events.append(
                dict(
                    phase="cohort_reset_closed",
                    tick=self.supply._tick_count,
                    generations=[b.generation for b in region.tokens],
                    frame_start=min(b.frame_start for b in region.tokens),
                    frame_stop=max(b.frame_stop for b in region.tokens),
                    elapsed_s=time.monotonic() - self.supply._started,
                )
            )
            return True
        return False

    def tick(self, active_frames, leases):
        started = time.monotonic()
        try:
            self._advance(active_frames, leases)
        finally:
            elapsed = time.monotonic() - started
            self.observations["tick_calls"] += 1
            self.observations["tick_wall_s"] += elapsed
            self.observations["tick_max_wall_s"] = max(
                self.observations["tick_max_wall_s"], elapsed
            )

    def _advance(self, active_frames, leases):
        s = self.supply
        status = self.queue.status()
        if status["producer_error"]:
            self.queue.take_ready((0, 0, 0), 1)  # Raise original causal error.
        if s._fully_resident:
            self.queue.request_stop()
            return
        if self.mask_pending:
            if not self.mask_event.query():
                self.observations["mask_pending_polls"] += 1
                return
            self.mask_pending = False
        s._tick_count += 1
        started = time.monotonic()
        self._retire(active_frames, leases)
        self.observations["retirement_poll_wall_s"] += (
            time.monotonic() - started
        )
        changed = False
        if self.installation is not None:
            if not s.motion.try_admit(
                s.owner, self.installation, retain_previous=True
            ):
                self.observations["copy_pending_polls"] += 1
                return
            token = self.installation.reservation
            s._live[token.generation] = token
            self.regions[self.copy_region].tokens.append(token)
            s._admission_receipt(self.installation)
            self.installation = None
            changed = True
        if (
            not s._fully_resident
            and self.future is not None
            and self.future.done()
        ):
            prepared, blocked = self.future.result()
            self.future = None
            if prepared is not None:
                token = self.reserve(prepared, self.filling)
                self.installation = s.motion.stage(s.owner, token, prepared)
                self.copy_region = self.filling
            elif blocked:
                if not self.regions[self.filling].tokens:
                    raise ValueError("An empty region cannot fit a ready page")
                self.rotation_pending = True
        if self.rotation_pending:
            changed |= self._rotate()
        if changed:
            started = time.monotonic()
            self._reconcile_resets()
            self.observations["reset_reconcile_wall_s"] += (
                time.monotonic() - started
            )
        if s._fully_resident:
            self.queue.request_stop()
            return
        if (
            self.future is None
            and self.installation is None
            and not self.rotation_pending
        ):
            if self.queue.status()["ready_pages"]:
                self.future = s._executor.submit(
                    self._prepare, self.regions[self.filling].remaining()
                )
            else:
                self.observations["empty_ready_polls"] += 1

    def close(self):
        self.queue.request_stop()
        if self.future is not None:
            self.future.result()
        if self.installation is not None:
            event = self.installation.event
            if hasattr(event, "synchronize"):
                event.synchronize()
        if self.mask_pending:
            self.mask_event.synchronize()
        self.producer.close()

    def memory(self):
        return dict(
            producer_priority=self.producer.priority,
            packing_priority=self.supply._preparation_priority,
            host_observations=dict(self.observations),
            observation_scope=(
                "Host wall durations only; preparation runs in the background "
                "and overlaps training. Pending/empty polls reuse ready data, "
                "not blocking I/O waits. Nested durations must not be summed."
            ),
            fixed_page_host_stage_bytes=sum(
                t.numel() * t.element_size()
                for t in (*self.halo_stage.values(), self.mask_host)
            ),
            ready_queue=self.queue.status(),
            observed=cpu_memory_snapshot(self.supply.cache),
        )
