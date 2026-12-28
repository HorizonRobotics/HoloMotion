"""Native compact collector/replay supply using the existing v2 cache.

The storage owner and producer are incremental and opt-in. Capacity respects
observed resources and the existing training reserves; explicit diagnostic
capacities remain available. The full eligible Dataset remains the source.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.multiprocessing as mp

from holomotion.src.algo.supermimic.reference import reference_publication
from holomotion.src.algo.supermimic.runtime.buffer import ReplayBuffer
from holomotion.src.algo.supermimic.reference.official_return_sampler import OfficialReturnSampler, ReturnSamplerConfig
from holomotion.src.algo.supermimic.reference.reference_banks import ReferenceBankOwner
from holomotion.src.algo.supermimic.reference.reference_pages import PageBatchTransform
from holomotion.src.algo.supermimic.reference.reference_source import SourceReferenceBins
from holomotion.src.env.reference_tracking.compact_motion import (
    CompactMotionLib,
    _RootOnlyFK,
)
from holomotion.src.env.reference_tracking.mdp import MAX_STEP_REWARD, CONTROL_DT
from holomotion.src.env.reference_tracking.release_objective import MAX_RATES
from holomotion.src.env.reference_tracking.reference_pool import (
    CompactReferencePool,
)
from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES
from holomotion.src.utils.background_io import lower_background_io_priority
from holomotion.src.data.reference.cache import MotionClipBatchCache


class AsyncCompactReferences:
    def __init__(
        self,
        dataset,
        kin,
        device,
        *,
        bank_frames=None,
        tracking_recipe="native",
        stationary_compact=False,
        return_sampler_mixture="global",
        cache_clips=None,
        num_envs,
        buffer_steps,
        gamma,
        goal_stride,
        horizon,
        future_frames,
        seed,
        mixed_actuators=False,
        environment_domains=None,
        num_workers=0,
        publication="banks",
        page_preparation="parent",
        ram_reuse="off",
        read_ahead="memory",
        source_index=None,
        initial_prepared_batch=None,
        resource_gate=None,
        resume_state=None,
    ):
        if cache_clips is not None and (
            type(cache_clips) is not int or cache_clips < 1
        ):
            raise ValueError("Reference cache clip capacity must be positive")
        if bank_frames is not None and type(bank_frames) is not int:
            raise ValueError("Reference frame capacity must be an integer")
        if publication not in ("banks", "pages"):
            raise ValueError("Unknown reference publication mode")
        if page_preparation not in ("parent", "workers") or (
            page_preparation == "workers" and publication != "pages"
        ):
            raise ValueError(
                "Worker page preparation requires page publication"
            )
        if ram_reuse not in ("off", "auto") or (
            ram_reuse != "off" and publication != "pages"
        ):
            raise ValueError("RAM reuse requires page publication")
        if read_ahead not in ("memory", "region") or (
            read_ahead == "region"
            and (publication != "pages" or ram_reuse != "off" or return_sampler_mixture != "eligible-components")
        ):
            raise ValueError(
                "Region read-ahead requires pages and RAM reuse off"
            )
        self.read_ahead = read_ahead
        self.ram_reuse = ram_reuse
        self.page_preparation = page_preparation
        self._page_transform = None
        self.publication, self.pages = publication, None
        self.dataset, self.device = dataset, device
        self._started = time.monotonic()
        self._timing = {}
        self._tick_count = 0
        self._events = []
        self._executor = self._future = self._candidate = (
            self._installation
        ) = None
        self._closed = False
        self._preparation_priority = None
        self._fully_resident = False
        self._source_contract = []
        for path in getattr(dataset, "_manifest_paths", ()):
            meta = json.loads(Path(path).read_text())
            # The v2 reader itself uses XYZW when its optional declaration is
            # absent. Reject declarations that contradict this convention.
            order = meta.get("root_quaternion_order", "xyzw")
            if meta.get("dof_names") != G1_JOINT_NAMES or order != "xyzw":
                raise ValueError(
                    "Async reference source must use SDK joints and XYZW"
                )
            self._source_contract.append(
                dict(
                    root_quaternion_order=order,
                    quaternion_order_declared="root_quaternion_order" in meta,
                )
            )
        self.resource_gate = resource_gate
        self.source = (
            SourceReferenceBins(dataset)
            if source_index is None else source_index
        )
        if self.source.dataset is not dataset:
            raise ValueError(
                "Prepared source index belongs to another dataset"
            )
        self._timing["source_index_ready_s"] = time.monotonic() - self._started
        self.lookahead = horizon + (future_frames - 1) * goal_stride + 2
        if self.source.dataset_groups and (publication != "pages" or ram_reuse != "off"):
            raise ValueError("Grouped async sources require pages, eligible components and RAM reuse off")
        if bank_frames is None:
            from holomotion.src.algo.supermimic.reference.reference_capacity import available_reference_memory, plan_reference_capacity

            self.capacity_plan = plan_reference_capacity(
                self.source,
                self.lookahead,
                available_reference_memory(device),
                max_workers=num_workers,
                num_envs=num_envs,
                publication=publication,
                page_preparation=page_preparation,
            )
            bank_frames = self.capacity_plan["bank_frames"]
            num_workers = self.capacity_plan["num_workers"]
            planned_clips = self.capacity_plan["cache_clips"]
            cache_clips = (
                planned_clips
                if cache_clips is None
                else min(cache_clips, planned_clips)
            )
            self.capacity_plan["cache_clips"] = cache_clips
        else:
            cache_clips = cache_clips or min(
                len(dataset), (bank_frames - self.lookahead) // 44
            )
            self.capacity_plan = dict(
                automatic=False,
                bank_frames=bank_frames,
                cache_clips=cache_clips,
                num_workers=num_workers,
                estimate_scope=(
                    "Explicit capacity; resource bounds not inferred"
                ),
            )
        if self.source.dataset_groups and sum(self.source.group_max_frames) + len(self.source.group_max_frames) * self.lookahead > bank_frames:
            raise ValueError("Every reference region must fit one complete clip per dataset group")
        if self.source.max_clip_frames + self.lookahead > bank_frames:
            raise ValueError(
                "Reference bank must fit every complete source clip"
            )
        if publication == "pages" and (
            (bank_frames - self.lookahead) // 44
            < 1 + min((self.lookahead + 43) // 44, len(dataset) - 1)
        ):
            raise ValueError("Reference region cannot fit page halo metadata")
        if resume_state is not None:
            if initial_prepared_batch is not None:
                raise ValueError("Async restart cannot reuse a fresh-start prepared batch")
            from holomotion.src.algo.supermimic.reference.async_checkpoint import prepare_resume_source

            prepare_resume_source(dataset, self.source, resume_state)
        else:
            for name in ("_async_checkpoint_seed", "_async_checkpoint_offset"):
                if hasattr(dataset, name):
                    delattr(dataset, name)
        dataset._fk_transform = _RootOnlyFK()
        self._read_mask = mp.RawArray("B", len(dataset))
        dataset._source_read_mask = self._read_mask
        dataset._background_resource_gate = resource_gate
        if initial_prepared_batch is not None:
            page = initial_prepared_batch.reference_page
            loaded = list(page.source_window_indices)
            if page.neighbor_halo is not None:
                loaded.extend(page.neighbor_halo.source_window_indices)
            for index in loaded:
                self._read_mask[index] = 1
        if page_preparation == "workers":
            self._page_transform = PageBatchTransform(
                dataset, self.source, goal_stride, self.lookahead
            )
        # The eager C8 reader draws one DataLoader base seed. Isolate all
        # cache worker setup draws, then retain that same single draw.
        with torch.random.fork_rng(devices=[]):
            self.cache = MotionClipBatchCache(
                dataset,
                batch_size=1 if publication == "pages" else cache_clips,
                stage_device=None,
                num_workers=num_workers,
                prefetch_factor=2,
                pin_memory=False,
                persistent_workers=num_workers > 0,
                seed=seed,
                asynchronous_refill=True,
                initial_batch_size=1,
                bootstrap_on_caller=True,
                post_collate=self._page_transform,
                background_io=True,
                initial_prepared_batch=initial_prepared_batch,
                bootstrap_refill_batches=(
                    max(0, len(self.source.dataset_groups) - 1)
                    if (
                        resume_state is None
                        and publication == "pages"
                        and page_preparation == "workers"
                        and os.environ.get(
                            "HOLOMOTION_REFERENCE_DIRECT_STARTUP"
                        ) == "1"
                    )
                    else 0
                ),
                packed_batches=True,
                frame_budget=bank_frames - self.lookahead,
                excluded_tensor_names=(
                    "ref_rg_pos",
                    "ref_rb_rot",
                    "ref_body_vel",
                    "ref_body_ang_vel",
                    "ref_dof_vel",
                    "ref_root_vel",
                    "ref_root_ang_vel",
                    "frame_flag",
                ),
            )
        if resource_gate is not None:
            resource_gate.attach_cache(self.cache)
        self._timing["first_cpu_batch_ready_s"] = (
            time.monotonic() - self._started
        )
        try:
            torch.empty((), dtype=torch.int64, device="cpu").random_()
            pool = CompactReferencePool
            if stationary_compact:
                from holomotion.src.env.reference_tracking.paged_stationary_reference import PagedStationaryReference
                pool = PagedStationaryReference
            self.motion = pool(
                self.source,
                kin,
                device,
                bank_frames=bank_frames,
                lookahead=self.lookahead,
                goal_stride=goal_stride,
            )
            self.replay = ReplayBuffer(
                buffer_steps, num_envs, device, mixed_actuators=mixed_actuators, environment_domains=environment_domains,
                sonic_height=tracking_recipe in ("sonic_release_no_contact", "sonic_v11_no_contact"),
                heft=tracking_recipe == "heft_finetune_no_contact",
            )
            self.sampler = OfficialReturnSampler(
                ReturnSamplerConfig(gamma=gamma, mixture=return_sampler_mixture),
                self.source.bin_count,
                self.motion.num_frames,
                num_envs,
                MAX_STEP_REWARD if tracking_recipe in ("native", "supermimic_official") else MAX_RATES[tracking_recipe] * CONTROL_DT,
                device=device,
                frame_to_bin=self.motion.return_sampler_frame_bin,
            )
            self.owner = ReferenceBankOwner(
                self.motion,
                self.replay,
                self.sampler,
                lookahead=self.lookahead,
            )
            # Fixed pinned slabs are allocated once before collection. The
            # CPU preparation uses no CUDA allocation or stream API.
            pin = torch.device(device).type == "cuda"
            capacity = bank_frames - self.lookahead
            sizes = dict(
                clip_id=capacity,
                frame_bin=capacity,
                return_sampler_frame_bin=capacity,
                clip_start=self.motion.clip_capacity,
                clip_end=self.motion.clip_capacity,
                clip_len=self.motion.clip_capacity,
                source_frame_start=self.motion.clip_capacity,
                bin_start=self.motion.bin_capacity,
                bin_clip=self.motion.bin_capacity,
                bin_global=self.motion.bin_capacity,
                unique_reset_bins=self.motion.bin_capacity,
            )
            self._slabs = {
                name: torch.empty(
                    size,
                    dtype=torch.bool
                    if name == "unique_reset_bins"
                    else torch.long,
                    pin_memory=pin,
                )
                for name, size in sizes.items()
            }
            self._slabs["_pack"] = torch.empty(
                (capacity, 71),
                dtype=torch.float32,
                pin_memory=pin,
                device="cpu",
            )
            self._executor = ThreadPoolExecutor(
                max_workers=1, initializer=self._initialize_preparation_thread
            )
            self._future = self._candidate = self._installation = None
            self._live = {}
            self._closed = False
            if resume_state is not None:
                from holomotion.src.algo.supermimic.reference.async_checkpoint import restore_reference_state

                self._kin = kin
                self.pages = reference_publication.PagePublication(self, kin)
                restore_reference_state(self, resume_state)
                self.pages.start()
                self._timing["reference_restart_ready_s"] = time.monotonic() - self._started
                return
            if publication == "pages":
                self.pages = reference_publication.PagePublication(self, kin)
                first, event = self.pages.first(self.cache.current_batch)
                reservation = self.pages.reserve(first, 0)
            else:
                first, event = self._prepare(self.cache.current_batch, kin)
                reservation = self.motion.reservation(self.owner, 0, first)
            installation = self.motion.stage(
                self.owner, reservation, first, prepared_event=event
            )
            # Only the first complete eligible payload is required at startup.
            if hasattr(installation.event, "synchronize"):
                installation.event.synchronize()
            assert self.motion.try_admit(self.owner, installation)
            self._live[
                reservation.generation if self.pages is not None else 0
            ] = reservation
            if self.pages is not None:
                self.pages.first_admitted(reservation)
            self._admission_receipt(installation)
            self._timing["first_reference_ready_s"] = (
                time.monotonic() - self._started
            )
            self._kin = kin
            if self.pages is not None:
                self.pages.start()
        except BaseException:
            self.close()
            raise

    def _initialize_preparation_thread(self):
        self._preparation_priority = lower_background_io_priority()

    def _prepare(self, batch, kin):
        # This worker path is deliberately CPU-only, including its metadata.
        with torch.device("cpu"):
            bank = self.source.bind_bank(
                CompactMotionLib.from_cache_batch(
                    batch,
                    self.dataset,
                    kin,
                    "cpu",
                    goal_stride=self.motion.goal_stride,
                )
            )
        digest = hashlib.sha256()
        digest.update(memoryview(bank._pack.numpy()).cast("B"))
        bank.prepared_payload_sha256 = digest.hexdigest()
        for name, slab in self._slabs.items():
            value = getattr(bank, name)
            view = slab[: len(value)]
            view.copy_(value)
            setattr(bank, name, view)
        fields = (
            *self._slabs,
            "names",
            "num_frames",
            "num_bins",
            "device",
            "source_window_indices",
            "source_metadata_identity",
            "prepared_payload_sha256",
        )
        prepared = SimpleNamespace(
            **{name: getattr(bank, name) for name in fields}
        )
        # The temporary full MotionLib has derived-field backreferences. The
        # transfer record needs only packed storage and metadata; break these
        # cycles so large ordinary CPU intermediates are released promptly.
        for name in (
            "root_R",
            "root_v_local",
            "root_w_local",
            "root_gz",
            "body_p",
            "body_R",
            "body_v",
            "body_w",
        ):
            delattr(bank, name)
        return prepared, None

    def tick(self, active_frames, *, execution_leases=()):
        """Advance ready work while keeping existing data usable."""
        if self._closed:
            raise RuntimeError("Reference supply is closed")
        if self.pages is not None:
            self.pages.tick(active_frames, execution_leases)
            return
        self._tick_count += 1
        if self._fully_resident:
            return
        for slot, bank in tuple(self._live.items()):
            if bank.generation != self.owner.current:
                if self.owner.poll_reclaim(
                    bank, active_frames, execution_leases=execution_leases
                ):
                    self._events.append(
                        dict(
                            phase="reclaimed",
                            tick=self._tick_count,
                            generation=bank.generation,
                            elapsed_s=time.monotonic() - self._started,
                        )
                    )
                    del self._live[slot]
        if self._installation is not None:
            if self.motion.try_admit(self.owner, self._installation):
                bank = self._installation.reservation
                self._live[bank.frame_start // self.motion.bank_frames] = bank
                self._admission_receipt(self._installation)
                self._installation = None
                if self._fully_resident:
                    return
        if self._future is not None and self._future.done():
            self._candidate = self._future.result()
            self._future = None
        if self._candidate is not None and self._installation is None:
            free = next(
                (slot for slot in (0, 1) if slot not in self._live), None
            )
            if free is not None:
                bank, event = self._candidate
                reservation = self.motion.reservation(self.owner, free, bank)
                self._installation = self.motion.stage(
                    self.owner, reservation, bank, prepared_event=event
                )
                self._candidate = None
        if (
            self._candidate is None
            and self._future is None
            and self._installation is None
        ):
            if self.cache.try_advance():
                self._future = self._executor.submit(
                    self._prepare, self.cache.current_batch, self._kin
                )

    def _admission_receipt(self, installation):
        self._events.append(
            dict(
                phase="admitted",
                tick=self._tick_count,
                generation=installation.reservation.generation,
                source_windows=list(installation.reservation.source_windows),
                prepared_payload_sha256=installation.prepared.prepared_payload_sha256,
                preparation_process_ids=getattr(
                    installation.prepared, "preparation_process_ids", ()
                ),
                preparation_priorities=getattr(
                    installation.prepared, "preparation_priorities", ()
                ),
                payload_scope="Ordered normalized compact FP32 fields",
                elapsed_s=time.monotonic() - self._started,
            )
        )
        self._retain_complete_source()

    def _retain_complete_source(self):
        """Stop replacement only when all source clips are actually ready.

        A CPU metadata proof precedes opening reset admission. No producer
        wait, GPU reduction or source payload scan belongs in this check.
        Duplicate aliases across banks must never multiply sampling weight.
        """
        count = len(self.dataset)
        current = next(
            bank
            for bank in self._live.values()
            if bank.generation == self.owner.current
        )
        available = tuple(self._live.values())
        if self.pages is not None:
            available = tuple(
                bank
                for bank in available
                if bank.generation in self.owner._reset_banks
            )
        candidates = (
            (current,),
            (current, *(b for b in available if b is not current)),
        )
        for banks in candidates:
            if sum(len(bank.source_windows) for bank in banks) < count:
                continue
            indices = {i for bank in banks for i in bank.source_windows}
            # bind_bank already verified every ID is in [0, count).
            if len(indices) != count:
                continue
            # All writes have completed and every source bin is represented
            # exactly once. Retain these immutable regions for this run.
            self.owner.retain_reset_banks(banks)
            seen = set()
            for bank in banks:
                self.motion.reset_bin_mask[
                    bank.bin_start : bank.bin_stop
                ].fill_(True)
                cursor = bank.bin_start
                for index in bank.source_windows:
                    bins = int(
                        self.source.prefix[index + 1]
                        - self.source.prefix[index]
                    )
                    if index in seen:
                        self.motion.reset_bin_mask[
                            cursor : cursor + bins
                        ].zero_()
                    seen.add(index)
                    cursor += bins
            self._fully_resident = True
            self._timing["all_references_ready_s"] = (
                time.monotonic() - self._started
            )
            self._events.append(
                dict(
                    phase="fully_resident",
                    tick=self._tick_count,
                    generations=[bank.generation for bank in banks],
                    source_windows=count,
                    elapsed_s=self._timing["all_references_ready_s"],
                )
            )
            return

    def record_visits(self, frames):
        if (
            frames.numel()
            and "first_physical_consumption_s" not in self._timing
        ):
            self._timing["first_physical_consumption_s"] = (
                time.monotonic() - self._started
            )
        self.motion.record_visits(frames)

    def note_update(self, kind):
        if kind not in ("world", "actor"):
            raise ValueError("Reference timing update must be world or actor")
        key = f"first_{kind}_update_s"
        if key not in self._timing:
            self._timing[key] = time.monotonic() - self._started

    def audit_events_since(self, cursor):
        if type(cursor) is not int or not 0 <= cursor <= len(self._events):
            raise ValueError("Invalid reference audit event cursor")
        return self._events[cursor:]

    def audit_state(self):
        """CPU-only identity for diagnosis even after a CUDA failure."""
        return dict(
            owner=self.owner.state_dict(),
            source=self.source.summary(),
            capacity_plan=self.capacity_plan,
            timing=dict(self._timing),
            admission_events=list(self._events),
        )

    def state_dict(self, *, final=False, detailed=True):
        result = dict(
            owner=self.owner.state_dict(include_source_windows=detailed),
            capacity_plan=self.capacity_plan,
            source=self.source.summary(),
            source_contract=list(self._source_contract),
            coverage=self.coverage(final=final),
            timing_origin="Supply construction, after Dataset metadata setup",
            memory=self.memory_summary(),
            timing=dict(self._timing),
            fully_resident=self._fully_resident,
            loader_readiness=self.cache.asynchronous_status(),
            publication=self.publication,
            page_preparation=self.page_preparation,
            ram_reuse=self.ram_reuse,
            read_ahead=self.read_ahead,
        )
        if self.pages is not None:
            result["cpu_ready_queue"] = self.pages.queue.status()
            result["cpu_ready_queue_plan"] = self.pages.plan
        if self.resource_gate is not None:
            result["background_resources"] = self.resource_gate.summary()
        if detailed:
            result["admission_events"] = list(self._events)
        else:
            result["admission_event_count"] = len(self._events)
        return result

    def coverage(self, *, final=False):
        result = self.motion.coverage(final=final)
        # NumPy nonzero traverses twice. Workers can add set bytes between
        # those passes, invalidating its output size. Snapshot without taking
        # a producer lock; each shared byte changes only from zero to one.
        read_snapshot = np.frombuffer(self._read_mask, dtype=np.uint8).copy()
        loaded = np.flatnonzero(read_snapshot)
        frames = int(
            (
                self.source.frame_prefix[loaded + 1]
                - self.source.frame_prefix[loaded]
            ).sum()
        )
        result.update(
            gpu_ever_ready_unique_source_clips=result[
                "loaded_unique_source_clips"
            ],
            gpu_ever_ready_unique_source_frames=result[
                "loaded_unique_source_frames"
            ],
            loaded_unique_source_clips=len(loaded),
            loaded_unique_source_frames=frames,
            loaded_fraction_of_source=frames / self.source.frames,
            loaded_scope="Unique successful CPU reads; includes prefetch",
        )
        resident = {
            index
            for token in self._live.values()
            for index in token.source_windows
        }
        result["gpu_resident_unique_source_frames"] = sum(
            self.dataset.windows[index].length for index in resident
        )
        prefixes = {}
        for token in self._live.values():
            for index, count in token.source_halos:
                if index not in resident:
                    prefixes[index] = max(prefixes.get(index, 0), count)
        result["gpu_resident_unique_source_frames"] += sum(prefixes.values())
        return result

    def memory_summary(self):
        def size(tensors):
            return sum(t.numel() * t.element_size() for t in tensors)

        fields = (
            "_pack",
            "clip_id",
            "frame_bin",
            "clip_start",
            "clip_end",
            "clip_len",
            "bin_start",
            "bin_clip",
            "bin_global",
            "unique_reset_bins",
            "source_frame_start",
            "return_sampler_frame_bin",
            "_seen",
            "_unique_count",
        )
        result = dict(
            host_stage_capacity_bytes=size(self._slabs.values()),
            shared_read_bitmap_bytes=len(self._read_mask),
            host_stage_is_pinned=self._slabs["_pack"].is_pinned(),
            reference_storage_bytes=size(
                getattr(self.motion, n) for n in fields
            ),
            replay_tensor_bytes=size(
                (*self.replay.data.values(), self.replay.break_after)
            ),
            sampler_tensor_bytes=size(
                (
                    *[getattr(self.sampler, n) for n in self.sampler.TENSORS],
                    self.sampler.frame_to_bin,
                )
            ),
            scope=(
                "Owned tensors only; excludes worker metadata, raw queues, "
                "learner and allocator peaks"
            ),
        )
        if self.pages is not None:
            result["page_publication"] = self.pages.memory()
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.resource_gate is not None:
            if self.pages is not None:
                self.pages.queue.request_stop()
            self.resource_gate.close()
        try:
            if self.pages is not None:
                self.pages.close()
            if self._executor is not None:
                self._executor.shutdown(wait=True)
            if self._future is not None:
                _, event = self._future.result()
                if event is not None:
                    event.synchronize()
            if self._candidate is not None and self._candidate[1] is not None:
                self._candidate[1].synchronize()
            if self._installation is not None and hasattr(
                self._installation.event, "synchronize"
            ):
                self._installation.event.synchronize()
        finally:
            try:
                self.cache.close()
            finally:
                if self._page_transform is not None:
                    self._page_transform.close()
