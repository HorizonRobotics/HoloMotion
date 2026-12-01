"""CPU-only, byte-bounded ready pages and immutable compact coalescing."""

import copy
import hashlib
import os
import sys
import threading
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from holomotion.src.env.reference_tracking.compact_motion import (
    CompactMotionLib,
)
from holomotion.src.training.background_io import lower_background_io_priority
from holomotion.src.training.h5_dataloader import ClipBatch

PAGE_FIELDS = (
    "_pack",
    "clip_id",
    "frame_bin",
    "return_sampler_frame_bin",
    "clip_start",
    "clip_end",
    "clip_len",
    "source_frame_start",
    "bin_start",
    "bin_clip",
    "bin_global",
    "unique_reset_bins",
)
HALO_FIELDS = (
    "_pack",
    "clip_id",
    "return_sampler_frame_bin",
    "clip_start",
    "clip_end",
    "clip_len",
    "source_frame_start",
)
# Charge singleton containers rather than assuming an average load factor.
# This covers queue entries, bounds, source-ID set growth and deque blocks.
QUEUE_PAGE_OVERHEAD_BYTES = (
    2 * sys.getsizeof((None, None, None))
    + 4 * sys.getsizeof(0)
    + sys.getsizeof({0})
    + sys.getsizeof(deque([None]))
)


def page_bounds(page, lookahead):
    halo = page.neighbor_halo
    return (
        page.num_frames + lookahead,
        page.num_bins,
        len(page.names) + (len(halo.names) if halo is not None else 0),
    )


def owned_page_bytes(page):
    """Charge CPU page storage, metadata and bounded queue bookkeeping."""
    objects, storages = set(), set()

    def visit(value):
        if id(value) in objects:
            return 0
        objects.add(id(value))
        size = sys.getsizeof(value)
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu":
                raise ValueError("The ready queue accepts CPU tensors only")
            storage = value.untyped_storage()
            key = storage.data_ptr()
            if key not in storages:
                storages.add(key)
                size += storage.nbytes()
        elif isinstance(value, SimpleNamespace):
            size += visit(vars(value))
        elif isinstance(value, dict):
            size += sum(visit(k) + visit(v) for k, v in value.items())
        elif isinstance(value, (list, tuple)):
            size += sum(visit(v) for v in value)
        return size

    return visit(page) + QUEUE_PAGE_OVERHEAD_BYTES


class ReadyPageQueue:
    """Capacity pressure blocks the producer; consumers never wait for data."""

    def __init__(
        self,
        capacity_bytes,
        lookahead,
        *,
        retain_source_pages=0,
        max_ready_bounds=None,
    ):
        if type(capacity_bytes) is not int or capacity_bytes < 1:
            raise ValueError("CPU ready queue requires a positive byte budget")
        self.capacity_bytes, self.lookahead = capacity_bytes, lookahead
        self.stop = threading.Event()
        self._condition = threading.Condition()
        self._pages = deque()
        self._source_ids = set()
        self._bytes = self._peak = self._produced = self._consumed = 0
        self._error = None
        if max_ready_bounds is not None and (
            len(max_ready_bounds) != 3
            or any(
                type(value) is not int or value < 1
                for value in max_ready_bounds
            )
            or retain_source_pages
        ):
            raise ValueError(
                "Ready bounds require three positive FIFO capacities"
            )
        self.max_ready_bounds = (
            None if max_ready_bounds is None else tuple(max_ready_bounds)
        )
        self._ready_bounds = [0, 0, 0]
        self._peak_ready_bounds = [0, 0, 0]
        if type(retain_source_pages) is not int or retain_source_pages < 0:
            raise ValueError("RAM retention requires a source page count")
        self._retain_count = retain_source_pages
        self._retained = {}
        self._retained_bytes = self._resident_peak = self._ram_hits = 0
        self._ram_complete = False
        self._retention_abandoned = None
        self._shuffle_entry_bytes = self._shuffle_fixed_bytes = 0
        if retain_source_pages:
            generator = torch.Generator(device="cpu")
            state = generator.get_state()
            # The existing sampler holds an int64 permutation and its Python
            # list. Reserve generator replacement and fixed tensor metadata.
            self._shuffle_entry_bytes = (
                8
                + sys.getsizeof(retain_source_pages - 1)
                + sys.getsizeof([None])
                - sys.getsizeof([])
            )
            self._shuffle_fixed_bytes = (
                2
                * (
                    state.numel() * state.element_size()
                    + sys.getsizeof(generator)
                )
                + sys.getsizeof(state)
                + sys.getsizeof(state.untyped_storage())
                + sys.getsizeof([])
                + sys.getsizeof(iter(()))
            )

    def remember(self, page, charged=None):
        """Attempt full-corpus retention inside the same ready-byte budget.

        Queued pages share their retained allocation. If a partial corpus
        already exceeds the budget, release consumed records and keep the
        ordinary FIFO; unseen source pages are never excluded.
        """
        if not self._retain_count or self._retention_abandoned is not None:
            return
        charged = owned_page_bytes(page) if charged is None else charged
        identity = page.source_window_indices[0]
        discarded = None
        with self._condition:
            if not 0 <= identity < self._retain_count:
                raise ValueError("Retained page changed its source identity")
            if self.stop.is_set():
                return
            if self._ram_complete:
                if self._retained[identity] is not page:
                    raise ValueError("RAM replay must use the retained page")
                return
            # A singleton dictionary per entry conservatively charges table
            # growth as well; page-owned identities are already charged.
            table_charge = sys.getsizeof({0: None}) + self._shuffle_entry_bytes
            if not self._retained:
                table_charge += sys.getsizeof({}) + self._shuffle_fixed_bytes
            repeated = identity in self._retained
            if repeated or (
                self._retained_bytes + charged + table_charge
                > self.capacity_bytes
            ):
                discarded, self._retained = self._retained, {}
                self._retained_bytes = 0
                self._retention_abandoned = (
                    "Source pass repeated before full retention"
                    if repeated
                    else "Observed retained pages exceed byte budget"
                )
            else:
                self._retained[identity] = page
                self._retained_bytes += charged + table_charge
                self._resident_peak = max(
                    self._resident_peak, self._retained_bytes
                )
                self._ram_complete = len(self._retained) == self._retain_count
        if discarded is not None:
            # Destruction of old CPU records must not hold the consumer lock.
            discarded.clear()

    def ram_complete(self):
        with self._condition:
            return self._ram_complete

    def retained_page(self, index):
        with self._condition:
            if self.stop.is_set():
                return None
            if not self._ram_complete:
                raise RuntimeError("RAM source is not complete")
            self._ram_hits += 1
            return self._retained[index]

    def put(self, page):
        charged = owned_page_bytes(page)
        if charged > self.capacity_bytes:
            raise ValueError("One complete reference page exceeds CPU budget")
        bounds = page_bounds(page, self.lookahead)
        if self.max_ready_bounds is not None and any(
            value > limit
            for value, limit in zip(bounds, self.max_ready_bounds, strict=True)
        ):
            raise ValueError(
                "One reference page exceeds its GPU region bounds"
            )
        identity = page.source_window_indices[0]
        self.remember(page, charged)
        with self._condition:
            while (
                self._bytes + charged > self.capacity_bytes
                or identity in self._source_ids
                or (
                    self.max_ready_bounds is not None
                    and any(
                        ready + added > limit
                        for ready, added, limit in zip(
                            self._ready_bounds,
                            bounds,
                            self.max_ready_bounds,
                            strict=True,
                        )
                    )
                )
            ):
                if self.stop.is_set():
                    return False
                self._condition.wait()
            if self.stop.is_set():
                return False
            self._pages.append((page, charged, bounds))
            self._source_ids.add(identity)
            self._bytes += charged
            if self.max_ready_bounds is not None:
                self._ready_bounds = [
                    ready + added
                    for ready, added in zip(
                        self._ready_bounds, bounds, strict=True
                    )
                ]
                self._peak_ready_bounds = [
                    max(peak, ready)
                    for peak, ready in zip(
                        self._peak_ready_bounds,
                        self._ready_bounds,
                        strict=True,
                    )
                ]
            self._peak = max(self._peak, self._bytes)
            self._resident_peak = max(
                self._resident_peak, self._bytes, self._retained_bytes
            )
            self._produced += 1
            self._condition.notify_all()
        return True

    def take_ready(self, limits, max_pages):
        result, used = [], [0, 0, 0]
        with self._condition:
            if self._error is not None:
                raise RuntimeError(
                    "CPU reference producer failed"
                ) from self._error
            while self._pages and len(result) < max_pages:
                page, charged, bounds = self._pages[0]
                if any(
                    a + b > limit
                    for a, b, limit in zip(used, bounds, limits, strict=True)
                ):
                    break
                self._pages.popleft()
                self._source_ids.remove(page.source_window_indices[0])
                used = [a + b for a, b in zip(used, bounds, strict=True)]
                result.append(page)
                self._bytes -= charged
                if self.max_ready_bounds is not None:
                    self._ready_bounds = [
                        ready - removed
                        for ready, removed in zip(
                            self._ready_bounds, bounds, strict=True
                        )
                    ]
                self._consumed += 1
            blocked = bool(self._pages) and not result
            self._condition.notify_all()
        return result, blocked

    def status(self):
        with self._condition:
            return dict(
                ready_pages=len(self._pages),
                unique_ready_source_clips=len(self._source_ids),
                ready_bytes=self._bytes,
                capacity_bytes=self.capacity_bytes,
                peak_ready_bytes=self._peak,
                ready_bounds=(
                    list(self._ready_bounds)
                    if self.max_ready_bounds is not None
                    else None
                ),
                peak_ready_bounds=(
                    list(self._peak_ready_bounds)
                    if self.max_ready_bounds is not None
                    else None
                ),
                max_ready_bounds=self.max_ready_bounds,
                produced_pages=self._produced,
                consumed_pages=self._consumed,
                stopped=self.stop.is_set(),
                producer_error=(repr(self._error) if self._error else None),
                retention_requested=bool(self._retain_count),
                retained_pages=len(self._retained),
                retained_bytes=self._retained_bytes,
                resident_bytes=max(self._bytes, self._retained_bytes),
                peak_resident_bytes=self._resident_peak,
                ram_all_fit_observed=self._ram_complete,
                ram_reused_pages=self._ram_hits,
                ram_shuffle_reserve_bytes=(
                    self._shuffle_fixed_bytes
                    + len(self._retained) * self._shuffle_entry_bytes
                    if self._retained
                    else 0
                ),
                retention_abandoned=self._retention_abandoned,
            )

    def request_stop(self):
        self.stop.set()
        with self._condition:
            self._condition.notify_all()

    def fail(self, error):
        with self._condition:
            self._error = error
            self._condition.notify_all()

    def release(self):
        with self._condition:
            old, self._pages = self._pages, deque()
            identities, self._source_ids = self._source_ids, set()
            retained, self._retained = self._retained, {}
            self._retained_bytes = 0
            self._bytes = 0
            self._ready_bounds = [0, 0, 0]
            self._condition.notify_all()
        # Destroy potentially large CPU records outside the consumer lock.
        old.clear()
        identities.clear()
        retained.clear()


class CPUPageProducer:
    def __init__(
        self,
        cache,
        queue,
        prepare,
        close_reader,
        *,
        replay_order=None,
        resource_gate=None,
    ):
        self.cache, self.queue = cache, queue
        self.prepare, self.close_reader = prepare, close_reader
        self.thread = None
        self.priority = None
        self.replay_order = replay_order
        self.resource_gate = resource_gate

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.priority = lower_background_io_priority()
            replay = None
            while not self.queue.stop.is_set():
                if self.replay_order is not None and self.queue.ram_complete():
                    if replay is None:
                        replay = iter(self.replay_order())
                    with self._work(), torch.device("cpu"):
                        page = self.queue.retained_page(next(replay))
                    if page is None:
                        break
                    # Do not promote more disk batches. Existing bounded
                    # prefetch may finish; RAM publication never waits for it.
                else:
                    future = self.cache._refill_future
                    if future is None or not future.done():
                        # Only the CPU producer sleeps; collection never waits.
                        self.queue.stop.wait(0.002)
                        continue
                    with self._work(), torch.device("cpu"):
                        if not self.cache.try_advance():
                            continue
                        page = self.prepare(self.cache.current_batch)
                if not self.queue.put(page):
                    break
        except Exception as error:
            if not self.queue.stop.is_set():
                self.queue.fail(error)
        finally:
            self.close_reader()
            if self.queue.stop.is_set():
                self.queue.release()

    def _work(self):
        from contextlib import nullcontext

        return (
            self.resource_gate.unit() if self.resource_gate else nullcontext()
        )

    def close(self):
        self.queue.request_stop()
        if self.thread is not None:
            self.thread.join()
        else:
            self.close_reader()
        self.queue.release()


class SourcePageReader:
    """Existing HDF5 conversion, with independent neighbor-reader handles."""

    def __init__(self, dataset, source, kin, goal_stride, lookahead):
        self.dataset, self.source, self.kin = dataset, source, kin
        self.goal_stride, self.lookahead = goal_stride, lookahead
        self.neighbor_reader = copy.copy(dataset)
        self.neighbor_reader.set_progress_counter(None)

    def _compact(self, batch):
        return self.source.bind_bank(
            CompactMotionLib.from_cache_batch(
                batch,
                self.dataset,
                self.kin,
                "cpu",
                goal_stride=self.goal_stride,
            )
        )

    def prepare(self, batch):
        if len(batch.window_indices) != 1:
            raise ValueError(
                "Page producer requires singleton primary batches"
            )
        bank = self._compact(batch)
        index = bank.source_window_indices[0] + 1
        samples, frames = [], 0
        while index < len(self.dataset) and frames < self.lookahead:
            sample = self.neighbor_reader[index]
            samples.append(sample)
            frames += sample.length
            index += 1
        neighbor = (
            self._compact(ClipBatch.collate_packed(samples))
            if samples
            else None
        )
        self.source.bind_page(bank, neighbor, lookahead=self.lookahead)
        prepared = SimpleNamespace(
            **{
                name: getattr(bank, name)
                for name in (
                    *PAGE_FIELDS,
                    "names",
                    "num_frames",
                    "num_bins",
                    "device",
                    "source_window_indices",
                    "source_metadata_identity",
                    "neighbor_halo",
                )
            }
        )
        # Compact MotionLib derived views point back to the library. Keep
        # only independently owned tensors, never these temporary cycles.
        for value in (bank, neighbor):
            if value is not None:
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
                    delattr(value, name)
        return prepared

    def close(self):
        self.neighbor_reader.close()


@dataclass
class PreparedReferenceBatch(ClipBatch):
    reference_page: object = None


class PageBatchTransform:
    """Prepare compact references inside existing CPU DataLoader workers."""

    def __init__(self, dataset, source, goal_stride, lookahead):
        self.dataset, self.source = dataset, source
        self.goal_stride, self.lookahead = goal_stride, lookahead
        self.reader = None

    def __getstate__(self):
        state = dict(vars(self))
        # Caller bootstrap may have opened neighbor HDF5 handles. Each spawned
        # worker creates a reader; parent handles and CUDA owners stay local.
        state["reader"] = None
        return state

    def __call__(self, batch):
        from contextlib import nullcontext

        gate = getattr(self.dataset, "_background_resource_gate", None)
        with gate.unit() if gate else nullcontext():
            return self._prepare(batch)

    def _prepare(self, batch):
        with torch.device("cpu"):
            if self.reader is None:
                # Compact CPU preparation never evaluates body FK. Its derived
                # views are removed before publication; no GPU kin is needed.
                self.reader = SourcePageReader(
                    self.dataset,
                    self.source,
                    None,
                    self.goal_stride,
                    self.lookahead,
                )
            try:
                page = self.reader.prepare(batch)
            except BaseException:
                self.close()
                raise
        page.preparation_process_id = os.getpid()
        page.preparation_cuda_initialized = torch.cuda.is_initialized()
        info = torch.utils.data.get_worker_info()
        priority = getattr(
            info.dataset if info else self.dataset,
            "_background_io_state",
            {},
        )
        page.preparation_nice = priority.get("nice_after")
        page.preparation_nice_before = priority.get("nice_before")
        page.preparation_idle_io = priority.get("idle_io_applied")
        page.preparation_cpu_threads = torch.get_num_threads()
        return PreparedReferenceBatch(**vars(batch), reference_page=page)

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None


def take_prepared_page(batch):
    """Release worker shared-memory lifetimes before buffering ready pages."""
    page = batch.reference_page
    if page is None:
        raise ValueError("CPU worker returned no prepared reference page")
    # Ready queues can retain many pages while Replay readers drain. Ordinary
    # CPU-owned copies avoid accumulating shared-memory file descriptors there.
    # Caller bootstrap and zero-worker refills already own ordinary storage.
    return copy.deepcopy(page) if page._pack.is_shared() else page


def halo_slabs(lookahead, *, pinned):
    clips = 1 + (lookahead - 1) // 44
    return {
        name: torch.empty(
            (lookahead, 71)
            if name == "_pack"
            else lookahead
            if name in ("clip_id", "return_sampler_frame_bin")
            else clips,
            dtype=torch.float32 if name == "_pack" else torch.long,
            device="cpu",
            pin_memory=pinned,
        )
        for name in HALO_FIELDS
    }


def coalesce_pages(pages, lookahead, slabs, halo_stage, resource_gate=None):
    from contextlib import nullcontext

    with resource_gate.unit() if resource_gate else nullcontext():
        return _coalesce_pages(
            pages, lookahead, slabs, halo_stage, resource_gate
        )


def _coalesce_pages(pages, lookahead, slabs, halo_stage, resource_gate):
    """Pack ready pages into fixed CPU slabs without waiting for I/O."""
    if not pages:
        return None
    frames = sum(p.num_frames + lookahead for p in pages) - lookahead
    bins = sum(p.num_bins for p in pages)
    names = []
    for index, page in enumerate(pages):
        names.extend(page.names)
        if index + 1 < len(pages) and page.neighbor_halo is not None:
            names.extend(page.neighbor_halo.names)
    clips = len(names)
    sizes = dict(
        _pack=frames,
        clip_id=frames,
        frame_bin=frames,
        return_sampler_frame_bin=frames,
        clip_start=clips,
        clip_end=clips,
        clip_len=clips,
        source_frame_start=clips,
        bin_start=bins,
        bin_clip=bins,
        bin_global=bins,
        unique_reset_bins=bins,
    )
    output = SimpleNamespace(
        **{name: value[: sizes[name]] for name, value in slabs.items()}
    )
    f = c = b = 0
    seen, prefixes = set(), {}
    for number, page in enumerate(pages):
        if resource_gate is not None:
            resource_gate.checkpoint()
        n, nc, nb = page.num_frames, len(page.names), page.num_bins
        halo = page.neighbor_halo
        for name in ("_pack", "return_sampler_frame_bin"):
            getattr(output, name)[f : f + n].copy_(getattr(page, name))
        output.clip_id[f : f + n].copy_(page.clip_id).add_(c)
        output.frame_bin[f : f + n].copy_(page.frame_bin).add_(b)
        for name in ("clip_start", "clip_end"):
            getattr(output, name)[c : c + nc].copy_(getattr(page, name)).add_(
                f
            )
        for name in ("clip_len", "source_frame_start"):
            getattr(output, name)[c : c + nc].copy_(getattr(page, name))
        output.bin_start[b : b + nb].copy_(page.bin_start).add_(f)
        output.bin_clip[b : b + nb].copy_(page.bin_clip).add_(c)
        output.bin_global[b : b + nb].copy_(page.bin_global)
        identity = page.source_window_indices[0]
        output.unique_reset_bins[b : b + nb].fill_(identity not in seen)
        seen.add(identity)
        if halo is not None:
            for identity, count in zip(
                halo.source_window_indices,
                halo.source_prefix_frames,
                strict=True,
            ):
                prefixes[identity] = max(prefixes.get(identity, 0), count)
        f, c, b = f + n, c + nc, b + nb
        if number + 1 < len(pages):
            guard = slice(f, f + lookahead)
            output.frame_bin[guard].fill_(b - 1)
            if halo is None:
                output._pack[guard].copy_(
                    page._pack[-1:].expand(lookahead, -1)
                )
                output.clip_id[guard].fill_(c - 1)
                output.return_sampler_frame_bin[guard].fill_(
                    int(page.return_sampler_frame_bin[-1])
                )
            else:
                output._pack[guard].copy_(halo._pack)
                output.clip_id[guard].copy_(halo.clip_id).add_(c)
                output.return_sampler_frame_bin[guard].copy_(
                    halo.return_sampler_frame_bin
                )
                nh = len(halo.names)
                for name in ("clip_start", "clip_end"):
                    getattr(output, name)[c : c + nh].copy_(
                        getattr(halo, name)
                    ).add_(f)
                for name in ("clip_len", "source_frame_start"):
                    getattr(output, name)[c : c + nh].copy_(
                        getattr(halo, name)
                    )
                c += nh
            f += lookahead
    last = pages[-1].neighbor_halo
    if last is not None:
        halo = SimpleNamespace(
            **{
                name: halo_stage[name][: len(getattr(last, name))]
                for name in HALO_FIELDS
            }
        )
        for name in HALO_FIELDS:
            getattr(halo, name).copy_(getattr(last, name))
        for name in ("names", "source_window_indices", "source_prefix_frames"):
            setattr(halo, name, getattr(last, name))
    else:
        halo = None
    output.neighbor_halo = halo
    output.names, output.num_frames, output.num_bins = names, frames, bins
    output.device = "cpu"
    output.source_window_indices = tuple(
        p.source_window_indices[0] for p in pages
    )
    output.source_metadata_identity = pages[0].source_metadata_identity
    output.source_halos = tuple(sorted(prefixes.items()))
    output.preparation_process_ids = tuple(
        sorted(
            {
                getattr(page, "preparation_process_id", os.getpid())
                for page in pages
            }
        )
    )
    output.preparation_priorities = [
        dict(process_id=pid, nice=nice, idle_io=idle, nice_before=before)
        for pid, nice, idle, before in sorted(
            {
                (
                    getattr(page, "preparation_process_id", os.getpid()),
                    getattr(page, "preparation_nice", None),
                    getattr(page, "preparation_idle_io", None),
                    getattr(page, "preparation_nice_before", None),
                )
                for page in pages
            },
            key=lambda row: (row[0], str(row[1]), str(row[2]), str(row[3])),
        )
    ]
    digest = hashlib.sha256(memoryview(output._pack.numpy()).cast("B"))
    if halo is not None:
        digest.update(memoryview(halo._pack.numpy()).cast("B"))
    output.prepared_payload_sha256 = digest.hexdigest()
    return output
