"""Ready-only publication, bounded buffering and actual consumer lifetimes."""

import copy
import os
import threading
import time
from multiprocessing import get_context
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.async_reference import (
    AsyncCompactReferences,
)
from holomotion.src.algo.supermimic.reference_pages import (
    CPUPageProducer,
    PageBatchTransform,
    ReadyPageQueue,
    SourcePageReader,
    coalesce_pages,
    halo_slabs,
    owned_page_bytes,
    take_prepared_page,
)
from holomotion.src.algo.supermimic.reference_source import SourceReferenceBins
from holomotion.src.training.h5_dataloader import (
    ClipBatch,
    InfiniteRandomSampler,
    MotionClipBatchCache,
    MotionClipSample,
)


class Kinematics:
    def forward(self, p, r, v, w, q, qd):
        return (
            p[..., None, :],
            r[..., None, :, :],
            v[..., None, :],
            w[..., None, :],
        )


class Dataset:
    max_frame_length = 64

    def __init__(self, count=8, gate=None, fail=None):
        self.windows = [
            SimpleNamespace(
                raw_motion_key=f"clip_{i}",
                start=64 * i,
                length=64,
                shard_index=0,
            )
            for i in range(count)
        ]
        self.clips = {
            w.raw_motion_key: dict(
                start=w.start, length=w.length, motion_fps=50.0
            )
            for w in self.windows
        }
        self.gate, self.fail = gate, fail
        self.entered, self.release = threading.Event(), threading.Event()

    def __len__(self):
        return len(self.windows)

    def set_progress_counter(self, counter):
        pass

    def close(self):
        pass

    def __getitem__(self, index):
        if index == self.gate:
            self.entered.set()
            if not self.release.wait(10):
                raise TimeoutError("Producer gate was not released")
        if index == self.fail:
            raise OSError("Explicit source read failure")
        p = torch.zeros(64, 3)
        p[:, 0] = index * 0.01 + torch.arange(64) * 0.00001
        p[:, 2] = 0.8
        r = torch.zeros(64, 4)
        r[:, 3] = 1
        if hasattr(self, "_source_read_mask"):
            self._source_read_mask[index] = 1
        name = self.windows[index].raw_motion_key
        return MotionClipSample(
            name,
            name,
            index,
            dict(
                ref_root_pos=p,
                ref_root_rot=r,
                ref_dof_pos=torch.zeros(64, 29),
                motion_fps=torch.full((64, 1), 50.0),
            ),
            64,
        )


class SpawnDataset(Dataset):
    def __getstate__(self):
        return {
            key: value
            for key, value in vars(self).items()
            if key not in ("entered", "release")
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.entered, self.release = threading.Event(), threading.Event()


class CountingSpawnDataset(SpawnDataset):
    def __init__(self):
        super().__init__(count=3)
        context = get_context("spawn")
        self.read_calls = context.Value("Q", 0)
        self.completed_batches = context.Value("Q", 0)

    def __getitem__(self, index):
        with self.read_calls.get_lock():
            self.read_calls.value += 1
        return super().__getitem__(index)


class CountingPageTransform(PageBatchTransform):
    def __call__(self, batch):
        result = super().__call__(batch)
        with self.dataset.completed_batches.get_lock():
            self.dataset.completed_batches.value += 1
        return result


@pytest.mark.parametrize("workers", [0, 2])
def test_worker_preparation_keeps_exact_pages_and_cpu_owned_queue(workers):
    data = SpawnDataset()
    supply = AsyncCompactReferences(
        data,
        Kinematics(),
        "cpu",
        publication="pages",
        page_preparation="workers",
        bank_frames=256,
        cache_clips=3,
        num_envs=2,
        buffer_steps=2,
        gamma=0.99,
        goal_stride=5,
        horizon=24,
        future_frames=4,
        seed=3,
        num_workers=workers,
    )
    oracle_data = Dataset()
    oracle = SourcePageReader(
        oracle_data, SourceReferenceBins(oracle_data), Kinematics(), 5, 41
    )
    try:
        rng = torch.get_rng_state().clone()
        wait_for(
            lambda: supply.pages.queue.status()["ready_pages"] >= 2,
            limit=30,
        )
        with supply.pages.queue._condition:
            pages = tuple(p for p, _, _ in supply.pages.queue._pages)
        assert pages
        for page in pages:
            assert not page._pack.is_shared()
            assert page._pack.device.type == "cpu"
            if workers:
                assert page.preparation_process_id != os.getpid()
                assert not page.preparation_cuda_initialized
            else:
                assert page.preparation_process_id == os.getpid()
            index = page.source_window_indices[0]
            expected = oracle.prepare(
                ClipBatch.collate_packed([oracle_data[index]])
            )
            torch.testing.assert_close(
                page._pack, expected._pack, rtol=0, atol=0
            )
            torch.testing.assert_close(
                page.bin_global, expected.bin_global, rtol=0, atol=0
            )
            if expected.neighbor_halo is not None:
                assert not page.neighbor_halo._pack.is_shared()
                torch.testing.assert_close(
                    page.neighbor_halo._pack,
                    expected.neighbor_halo._pack,
                    rtol=0,
                    atol=0,
                )
        assert torch.equal(rng, torch.get_rng_state())
    finally:
        supply.close()
        oracle.close()


def make_supply(
    data, device="cpu", bank_frames=256, ram_reuse="off", read_ahead="memory"
):
    return AsyncCompactReferences(
        data,
        Kinematics(),
        device,
        publication="pages",
        bank_frames=bank_frames,
        cache_clips=3,
        num_envs=2,
        buffer_steps=2,
        gamma=0.99,
        goal_stride=5,
        horizon=24,
        future_frames=4,
        seed=3,
        num_workers=0,
        ram_reuse=ram_reuse,
        read_ahead=read_ahead,
        return_sampler_mixture="eligible-components" if read_ahead == "region" else "global",
    )


def wait_for(action, limit=5):
    end = time.monotonic() + limit
    while not action():
        if time.monotonic() > end:
            raise AssertionError("Expected publication progress did not occur")
        time.sleep(0.002)


@pytest.mark.parametrize("ram_reuse", ["off", "auto"])
def test_delayed_later_payload_does_not_stop_current_reference_use(ram_reuse):
    data = Dataset(gate=7)
    supply = make_supply(data, ram_reuse=ram_reuse)
    try:
        assert data.entered.wait(2)
        first = next(iter(supply._live.values()))
        old = supply.motion._pack[first.frame_start : first.frame_stop].clone()
        frames = torch.tensor([first.frame_start, first.frame_start + 1])
        wait_for(lambda: supply.tick(frames) or len(supply._live) >= 2)
        for _ in range(100):
            supply.tick(frames)
            supply.record_visits(frames)
        torch.testing.assert_close(
            supply.motion._pack[first.frame_start : first.frame_stop],
            old,
            rtol=0,
            atol=0,
        )
        assert not data.release.is_set()
        assert not supply.motion.coverage(final=True)["cache_turnover"]
        assert (
            supply.motion.coverage(final=True)[
                "physical_training_frame_consumptions"
            ]
            == 200
        )
    finally:
        data.release.set()
        supply.close()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("read_ahead", ["memory", "region"])
def test_pages_reclaim_only_after_active_readers_leave_and_keep_history(
    device, read_ahead,
):
    supply = make_supply(Dataset(), device, read_ahead=read_ahead)
    try:
        first = next(iter(supply._live.values()))
        frames = torch.tensor([first.frame_start] * 2, device=device)
        old = supply.motion._pack[first.frame_start : first.frame_stop].clone()
        supply.sampler.value.fill_(0.75)
        wait_for(
            lambda: (
                supply.tick(frames)
                or any(r.retiring for r in supply.pages.regions)
            )
        )
        for _ in range(30):
            supply.tick(frames)
        assert first.generation in supply.owner._banks
        torch.testing.assert_close(
            supply.motion._pack[first.frame_start : first.frame_stop],
            old,
            rtol=0,
            atol=0,
        )
        assert not supply.motion.coverage(final=True)["cache_turnover"]

        def progress():
            current = supply.owner._banks[supply.owner.current]
            frames.fill_(current.frame_start)
            supply.tick(frames)
            return supply.motion.coverage(final=True)["cache_turnover"]

        wait_for(progress)
        assert first.generation not in supply.owner._banks
        assert bool(torch.all(supply.sampler.value == 0.75))
        assert not bool(supply.replay.break_after.any())
        q = supply.pages.queue.status()
        assert q["peak_ready_bytes"] <= q["capacity_bytes"]
    finally:
        supply.close()


def test_full_source_retention_uses_unique_reset_aliases_and_stops_exchange():
    supply = make_supply(Dataset(count=3))
    try:
        frames = torch.tensor([0, 1])
        wait_for(lambda: supply.tick(frames) or supply._fully_resident)
        generations = set(supply.owner._banks)
        aliases = supply.motion.bin_global[
            supply.motion.reset_bin_mask & supply.motion.unique_reset_bins
        ].tolist()
        assert sorted(aliases) == list(range(supply.source.bin_count))
        for _ in range(100):
            supply.tick(frames)
        assert set(supply.owner._banks) == generations
        assert not supply.motion.coverage(final=True)["cache_turnover"]
        assert (
            supply.coverage(final=True)["gpu_resident_unique_source_frames"]
            == 192
        )
        assert supply.pages.queue.stop.is_set()
    finally:
        supply.close()


def test_background_source_failure_surfaces_while_old_data_is_still_ready():
    supply = make_supply(Dataset(fail=7))
    try:
        wait_for(lambda: supply.pages.queue.status()["producer_error"])
        with pytest.raises(
            RuntimeError, match="CPU reference producer failed"
        ):
            supply.tick(torch.tensor([0, 1]))
        assert supply.motion.coverage(final=True)["cache_admissions"] >= 1
    finally:
        supply.close()


def test_spawned_page_preparation_failure_keeps_old_payload_usable():
    supply = AsyncCompactReferences(
        SpawnDataset(fail=7),
        Kinematics(),
        "cpu",
        publication="pages",
        page_preparation="workers",
        bank_frames=256,
        cache_clips=3,
        num_envs=2,
        buffer_steps=2,
        gamma=0.99,
        goal_stride=5,
        horizon=24,
        future_frames=4,
        seed=3,
        num_workers=2,
    )
    try:
        original = supply.motion._pack[:64].clone()
        wait_for(
            lambda: supply.pages.queue.status()["producer_error"], limit=30
        )
        with pytest.raises(
            RuntimeError, match="CPU reference producer failed"
        ):
            supply.tick(torch.tensor([0, 1]))
        torch.testing.assert_close(
            supply.motion._pack[:64], original, rtol=0, atol=0
        )
    finally:
        supply.close()


def test_cpu_budget_backpressures_only_producer_and_preserves_ready_fifo():
    data = Dataset()
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    page = reader.prepare(ClipBatch.collate_packed([data[0]]))
    queue = ReadyPageQueue(owned_page_bytes(page), 41)
    assert queue.put(page)
    completed = threading.Event()
    worker = threading.Thread(
        target=lambda: (queue.put(page), completed.set())
    )
    worker.start()
    try:
        assert not completed.wait(0.05)
        values, blocked = queue.take_ready((105, 2, 2), 1)
        assert len(values) == 1 and values[0] is page and not blocked
        assert completed.wait(1)
        assert queue.status()["peak_ready_bytes"] <= queue.capacity_bytes
    finally:
        queue.request_stop()
        worker.join()
        reader.close()


@pytest.mark.parametrize("dimension", [0, 1, 2])
def test_region_bounds_backpressure_without_skipping_or_waiting_on_consumer(
    dimension,
):
    data = Dataset()
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    pages = [
        reader.prepare(ClipBatch.collate_packed([data[i]])) for i in (0, 1)
    ]
    one = (105, 2, 2)
    limits = [2 * value for value in one]
    limits[dimension] = one[dimension]
    queue = ReadyPageQueue(
        10 * max(map(owned_page_bytes, pages)), 41, max_ready_bounds=limits
    )
    assert queue.put(pages[0])
    finished = threading.Event()
    worker = threading.Thread(
        target=lambda: (queue.put(pages[1]), finished.set())
    )
    worker.start()
    try:
        assert not finished.wait(0.05)
        values, blocked = queue.take_ready(one, 1)
        assert values == [pages[0]] and not blocked
        assert finished.wait(1)
        values, blocked = queue.take_ready(one, 1)
        assert values == [pages[1]] and not blocked
        assert queue.status()["ready_bounds"] == [0, 0, 0]
        assert all(
            peak <= limit
            for peak, limit in zip(
                queue.status()["peak_ready_bounds"], limits, strict=True
            )
        )
    finally:
        queue.request_stop()
        worker.join()
        reader.close()


def test_region_staging_uses_gpu_capacity_and_separate_ram_retention():
    supply = make_supply(Dataset(), read_ahead="region")
    try:
        expected = supply.pages._empty_region(0).remaining()
        assert supply.pages.queue.max_ready_bounds == expected
        assert supply.pages.plan["max_ready_bounds"] == expected
        assert supply.state_dict()["read_ahead"] == "region"
    finally:
        supply.close()
    with pytest.raises(ValueError, match="RAM reuse off"):
        make_supply(Dataset(), ram_reuse="auto", read_ahead="region")


def test_stopping_wakes_a_producer_blocked_on_the_next_gpu_region():
    data = Dataset()
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    pages = [
        reader.prepare(ClipBatch.collate_packed([data[i]])) for i in (0, 1)
    ]
    queue = ReadyPageQueue(
        10 * max(map(owned_page_bytes, pages)), 41,
        max_ready_bounds=(105, 2, 2)
    )
    assert queue.put(pages[0])
    result = []
    finished = threading.Event()

    def publish():
        result.append(queue.put(pages[1]))
        finished.set()

    worker = threading.Thread(target=publish)
    worker.start()
    try:
        assert not finished.wait(0.05)
        queue.request_stop()
        assert finished.wait(1) and result == [False]
        assert queue.status()["ready_pages"] == 1
    finally:
        queue.request_stop()
        worker.join()
        queue.release()
        reader.close()
    assert queue.status()["ready_bounds"] == [0, 0, 0]


def test_page_larger_than_the_next_region_fails_instead_of_waiting_forever():
    data = Dataset()
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    page = reader.prepare(ClipBatch.collate_packed([data[0]]))
    queue = ReadyPageQueue(
        10 * owned_page_bytes(page), 41, max_ready_bounds=(104, 2, 2)
    )
    try:
        with pytest.raises(ValueError, match="GPU region bounds"):
            queue.put(page)
        assert queue.status()["ready_pages"] == 0
    finally:
        reader.close()


def test_coalesced_pages_match_canonical_dense_goals_across_every_boundary():
    from holomotion.src.algo.supermimic.buffer import ReplayBuffer
    from holomotion.src.algo.supermimic.official_return_sampler import (
        OfficialReturnSampler,
        ReturnSamplerConfig,
    )
    from holomotion.src.algo.supermimic.reference_banks import (
        ReferenceBankOwner,
    )
    from holomotion.src.env.reference_tracking.compact_motion import (
        CompactMotionLib,
    )
    from holomotion.src.env.reference_tracking.reference_pool import (
        CompactReferencePool,
    )

    data, kin = Dataset(), Kinematics()
    source = SourceReferenceBins(data)
    reader = SourcePageReader(data, source, kin, 5, 41)
    pages = [
        reader.prepare(ClipBatch.collate_packed([data[i]])) for i in (2, 0, 1)
    ]
    fields = dict(
        _pack=(1024, 71),
        clip_id=1024,
        frame_bin=1024,
        return_sampler_frame_bin=1024,
        clip_start=64,
        clip_end=64,
        clip_len=64,
        source_frame_start=64,
        bin_start=64,
        bin_clip=64,
        bin_global=64,
        unique_reset_bins=64,
    )
    slabs = {
        name: torch.empty(
            shape,
            dtype=(
                torch.float32
                if name == "_pack"
                else torch.bool
                if name == "unique_reset_bins"
                else torch.long
            ),
        )
        for name, shape in fields.items()
    }
    prepared = coalesce_pages(pages, 41, slabs, halo_slabs(41, pinned=False))
    assert prepared.source_window_indices == (2, 0, 1)
    assert prepared.source_halos == ((1, 41), (2, 41), (3, 41))
    pool = CompactReferencePool(
        source, kin, "cpu", bank_frames=1024, lookahead=41, goal_stride=5
    )
    replay = ReplayBuffer(2, 2, "cpu")
    sampler = OfficialReturnSampler(
        ReturnSamplerConfig(),
        source.bin_count,
        pool.num_frames,
        2,
        1.0,
        frame_to_bin=pool.return_sampler_frame_bin,
    )
    owner = ReferenceBankOwner(pool, replay, sampler, lookahead=41)
    token = pool.page_reservation(
        owner, prepared, frame_start=0, clip_start=0, bin_start=0
    )
    transfer = pool.stage(owner, token, prepared)
    assert pool.try_admit(owner, transfer)
    dense = CompactMotionLib.from_cache_batch(
        ClipBatch.collate_packed([data[i] for i in range(len(data))]),
        data,
        kin,
        "cpu",
        goal_stride=5,
    )
    for offset, index in zip((0, 105, 210), (2, 0, 1), strict=True):
        frames = torch.tensor([50, 63])
        actual, _ = pool.local_actor_reference(dict(f=frames + offset), 24, 4)
        expected, _ = dense.local_actor_reference(
            dict(f=frames + index * 64), 24, 4
        )
        for key, value in actual.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    value, expected[key], rtol=0, atol=0
                )
    result = pool.coverage(final=True)
    assert result["loaded_unique_source_frames"] == 233
    assert result["source_neighbor_only_frames"] == 41
    assert result["unique_physical_training_frames_visited"] == 0
    reader.close()


def test_ready_queue_does_not_accumulate_duplicate_corpus_passes():
    data = Dataset()
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    page = reader.prepare(ClipBatch.collate_packed([data[0]]))
    queue = ReadyPageQueue(10 * owned_page_bytes(page), 41)
    assert queue.put(page)
    finished = threading.Event()
    worker = threading.Thread(target=lambda: (queue.put(page), finished.set()))
    worker.start()
    try:
        assert not finished.wait(0.05)
        assert queue.status()["ready_pages"] == 1
        assert queue.status()["unique_ready_source_clips"] == 1
        values, _ = queue.take_ready((105, 2, 2), 1)
        assert values[0] is page
        assert finished.wait(1)
        assert queue.status()["ready_pages"] == 1
    finally:
        queue.request_stop()
        worker.join()
        reader.close()


def test_ready_queue_does_not_skip_a_page_that_cannot_fit_current_region():
    data = Dataset()
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    page = reader.prepare(ClipBatch.collate_packed([data[0]]))
    queue = ReadyPageQueue(2 * owned_page_bytes(page), 41)
    assert queue.put(page)
    values, blocked = queue.take_ready((104, 2, 2), 1)
    assert not values and blocked
    assert queue.status()["ready_pages"] == 1
    values, blocked = queue.take_ready((105, 2, 2), 1)
    assert values[0] is page and not blocked
    reader.close()


def test_complete_ram_retention_shares_one_budget_with_ready_pages():
    data = Dataset(count=3)
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    pages = [
        reader.prepare(ClipBatch.collate_packed([data[i]])) for i in range(3)
    ]
    queue = ReadyPageQueue(512 * 1024, 41, retain_source_pages=3)
    queue.remember(pages[0])
    assert queue.put(pages[1]) and queue.put(pages[2])
    before = queue.status()
    assert before["ram_all_fit_observed"]
    assert before["retained_pages"] == 3
    values, blocked = queue.take_ready((512, 64, 64), 3)
    assert not blocked and values == pages[1:]
    after = queue.status()
    assert after["ready_bytes"] == 0
    assert after["retained_bytes"] == before["retained_bytes"]
    assert after["peak_resident_bytes"] <= queue.capacity_bytes
    assert queue.retained_page(0) is pages[0]
    # An independent duplicate would evade union-byte accounting.
    with pytest.raises(ValueError, match="retained page"):
        queue.put(copy.deepcopy(pages[0]))
    queue.request_stop()
    queue.release()
    assert queue.status()["resident_bytes"] == 0
    reader.close()


def test_oversized_ram_corpus_falls_back_without_excluding_unseen_pages():
    data = Dataset(count=3)
    reader = SourcePageReader(
        data, SourceReferenceBins(data), Kinematics(), 5, 41
    )
    pages = [
        reader.prepare(ClipBatch.collate_packed([data[i]])) for i in range(3)
    ]
    budget = 2 * max(owned_page_bytes(p) for p in pages) + 4096
    queue = ReadyPageQueue(budget, 41, retain_source_pages=3)
    queue.remember(pages[0])
    seen = []
    for page in (*pages[1:], *pages):
        assert queue.put(page)
        result, blocked = queue.take_ready((512, 64, 64), 1)
        assert not blocked
        seen.append(result[0].source_window_indices[0])
    state = queue.status()
    assert seen == [1, 2, 0, 1, 2]
    assert not state["ram_all_fit_observed"]
    assert state["retention_abandoned"]
    assert state["retained_pages"] == 0
    assert state["peak_resident_bytes"] <= budget
    reader.close()


@pytest.mark.parametrize("workers", [0, 2])
def test_ram_replay_keeps_v2_source_order_rng_and_stops_new_disk_requests(
    workers,
):
    data = CountingSpawnDataset()
    transform = CountingPageTransform(data, SourceReferenceBins(data), 5, 41)
    cache = MotionClipBatchCache(
        data, batch_size=1, stage_device=None, num_workers=workers,
        pin_memory=False, asynchronous_refill=True, initial_batch_size=1,
        packed_batches=True, frame_budget=215, bootstrap_on_caller=True,
        post_collate=transform, background_io=True,
    )
    queue = ReadyPageQueue(512 * 1024, 41, retain_source_pages=3)
    first = take_prepared_page(cache.current_batch)
    queue.remember(first)

    def replay_order():
        sampler = InfiniteRandomSampler(data, seed=cache._sampler.seed)
        sampler.epoch = 1
        return sampler

    producer = CPUPageProducer(
        cache, queue, take_prepared_page, transform.close,
        replay_order=replay_order,
    )
    indices = [first.source_window_indices[0]]
    rng = torch.get_rng_state().clone()

    def consume():
        pages, blocked = queue.take_ready((512, 64, 64), 1)
        assert not blocked
        if pages:
            indices.append(pages[0].source_window_indices[0])
        return bool(pages)

    try:
        producer.start()
        while len(indices) < 31:
            wait_for(consume)
        wait_for(lambda: cache._refill_future.done())
        if workers:
            # A completed cache future does not drain other workers' already
            # dispatched prefetch. Count their completed post-collate tasks.
            dispatched = cache._iterator._send_idx
            wait_for(lambda: data.completed_batches.value >= 1 + dispatched)
        settled_reads = data.read_calls.value
        while len(indices) < 61:
            wait_for(consume)
        assert data.read_calls.value == settled_reads
        expected = []
        for epoch in range(21):
            generator = torch.Generator().manual_seed(
                cache._sampler.seed + epoch
            )
            expected.extend(
                torch.randperm(len(data), generator=generator).tolist()
            )
        assert indices == expected[:len(indices)]
        assert torch.equal(rng, torch.get_rng_state())
        assert queue.status()["ram_reused_pages"] >= 58
        assert queue.status()["peak_resident_bytes"] <= queue.capacity_bytes
    finally:
        producer.close()
        cache.close()


@pytest.mark.parametrize("action", ["close", "reinitialize"])
def test_cache_lifecycle_joins_workers_with_an_iterator_still_referenced(
    action,
):
    data = CountingSpawnDataset()
    cache = MotionClipBatchCache(
        data, batch_size=1, stage_device=None, num_workers=2,
        pin_memory=False, asynchronous_refill=True, initial_batch_size=1,
        packed_batches=True, frame_budget=215, bootstrap_on_caller=True,
        background_io=True,
    )
    try:
        wait_for(lambda: cache._refill_future.done(), limit=30)
        cache._refill_future.result()
        iterator = cache._iterator
        workers = tuple(iterator._workers)
        assert len(workers) == 2 and all(w.is_alive() for w in workers)
        if action == "close":
            cache.close()
        else:
            cache.set_seed(3)
        # Retain the iterator to prove explicit cleanup rather than __del__.
        assert iterator._shutdown
        assert all(not worker.is_alive() for worker in workers)
    finally:
        cache.close()


def test_ram_retention_survives_real_region_reuse_without_changing_history():
    supply = make_supply(Dataset(count=8), ram_reuse="auto")
    try:
        frames = torch.tensor([0, 1])
        for name in ("value", "count", "effort"):
            getattr(supply.sampler, name).fill_(0.75)
        history = {
            name: getattr(supply.sampler, name).clone()
            for name in ("value", "count", "effort")
        }
        rng = torch.get_rng_state().clone()

        def reused():
            current = supply.owner._banks[supply.owner.current]
            frames.fill_(current.frame_start)
            supply.tick(frames)
            coverage = supply.motion.coverage(final=True)
            return coverage["cache_storage_reuses"] >= 8

        wait_for(reused)
        queue = supply.pages.queue.status()
        assert queue["ram_all_fit_observed"]
        assert queue["ram_reused_pages"] > 8
        assert queue["peak_resident_bytes"] <= queue["capacity_bytes"]
        assert not supply._fully_resident
        for name, expected in history.items():
            torch.testing.assert_close(
                getattr(supply.sampler, name), expected, rtol=0, atol=0
            )
        assert torch.equal(rng, torch.get_rng_state())
        assert not bool(supply.replay.break_after.any())
    finally:
        supply.close()


def test_ram_overflow_publishes_all_sources_and_preserves_history():
    supply = make_supply(Dataset(count=32), ram_reuse="auto")
    try:
        frames = torch.tensor([0, 1])
        supply.sampler.value.fill_(0.75)
        wait_for(lambda: supply.pages.queue.status()["retention_abandoned"])

        def complete_pass():
            current = supply.owner._banks[supply.owner.current]
            frames.fill_(current.frame_start)
            supply.tick(frames)
            coverage = supply.motion.coverage(final=True)
            return coverage["gpu_ever_admitted_primary_source_clips"] == 32

        wait_for(complete_pass)
        queue = supply.pages.queue.status()
        assert not queue["ram_all_fit_observed"]
        assert not queue["retained_pages"]
        assert not queue["ram_reused_pages"]
        assert queue["peak_resident_bytes"] <= queue["capacity_bytes"]
        assert bool(torch.all(supply.sampler.value == 0.75))
        assert not bool(supply.replay.break_after.any())
    finally:
        supply.close()


def test_automatic_ready_budget_respects_observed_container_reserve():
    from holomotion.src.algo.supermimic.reference_publication import (
        queue_budget,
    )

    gib = 1024**3
    supply = SimpleNamespace(
        capacity_plan=dict(
            automatic=True,
            num_workers=2,
            available=dict(
                cpu_available_bytes=32 * gib, cpu_reserve_bytes=16 * gib
            ),
            estimate=dict(
                host_total_peak_bound_bytes=5 * gib,
                host_hdf5_cache_bound_bytes=0,
            ),
        ),
        motion=SimpleNamespace(bank_frames=1024),
        source=SimpleNamespace(max_clip_frames=64),
        lookahead=41,
        dataset=Dataset(),
    )
    plan = queue_budget(supply)
    assert plan["capacity_bytes"] > 0
    assert (
        plan["capacity_bytes"] + plan["fixed_host_bound_bytes"] + 16 * gib
        == 32 * gib
    )
    supply.capacity_plan["available"]["cpu_available_bytes"] = 16 * gib
    with pytest.raises(ValueError, match="Insufficient bounded RAM"):
        queue_budget(supply)
