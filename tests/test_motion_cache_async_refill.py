"""Real producer/consumer tests with controlled disk-like delays."""

import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.training.h5_dataloader import (
    MotionClipBatchCache,
    MotionClipSample,
    _InitialBatchSampler,
)


class DelayedDataset:
    max_frame_length = 44

    def __init__(self, fail=False, gated=True):
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = 0
        self.fail = fail
        self.gated = gated
        self.closed = False

    def __len__(self):
        return 8

    def set_progress_counter(self, counter):
        pass

    def __getitem__(self, index):
        self.calls += 1
        if self.calls == 2:
            self.started.set()
            if self.gated and not self.release.wait(5):
                raise TimeoutError("test producer was not released")
            if self.fail:
                raise OSError("source read failed")
        return MotionClipSample(
            motion_key=str(index),
            raw_motion_key=str(index),
            window_index=index,
            tensors={"ref_dof_pos": torch.full((44, 29), float(index))},
            length=44,
        )

    def close(self):
        self.closed = True


def cache_for(dataset, **kwargs):
    return MotionClipBatchCache(
        dataset,
        batch_size=2,
        initial_batch_size=1,
        asynchronous_refill=True,
        num_workers=0,
        pin_memory=kwargs.pop("pin_memory", False),
        persistent_workers=False,
        **kwargs,
    )


def wait_for(predicate, seconds=3):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition did not become true")
        time.sleep(0.002)


def test_small_first_batch_preserves_every_source_index_in_order():
    sampler = _InitialBatchSampler(list(range(10)), 1, 4)
    assert list(sampler) == [[0], [1, 2, 3, 4], [5, 6, 7, 8], [9]]
    assert len(sampler) == 4


def test_first_clip_starts_consumer_while_second_read_is_blocked():
    dataset = DelayedDataset()
    cache = cache_for(dataset)
    try:
        assert dataset.started.wait(2)
        assert not dataset.release.is_set()
        assert cache.clip_count == 1
        old = cache.current_batch
        before = old.tensors["ref_dof_pos"].clone()
        started = time.perf_counter()
        for _ in range(100):
            assert not cache.try_advance()
            # Consumer can actually use the old data while I/O is blocked.
            torch.testing.assert_close(old.tensors["ref_dof_pos"], before)
        assert time.perf_counter() - started < 1
        assert cache.current_batch is old
        assert cache.swap_index == 0
        dataset.release.set()
        wait_for(cache.try_advance)
        assert cache.clip_count == 2
        assert cache.swap_index == 1
        torch.testing.assert_close(old.tensors["ref_dof_pos"], before)
    finally:
        dataset.release.set()
        cache.close()
    assert dataset.closed


def test_producer_failure_is_reported_without_discarding_current_data():
    dataset = DelayedDataset(fail=True, gated=False)
    cache = cache_for(dataset)
    try:
        old = cache.current_batch
        wait_for(lambda: cache.asynchronous_status()["loader_result_ready"])
        with pytest.raises(OSError, match="source read failed"):
            cache.try_advance()
        assert cache.current_batch is old
        assert cache.swap_index == 0
    finally:
        dataset.release.set()
        cache.close()


def test_async_mode_does_not_silently_call_blocking_advance():
    dataset = DelayedDataset()
    cache = cache_for(dataset)
    try:
        with pytest.raises(RuntimeError, match="try_advance"):
            cache.advance()
    finally:
        dataset.release.set()
        cache.close()


def test_cuda_readiness_is_polled_without_waiting_or_losing_source_owner():
    class Event:
        ready = False
        waits = 0

        def query(self):
            return self.ready

        def synchronize(self):
            self.waits += 1

    dataset = DelayedDataset()
    cache = cache_for(dataset)
    try:
        dataset.release.set()
        cache._stop_refill()
        event, producer = Event(), object()
        old = cache.current_batch
        replacement = SimpleNamespace(lengths=torch.zeros(2))
        future = Future()
        future.set_result((replacement, event, producer))
        cache._refill_future = future
        cache._refill_executor = SimpleNamespace(submit=lambda _: Future())
        assert not cache.try_advance()
        assert event.waits == 0
        assert cache.current_batch is old
        event.ready = True
        assert cache.try_advance()
        assert cache._current_source is producer
        assert cache.current_batch is replacement
        assert event.waits == 0
    finally:
        cache._refill_executor = None
        dataset.release.set()
        cache.close()


@pytest.mark.parametrize("initial", [0, 3, True])
def test_invalid_first_batch_is_rejected_before_loading(initial):
    with pytest.raises(ValueError, match="initial_batch_size"):
        MotionClipBatchCache(
            DelayedDataset(),
            batch_size=2,
            asynchronous_refill=True,
            initial_batch_size=initial,
        )


def test_same_source_sequence_as_synchronous_cache():
    dataset = DelayedDataset(gated=False)
    cache = cache_for(dataset)
    try:
        collected = list(cache.current_batch.window_indices.tolist())
        for _ in range(8):
            wait_for(cache.try_advance)
            collected.extend(cache.current_batch.window_indices.tolist())
        from holomotion.src.training.h5_dataloader import InfiniteRandomSampler

        iterator = iter(InfiniteRandomSampler(dataset))
        assert collected == [next(iterator) for _ in collected]
    finally:
        cache.close()


def test_caller_bootstrap_is_usable_before_worker_setup_finishes(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = MotionClipBatchCache._build_iterator

    def delayed_setup(self, *args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("Worker setup gate was not released")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MotionClipBatchCache, "_build_iterator", delayed_setup)
    dataset = DelayedDataset(gated=False)
    cache = cache_for(dataset, bootstrap_on_caller=True)
    try:
        assert entered.wait(1)
        assert not release.is_set()
        first = cache.current_batch
        assert cache.clip_count == 1
        before = first.tensors["ref_dof_pos"].clone()
        for _ in range(100):
            assert not cache.try_advance()
            torch.testing.assert_close(first.tensors["ref_dof_pos"], before)
        release.set()
        wait_for(cache.try_advance)
        assert cache.clip_count == 2
    finally:
        release.set()
        cache.close()


@pytest.mark.parametrize("direct_refills", [0, 5])
def test_caller_bootstrap_preserves_batches_and_rng(direct_refills):
    records = []
    for bootstrap in (False, True):
        torch.manual_seed(8174)
        cache = cache_for(
            DelayedDataset(gated=False),
            bootstrap_on_caller=bootstrap,
            bootstrap_refill_batches=direct_refills if bootstrap else 0,
        )
        try:
            state = torch.get_rng_state().clone()
            indices = [cache.current_batch.window_indices.tolist()]
            for _ in range(8):
                wait_for(cache.try_advance)
                indices.append(cache.current_batch.window_indices.tolist())
            # Background iterator construction/prefetch must not draw from
            # the RNG used by Actor/WM initialization and training.
            assert torch.equal(torch.get_rng_state(), state)
            records.append((indices, state, torch.rand(16)))
        finally:
            cache.close()
    assert records[0][0] == records[1][0]
    assert torch.equal(records[0][1], records[1][1])
    torch.testing.assert_close(records[0][2], records[1][2], rtol=0, atol=0)


@pytest.mark.parametrize("asynchronous,initial,pin", [
    (False, None, False), (True, None, False), (True, 1, True),
])
def test_caller_bootstrap_requires_its_cpu_singleton_contract(
    asynchronous, initial, pin,
):
    with pytest.raises(ValueError, match="bootstrap_on_caller"):
        MotionClipBatchCache(
            DelayedDataset(), batch_size=2, asynchronous_refill=asynchronous,
            initial_batch_size=initial, pin_memory=pin,
            bootstrap_on_caller=True,
        )


def test_hdf5_serialization_excludes_parent_handles_without_closing_them(
    tmp_path,
):
    import pickle
    from collections import OrderedDict

    import h5py

    from holomotion.src.training.h5_dataloader import (
        Hdf5MotionDataset,
        Hdf5RootDofDataset,
    )

    with h5py.File(tmp_path / "bootstrap.h5", "w") as handle:
        handle["sample"] = [1, 2, 3]
        for kind in (Hdf5MotionDataset, Hdf5RootDofDataset):
            dataset = kind.__new__(kind)
            dataset._file_handles = OrderedDict({0: handle})
            dataset.source_marker = "unchanged"
            restored = pickle.loads(pickle.dumps(dataset))
            assert restored._file_handles == {}
            assert restored.source_marker == "unchanged"
            assert handle.id.valid
            assert dataset._file_handles[0] is handle


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA runtime required"
)
def test_actual_cuda_copy_stream_keeps_old_batch_usable():
    dataset = DelayedDataset()
    cache = cache_for(dataset, stage_device="cuda:0", pin_memory=True)
    try:
        old = cache.current_batch
        torch.cuda.synchronize()
        before = old.tensors["ref_dof_pos"].clone()
        assert not cache.try_advance()
        dataset.release.set()
        wait_for(cache.try_advance)
        torch.testing.assert_close(old.tensors["ref_dof_pos"], before)
        assert cache.current_batch.tensors["ref_dof_pos"].is_cuda
        ids = cache.current_batch.window_indices.cpu()
        for i, index in enumerate(ids):
            torch.testing.assert_close(
                cache.current_batch.tensors["ref_dof_pos"][i],
                torch.full((44, 29), float(index), device="cuda"),
            )
    finally:
        dataset.release.set()
        cache.close()


def test_mode_change_finishes_old_producer_before_replacing_iterator():
    dataset = DelayedDataset(gated=False)
    cache = cache_for(dataset)
    try:
        cache.set_mode("val")
        assert cache.clip_count == 2
        assert cache._mode == "val"
        cache.set_mode("train")
        assert cache.clip_count == 1
    finally:
        cache.close()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA runtime required"
)
def test_copy_stream_allocation_survives_dropped_consumer_reference():
    dataset = DelayedDataset()
    cache = MotionClipBatchCache(
        dataset,
        batch_size=1,
        initial_batch_size=1,
        asynchronous_refill=True,
        stage_device="cuda:0",
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
    )
    try:
        expected = cache.current_batch.tensors["ref_dof_pos"].cpu().clone()
        consumer = torch.cuda.Stream()
        with torch.cuda.stream(consumer):
            batch = cache.current_batch
            torch.cuda._sleep(200_000_000)
            observed = batch.tensors["ref_dof_pos"].clone()
        del batch
        dataset.release.set()
        wait_for(cache.try_advance)
        # Force allocations on the producer stream while the old consumer runs.
        with torch.cuda.stream(cache._copy_stream):
            for _ in range(64):
                temporary = torch.empty_like(
                    cache.current_batch.tensors["ref_dof_pos"]
                )
                temporary.fill_(-123)
        consumer.synchronize()
        torch.testing.assert_close(observed.cpu(), expected, rtol=0, atol=0)
    finally:
        dataset.release.set()
        cache.close()
