"""The complete supply keeps ready data usable behind delayed disk reads."""

import threading

import pytest
import torch

from holomotion.src.algo.supermimic.async_reference import (
    AsyncCompactReferences,
)
from holomotion.src.training.h5_dataloader import MotionClipSample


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

    def __init__(self, delayed=False):
        from types import SimpleNamespace

        self.windows = [
            SimpleNamespace(
                raw_motion_key=f"clip_{i}",
                start=i * 64,
                length=64,
                shard_index=0,
            )
            for i in range(3)
        ]
        self.clips = {
            w.raw_motion_key: dict(start=w.start, length=64, motion_fps=50.0)
            for w in self.windows
        }
        self.delayed = delayed
        self.calls = 0
        self.blocked, self.release = threading.Event(), threading.Event()

    def __len__(self):
        return 3

    def set_progress_counter(self, counter):
        pass

    def close(self):
        pass

    def __getitem__(self, index):
        self.calls += 1
        if self.delayed and self.calls == 2:
            self.blocked.set()
            if not self.release.wait(20):
                raise TimeoutError("Test producer was not released")
        p = torch.zeros(64, 3)
        p[:, 2] = 0.8
        r = torch.zeros(64, 4)
        r[:, 3] = 1.0
        t = dict(
            ref_root_pos=p,
            ref_root_rot=r,
            ref_dof_pos=torch.zeros(64, 29),
            motion_fps=torch.full((64, 1), 50.0),
        )
        if hasattr(self, "_source_read_mask"):
            self._source_read_mask[index] = 1
        name = self.windows[index].raw_motion_key
        return MotionClipSample(name, name, index, t, 64)


def create(dataset, device):
    return AsyncCompactReferences(
        dataset,
        Kinematics(),
        device,
        bank_frames=256,
        cache_clips=3,
        num_envs=2,
        buffer_steps=2,
        gamma=0.99,
        goal_stride=5,
        horizon=24,
        future_frames=4,
        seed=3,
        num_workers=0,
    )


def test_delayed_producer_does_not_stall_or_discard_current_data():
    dataset = Dataset(delayed=True)
    supply = None
    try:
        supply = create(dataset, "cpu")
        assert dataset.blocked.wait(1)
        generation = supply.owner.current
        active = torch.tensor([0, 1])
        for _ in range(100):
            supply.tick(active)
            supply.record_visits(active)
        assert supply.owner.current == generation
        coverage = supply.coverage(final=True)
        assert coverage["cache_admissions"] == 1
        assert coverage["loaded_unique_source_clips"] == 1
        assert coverage["gpu_ever_ready_unique_source_clips"] == 1
        assert coverage["gpu_resident_unique_source_frames"] == 64
        assert coverage["unique_physical_training_frames_visited"] == 2
        assert coverage["physical_training_frame_consumptions"] == 200
        state = supply.state_dict(final=True)
        event = state["admission_events"][0]
        assert len(event["prepared_payload_sha256"]) == 64
        assert event["tick"] == 0 and event["source_windows"]
        assert "first_physical_consumption_s" in state["timing"]
        assert state["memory"]["shared_read_bitmap_bytes"] == 3
        supply.note_update("world")
        assert "first_world_update_s" in supply.state_dict()["timing"]
    finally:
        dataset.release.set()
        if supply is not None:
            supply.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_background_preparation_is_cpu_only_during_global_graph_capture():
    supply = create(Dataset(), "cuda:0")
    gate = threading.Event()

    def prepare():
        assert gate.wait(10)
        return supply._prepare(supply.cache.current_batch, supply._kin)

    try:
        x = torch.ones(1024, device="cuda")
        torch.sin(x)
        torch.cuda.synchronize()
        future = supply._executor.submit(prepare)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gate.set()
            bank, event = future.result(timeout=10)
            result = torch.sin(x)
        assert event is None and bank.device == "cpu"
        assert bank._pack.is_pinned()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(result, torch.sin(x))
    finally:
        gate.set()
        supply.close()


def test_manifest_coordinate_contract_is_checked_before_producer_start(
    tmp_path,
):
    import json

    dataset = Dataset()
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            dict(dof_names=["wrong_joint"], root_quaternion_order="wxyz")
        )
    )
    dataset._manifest_paths = [str(path)]
    with pytest.raises(ValueError, match="SDK joints and XYZW"):
        create(dataset, "cpu")
    assert dataset.calls == 0


def test_complete_ready_source_stops_turnover_without_duplicated_reset_bins(
    monkeypatch,
):
    import time

    supply = create(Dataset(), "cpu")
    try:
        deadline = time.monotonic() + 10
        while not supply._fully_resident and time.monotonic() < deadline:
            supply.tick(torch.tensor([0, 1]))
            time.sleep(0.001)
        assert supply._fully_resident
        assert "all_references_ready_s" in supply.state_dict()["timing"]
        mask = supply.motion.reset_bin_mask & supply.motion.unique_reset_bins
        aliases = supply.motion.bin_global[mask]
        assert sorted(aliases.tolist()) == list(range(supply.source.bin_count))
        generations = set(supply.owner._banks)
        sampler = supply.sampler
        sampler.value.fill_(0.75)

        def no_further_turnover(*args, **kwargs):
            raise AssertionError("Fully resident data must stay usable")

        monkeypatch.setattr(supply.cache, "try_advance", no_further_turnover)
        monkeypatch.setattr(supply.owner, "poll_reclaim", no_further_turnover)
        for _ in range(100):
            supply.tick(torch.tensor([0, 1]))
        assert set(supply.owner._banks) == generations
        assert supply.sampler is sampler
        assert torch.all(sampler.value == 0.75)
        assert supply.audit_events_since(0)[-1]["phase"] == "fully_resident"
    finally:
        supply.close()


def test_source_that_does_not_fit_keeps_replacing_drained_banks():
    import time

    supply = AsyncCompactReferences(
        Dataset(), Kinematics(), "cpu", bank_frames=128, cache_clips=3,
        num_envs=2, buffer_steps=2, gamma=0.99, goal_stride=5,
        horizon=24, future_frames=4, seed=3, num_workers=0,
    )
    try:
        deadline = time.monotonic() + 10
        while supply.owner._generation < 5 and time.monotonic() < deadline:
            current = next(
                bank for bank in supply._live.values()
                if bank.generation == supply.owner.current
            )
            active = torch.full((2,), current.frame_start, dtype=torch.long)
            supply.tick(active)
            time.sleep(0.001)
        assert supply.owner._generation >= 5
        assert not supply._fully_resident
        assert "all_references_ready_s" not in supply.state_dict()["timing"]
    finally:
        supply.close()


def test_single_clip_source_is_resident_at_first_admission():
    class SingleClipDataset(Dataset):
        def __init__(self):
            super().__init__()
            self.windows = self.windows[:1]

        def __len__(self):
            return len(self.windows)

    supply = create(SingleClipDataset(), "cpu")
    try:
        assert supply._fully_resident
        assert supply.owner._generation == 1
        assert supply._future is None
        assert supply._installation is None
        assert supply.state_dict()["coverage"]["cache_admissions"] == 1
        assert supply._timing["all_references_ready_s"] <= (
            supply._timing["first_reference_ready_s"]
        )
    finally:
        supply.close()


def test_read_coverage_is_a_snapshot_when_producer_adds_flags(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    supply = AsyncCompactReferences.__new__(AsyncCompactReferences)
    raw = bytearray(10000)
    raw[:100] = b"\x01" * 100
    supply._read_mask = raw
    supply.source = SimpleNamespace(
        frame_prefix=np.arange(10001, dtype=np.int64), frames=10000
    )
    supply._live = {}
    supply.dataset = SimpleNamespace(windows=[])
    supply.motion = SimpleNamespace(
        coverage=lambda **_: dict(
            loaded_unique_source_clips=0,
            loaded_unique_source_frames=0,
        )
    )
    original = np.flatnonzero

    def producer_writes_during_aggregation(array):
        # Model writes after the consumer captured its observation. The
        # worker never waits for statistics and only changes 0 -> 1.
        raw[:] = b"\x01" * len(raw)
        return original(array)

    monkeypatch.setattr(np, "flatnonzero", producer_writes_during_aggregation)
    first = supply.coverage()
    assert first["loaded_unique_source_frames"] == 100
    assert first["loaded_unique_source_clips"] == 100
    assert supply.coverage()["loaded_unique_source_frames"] == 10000


def test_detailed_audit_is_separate_from_progress_and_needs_no_gpu(
    monkeypatch,
):
    supply = create(Dataset(), "cpu")
    try:
        full = supply.state_dict()
        compact = supply.state_dict(detailed=False)
        assert (
            compact["coverage"]["physical_training_frame_consumptions"]
            == (full["coverage"]["physical_training_frame_consumptions"])
        )
        assert (
            compact["coverage"]["loaded_unique_source_frames"]
            >= (full["coverage"]["loaded_unique_source_frames"])
        )
        assert compact["admission_event_count"] == len(
            full["admission_events"]
        )
        assert "admission_events" not in compact
        assert "source_windows" not in compact["owner"]["banks"][0]
        events = supply.audit_events_since(0)
        assert events == full["admission_events"]
        assert supply.audit_events_since(len(events)) == []
        with pytest.raises(ValueError, match="cursor"):
            supply.audit_events_since(len(events) + 1)

        def broken_coverage(**kwargs):
            raise RuntimeError("CUDA is no longer usable")

        monkeypatch.setattr(supply.motion, "coverage", broken_coverage)
        audit = supply.audit_state()
        assert audit["owner"]["banks"][0]["source_windows"]
        assert audit["admission_events"] == events
    finally:
        supply.close()
