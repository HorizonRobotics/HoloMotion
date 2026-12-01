"""Admission ownership prevents reuse until real reference readers drain."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.buffer import ReplayBuffer
from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
)
from holomotion.src.algo.supermimic.reference_banks import ReferenceBankOwner


def owner():
    mapping = torch.zeros(240, dtype=torch.long)
    mapping[120:205] = 1
    motion = SimpleNamespace(
        num_frames=240,
        num_bins=2,
        device="cpu",
        source_metadata_identity="fixture-source-v1",
        return_sampler_bins=2,
        return_sampler_frame_bin=mapping,
    )
    replay = ReplayBuffer(2, 2, "cpu")
    sampler = OfficialReturnSampler(
        ReturnSamplerConfig(horizon=2),
        2,
        240,
        2,
        1.0,
        frame_to_bin=torch.zeros(240, dtype=torch.long),
    )
    manager = ReferenceBankOwner(motion, replay, sampler, lookahead=41)
    return manager, replay, sampler, motion


def reserve(manager, second=False):
    offset = 120 if second else 0
    return manager.reserve(
        frame_start=offset,
        frame_stop=offset + 85,
        physical_frame_stop=offset + 44,
        bin_start=int(second),
        bin_stop=int(second) + 1,
        source_windows=(int(second),),
    )


def add(replay, frames):
    transition = {
        key: torch.zeros_like(value[0]) for key, value in replay.data.items()
    }
    transition["f"] = torch.tensor(frames)
    replay.add(transition)


def test_late_producer_leaves_current_admitted_data_usable():
    manager, replay, _, motion = owner()
    first = reserve(manager)
    assert manager.admit_installed(first)
    second = reserve(manager, True)
    flag = [False]
    event = SimpleNamespace(query=lambda: flag[0])
    assert not manager.admit_installed(second, producer_event=event)
    assert motion.reset_bin_mask.tolist() == [True, False]
    assert manager.current == first.generation
    assert not manager.poll_reclaim(first, torch.tensor([0, 1]))
    flag[0] = True
    assert manager.admit_installed(second, producer_event=event)
    assert motion.reset_bin_mask.tolist() == [False, True]
    assert manager.current == second.generation
    assert replay.size == 0 and not replay.break_after.any()


def test_closed_admission_then_natural_replay_and_execution_drain():
    manager, replay, sampler, motion = owner()
    first = reserve(manager)
    manager.admit_installed(first)
    sampler.value[0], sampler.count[0], sampler.effort[0] = 42.0, 7.0, 0.3
    saved = tuple(
        x.clone() for x in (sampler.value, sampler.count, sampler.effort)
    )
    add(replay, [10, 11])
    second = reserve(manager, True)
    manager.admit_installed(second)
    assert sampler.frame_to_bin[120:205].eq(1).all()
    assert not manager.poll_reclaim(first, torch.tensor([10, 11]))
    with pytest.raises(ValueError, match="overlaps"):
        reserve(manager)
    add(replay, [130, 131])
    assert not manager.poll_reclaim(first, torch.tensor([130, 131]))
    add(replay, [132, 133])
    ready = [False]
    lease = SimpleNamespace(ready=lambda: ready[0])
    assert not manager.poll_reclaim(
        first, torch.tensor([132, 133]), execution_leases=(lease,)
    )
    with pytest.raises(ValueError, match="overlaps"):
        reserve(manager)
    ready[0] = True
    assert manager.poll_reclaim(first, torch.tensor([132, 133]))
    assert replay.size == 2 and not replay.break_after.any()
    for actual, expected in zip(
        (sampler.value, sampler.count, sampler.effort), saved, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Stale"):
        manager.poll_reclaim(first, torch.tensor([132, 133]))
    replacement = reserve(manager)
    assert replacement.generation > second.generation
    assert motion.reset_bin_mask.tolist() == [False, True]
    manager.admit_installed(replacement)
    assert motion.reset_bin_mask.tolist() == [True, False]


def test_rejects_overlapping_reservations_before_producer_can_write():
    manager, _, _, _ = owner()
    reserve(manager)
    with pytest.raises(ValueError, match="overlaps"):
        reserve(manager)


def test_requires_guard_for_all_configured_forward_reads():
    manager, _, _, _ = owner()
    with pytest.raises(ValueError, match="lookahead guard"):
        manager.reserve(
            frame_start=0,
            frame_stop=84,
            physical_frame_stop=44,
            bin_start=0,
            bin_stop=1,
        )


def test_pending_return_history_keeps_retired_mapping_stable():
    manager, _, sampler, _ = owner()
    first = reserve(manager)
    manager.admit_installed(first)
    second = reserve(manager, True)
    manager.admit_installed(second)
    sampler.frames[:, 0] = 10
    sampler.pending_steps = 1
    assert not manager.poll_reclaim(first, torch.tensor([130, 131]))
    with pytest.raises(ValueError, match="overlaps"):
        reserve(manager)
    sampler.pending_steps = 0
    assert manager.poll_reclaim(first, torch.tensor([130, 131]))


def test_cache_identity_records_sources_without_payloads():
    import json

    manager, _, _, _ = owner()
    first = reserve(manager)
    manager.admit_installed(first)
    second = reserve(manager, True)
    saved = manager.state_dict()
    assert saved["source_metadata_identity"] == "fixture-source-v1"
    assert saved["current"] == first.generation
    assert saved["banks"][0]["source_windows"] == [0]
    assert saved["reservations"][0]["source_windows"] == [1]
    assert second.generation > first.generation
    json.dumps(saved)


def test_compact_owner_status_omits_large_source_lists_but_keeps_identity():
    import json

    manager, _, _, _ = owner()
    bank = manager.reserve(
        frame_start=0,
        frame_stop=85,
        physical_frame_stop=44,
        bin_start=0,
        bin_stop=1,
        source_windows=tuple(range(100000)),
    )
    manager.admit_installed(bank)
    full = manager.state_dict()
    compact = manager.state_dict(include_source_windows=False)
    assert (
        compact["source_metadata_identity"] == full["source_metadata_identity"]
    )
    assert compact["current"] == full["current"]
    assert compact["banks"][0]["source_window_count"] == 100000
    assert "source_windows" not in compact["banks"][0]
    assert len(full["banks"][0]["source_windows"]) == 100000
    assert len(json.dumps(compact)) < 1000
    assert len(json.dumps(full)) > 500000
