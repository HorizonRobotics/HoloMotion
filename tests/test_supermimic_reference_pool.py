"""Compact storage preserves source identity through bank reuse."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.buffer import ReplayBuffer
from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
)
from holomotion.src.algo.supermimic.reference_banks import ReferenceBankOwner
from holomotion.src.algo.supermimic.reference_source import SourceReferenceBins
from holomotion.src.env.reference_tracking.compact_motion import (
    CompactMotionLib,
)
from holomotion.src.env.reference_tracking.reference_pool import (
    CompactReferencePool,
)
from holomotion.src.training.h5_dataloader import ClipBatch, MotionClipSample


class Kinematics:
    def forward(self, p, r, v, w, q, qd):
        return (
            p[..., None, :],
            r[..., None, :, :],
            v[..., None, :],
            w[..., None, :],
        )


def fixture(device):
    windows, clips, samples = [], {}, []
    offset = 0
    for i, length in enumerate((64, 80, 90)):
        name = f"clip_{i}"
        windows.append(
            SimpleNamespace(
                raw_motion_key=name, start=offset, length=length, shard_index=0
            )
        )
        clips[name] = dict(start=offset, length=length, motion_fps=50.0)
        t = torch.arange(length, device=device) * 0.02
        p = torch.stack((t * 0.1 + i, t * 0, t * 0 + 0.8), -1)
        quat = torch.zeros(length, 4, device=device)
        quat[:, 3] = 1.0
        q = torch.sin(t[:, None] + torch.arange(29, device=device)) * 0.01
        samples.append(
            MotionClipSample(
                name,
                name,
                i,
                dict(
                    ref_root_pos=p,
                    ref_root_rot=quat,
                    ref_dof_pos=q,
                    motion_fps=torch.full((length, 1), 50.0, device=device),
                ),
                length,
            )
        )
        offset += length
    dataset = SimpleNamespace(windows=windows, clips=clips)
    source = SourceReferenceBins(dataset)
    kin = Kinematics()
    pool = CompactReferencePool(
        source, kin, device, bank_frames=256, lookahead=41, goal_stride=5
    )
    replay = ReplayBuffer(2, 2, device)
    sampler = OfficialReturnSampler(
        ReturnSamplerConfig(horizon=2),
        source.bin_count,
        pool.num_frames,
        2,
        1.0,
        device=device,
        frame_to_bin=pool.return_sampler_frame_bin,
    )
    owner = ReferenceBankOwner(pool, replay, sampler, lookahead=41)

    def prepare(indices):
        batch = ClipBatch.collate_fn([samples[i] for i in indices])
        return source.bind_bank(
            CompactMotionLib.from_cache_batch(
                batch, dataset, kin, device, goal_stride=5
            )
        )

    return pool, owner, replay, sampler, prepare


def admit(pool, owner, slot, prepared):
    reservation = pool.reservation(owner, slot, prepared)
    installation = pool.stage(owner, reservation, prepared)
    if hasattr(installation.event, "synchronize"):
        installation.event.synchronize()  # Startup/test boundary only.
    assert pool.try_admit(owner, installation)
    return reservation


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
def test_guarded_pool_matches_dense_bank_and_preserves_global_visit_identity(
    device,
):
    pool, owner, replay, sampler, prepare = fixture(device)
    first_data = prepare([0])
    first = admit(pool, owner, 0, first_data)
    f = torch.tensor([0, 63], device=device)
    actual, start = pool.local_actor_reference(dict(f=f), 24, 4)
    expected, native_start = first_data.local_actor_reference(dict(f=f), 24, 4)
    assert start.keys() == native_start.keys()
    for key in actual:
        if isinstance(actual[key], torch.Tensor):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=0, atol=0
            )
        else:
            assert actual[key] == expected[key]
    pool.record_visits(torch.tensor([0, 1, 1], device=device))
    second = admit(pool, owner, 1, prepare([1]))
    pool.record_visits(torch.tensor([256], device=device))
    active = torch.tensor([256, 257], device=device)
    if not owner.poll_reclaim(first, active):
        torch.cuda.synchronize()
        assert owner.poll_reclaim(first, active)
    # Repeated source data in a reused physical slot must not count as new.
    reloaded = prepare([0])
    third = admit(pool, owner, 0, reloaded)
    pool.record_visits(torch.tensor([1, 5], device=device))
    result = pool.coverage(final=True)
    assert result["loaded_unique_source_clips"] == 2
    assert result["loaded_unique_source_frames"] == 144
    assert result["physical_training_frame_consumptions"] == 6
    assert result["unique_physical_training_frames_visited"] == 4
    assert result["cache_turnover"] and result["cache_admissions"] == 3
    assert third.generation > second.generation
    assert replay.size == 0 and not bool(replay.break_after.any())
    assert sampler.count.eq(0).all()
    # A stale write token is rejected before any payload copy is launched.
    saved = pool._pack[:64].clone()
    with pytest.raises(ValueError, match="reservation"):
        pool.stage(owner, first, first_data)
    torch.testing.assert_close(pool._pack[:64], saved, rtol=0, atol=0)


def test_oversized_full_clip_is_rejected_without_subdividing_it():
    pool, owner, _, _, prepare = fixture("cpu")
    with pytest.raises(ValueError, match="exceed"):
        pool.reservation(owner, 0, prepare([0, 1, 2]))


def test_duplicate_source_aliases_do_not_double_reset_sampling_mass():
    pool, owner, _, _, prepare = fixture("cpu")
    data = prepare([0, 0])
    reservation = admit(pool, owner, 0, data)
    expected = torch.tensor([True, True, False, False])
    torch.testing.assert_close(pool.unique_reset_bins[:4], expected)
    assert reservation.source_windows == (0, 0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_ready_pages_append_without_overwriting_live_payload_or_clip_metadata(
    device,
):
    pool, owner, _, _, prepare = fixture(device)

    def append(indices, f, c, b):
        prepared = prepare(indices)
        reservation = pool.page_reservation(
            owner, prepared, frame_start=f, clip_start=c, bin_start=b
        )
        transfer = pool.stage(owner, reservation, prepared)
        if hasattr(transfer.event, "synchronize"):
            transfer.event.synchronize()  # Diagnostic boundary only.
        assert pool.try_admit(owner, transfer, retain_previous=True)
        return reservation

    first = append([0], 0, 0, 0)
    frozen = pool._pack[:first.frame_stop].clone()
    ends = pool.clip_end[:1].clone()
    append([1], first.frame_stop, 1, 2)
    torch.testing.assert_close(pool._pack[:first.frame_stop], frozen)
    torch.testing.assert_close(pool.clip_end[:1], ends)
    assert bool(pool.reset_bin_mask[:4].all())
    # Disjoint frame/bin storage cannot authorize overwriting live clip ends.
    with pytest.raises(ValueError, match="overlaps"):
        pool.page_reservation(
            owner, prepare([2]), frame_start=300, clip_start=0, bin_start=4
        )
    torch.testing.assert_close(pool.clip_end[:1], ends)
    frame = torch.tensor([63], device=device)
    actual, _ = pool.local_actor_reference(dict(f=frame), 24, 4)
    expected, _ = prepare([0]).local_actor_reference(dict(f=frame), 24, 4)
    for key, value in actual.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_closed_pages_wait_for_replay_pending_returns_and_external_reads(
    device,
):
    pool, owner, replay, sampler, prepare = fixture(device)
    pages = []
    for index, f in enumerate((0, 105, 256)):
        data = prepare([index])
        token = pool.page_reservation(
            owner, data, frame_start=f, clip_start=index, bin_start=2 * index
        )
        transfer = pool.stage(owner, token, data)
        if hasattr(transfer.event, "synchronize"):
            transfer.event.synchronize()
        assert pool.try_admit(owner, transfer, retain_previous=True)
        pages.append(token)
    with pytest.raises(ValueError, match="last admitted"):
        owner.close_reset_admission(pages)
    assert bool(pool.reset_bin_mask[:6].all())
    owner.close_reset_admission(pages[:2])
    assert pool.reset_bin_mask[:6].tolist() == [False] * 4 + [True] * 2
    sampler.value.fill_(0.4)
    preserved = sampler.value.clone()
    sampler.frames[:, 0].fill_(10)
    sampler.pending_steps = 1
    active = torch.tensor([256, 257], device=device)

    def poll(**kwargs):
        result = owner.poll_reclaim_group(pages[:2], active, **kwargs)
        if not result and device.startswith("cuda"):
            torch.cuda.synchronize()  # Poll-boundary fixture, not runtime.
            result = owner.poll_reclaim_group(pages[:2], active, **kwargs)
        return result

    assert not poll()
    sampler.pending_steps = 0
    row = {key: torch.zeros_like(value[0])
           for key, value in replay.data.items()}
    row["f"].fill_(10)
    replay.add(row)
    assert not poll()
    row["f"].fill_(256)
    replay.add(row)
    replay.add(row)
    ready = [False]
    lease = SimpleNamespace(ready=lambda: ready[0])
    assert not poll(execution_leases=(lease,))
    with pytest.raises(ValueError, match="overlaps"):
        pool.page_reservation(
            owner, prepare([0]), frame_start=0, clip_start=0, bin_start=0
        )
    ready[0] = True
    assert poll(execution_leases=(lease,))
    assert replay.size == 2 and not bool(replay.break_after.any())
    torch.testing.assert_close(sampler.value, preserved, rtol=0, atol=0)
    replacement = pool.page_reservation(
        owner, prepare([0]), frame_start=0, clip_start=0, bin_start=0
    )
    assert replacement.generation > pages[-1].generation
    assert not pool.coverage(final=True)["cache_turnover"]
    transfer = pool.stage(owner, replacement, prepare([0]))
    if hasattr(transfer.event, "synchronize"):
        transfer.event.synchronize()
    assert pool.try_admit(owner, transfer, retain_previous=True)
    assert pool.coverage(final=True)["cache_storage_reuses"] == 1


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_source_neighbor_page_matches_full_dense_reference_across_clip_end(
    device,
):
    pool, owner, _, _, _ = fixture(device)
    _, _, _, _, prepare = fixture("cpu")
    source = pool.source
    page = source.bind_page(prepare([0]), prepare([1]), lookahead=41)
    token = pool.page_reservation(
        owner, page, frame_start=0, clip_start=0, bin_start=0
    )
    transfer = pool.stage(owner, token, page)
    if hasattr(transfer.event, "synchronize"):
        transfer.event.synchronize()
    assert pool.try_admit(owner, transfer, retain_previous=True)
    assert token.clip_stop == 2  # Halo clip metadata is protected too.
    frame = torch.tensor([50, 63], device=device)
    actual, _ = pool.local_actor_reference(dict(f=frame), 24, 4)
    dense = prepare([0, 1])
    expected, _ = dense.local_actor_reference(dict(f=frame.cpu()), 24, 4)
    for key, value in actual.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(
                value.cpu(), expected[key], rtol=0, atol=0
            )
    assert pool.reset_bin_mask.sum().item() == page.num_bins
    coverage = pool.coverage(final=True)
    assert coverage["loaded_unique_source_frames"] == 64 + 41
    assert coverage["source_neighbor_only_frames"] == 41
    assert coverage["unique_physical_training_frames_visited"] == 0
    # Loading the complete next clip must replace, not double-count, its halo.
    next_page = source.bind_page(prepare([1]), prepare([2]), lookahead=41)
    next_token = pool.page_reservation(
        owner, next_page, frame_start=105, clip_start=2, bin_start=2
    )
    transfer = pool.stage(owner, next_token, next_page)
    if hasattr(transfer.event, "synchronize"):
        transfer.event.synchronize()
    assert pool.try_admit(owner, transfer, retain_previous=True)
    coverage = pool.coverage(final=True)
    assert coverage["loaded_unique_source_frames"] == 64 + 80 + 41
    assert coverage["source_neighbor_only_frames"] == 41
    with pytest.raises(ValueError, match="overlaps"):
        pool.page_reservation(
            owner, prepare([2]), frame_start=300, clip_start=1, bin_start=4
        )


def test_page_rejects_wrong_or_incomplete_source_neighbors():
    pool, _, _, _, prepare = fixture("cpu")
    with pytest.raises(ValueError, match="canonical source order"):
        pool.source.bind_page(prepare([0]), prepare([2]), lookahead=41)
    with pytest.raises(ValueError, match="ready source neighbors"):
        pool.source.bind_page(prepare([0]), None, lookahead=41)
    with pytest.raises(ValueError, match="cover page lookahead"):
        pool.source.bind_page(prepare([0]), prepare([1]), lookahead=200)
    with pytest.raises(ValueError, match="no following neighbor"):
        pool.source.bind_page(prepare([2]), prepare([1]), lookahead=41)
    assert pool.source.bind_page(
        prepare([2]), None, lookahead=41
    ).neighbor_halo is None


def test_neighbor_halo_crosses_multiple_clips_and_pads_only_at_corpus_end():
    old_pool, _, _, _, prepare = fixture("cpu")
    source, kin = old_pool.source, Kinematics()
    pool = CompactReferencePool(
        source, kin, "cpu", bank_frames=512, lookahead=200, goal_stride=5
    )
    replay = ReplayBuffer(2, 2, "cpu")
    sampler = OfficialReturnSampler(
        ReturnSamplerConfig(), source.bin_count, pool.num_frames, 2, 1.0,
        frame_to_bin=pool.return_sampler_frame_bin,
    )
    owner = ReferenceBankOwner(pool, replay, sampler, lookahead=200)
    page = source.bind_page(prepare([0]), prepare([1, 2]), lookahead=200)
    token = pool.page_reservation(
        owner, page, frame_start=0, clip_start=0, bin_start=0
    )
    transfer = pool.stage(owner, token, page)
    assert pool.try_admit(owner, transfer)
    actual, _ = pool.local_actor_reference(dict(f=torch.tensor([63])), 180, 4)
    expected, _ = prepare([0, 1, 2]).local_actor_reference(
        dict(f=torch.tensor([63])), 180, 4
    )
    for key, value in actual.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    assert pool.coverage(final=True)["loaded_unique_source_frames"] == 234


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_captured_reference_reads_see_new_data_at_identical_addresses():
    pool, owner, _, _, prepare = fixture("cuda:0")
    first = admit(pool, owner, 0, prepare([0]))
    frame = torch.tensor([63], device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        position = pool.root_p[frame].clone()
        next_frame = torch.minimum(
            frame + 1, pool.clip_end[pool.clip_id[frame]]
        )
    pointers = tuple(
        getattr(pool, key).data_ptr()
        for key in ("_pack", "clip_start", "clip_end", "clip_id", "frame_bin")
    )
    admit(pool, owner, 1, prepare([1]))
    active = torch.tensor([256, 257], device="cuda")
    if not owner.poll_reclaim(first, active):
        torch.cuda.synchronize()
        assert owner.poll_reclaim(first, active)
    admit(pool, owner, 0, prepare([2]))
    graph.replay()
    torch.cuda.synchronize()
    assert (
        tuple(
            getattr(pool, key).data_ptr()
            for key in (
                "_pack",
                "clip_start",
                "clip_end",
                "clip_id",
                "frame_bin",
            )
        )
        == pointers
    )
    assert int(next_frame[0]) == 64
    torch.testing.assert_close(position, pool.root_p[frame], rtol=0, atol=0)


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
def test_source_bitmap_handles_sign_bit_and_duplicate_consumption(device):
    pool, owner, _, _, prepare = fixture(device)
    admit(pool, owner, 0, prepare([0]))
    pool.record_visits(torch.tensor([31, 31, 63, 63], device=device))
    coverage = pool.coverage(final=True)
    assert coverage["unique_physical_training_frames_visited"] == 2
    assert coverage["physical_training_frame_consumptions"] == 4
