"""Global return history survives resident-bank reordering and reloads."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
)
from holomotion.src.algo.supermimic.reference_source import SourceReferenceBins


def source():
    lengths = (52, 101, 51)
    windows = [
        SimpleNamespace(
            raw_motion_key=f"clip_{i}", length=n, start=i * 1000, shard_index=i
        )
        for i, n in enumerate(lengths)
    ]
    return SimpleNamespace(
        windows=windows,
        clips={
            w.raw_motion_key: dict(
                start=w.start, length=w.length, motion_fps=50.0
            )
            for w in windows
        },
    )


def bank(dataset, indices):
    lengths = [dataset.windows[i].length for i in indices]
    frames, offset = [], 0
    for n in lengths:
        count = (n - 2) // 50 + 1
        frames.append((torch.arange(n) // 50).clamp(max=count - 1) + offset)
        offset += count
    return SimpleNamespace(
        source_window_indices=tuple(indices),
        clip_len=torch.tensor(lengths),
        num_bins=offset,
        frame_bin=torch.cat(frames),
        device="cpu",
        names=[dataset.windows[i].raw_motion_key for i in indices],
    )


def record(sampler, frame):
    flag = torch.zeros(1, dtype=torch.bool)
    sampler.record(
        torch.tensor([frame]), torch.tensor([0.1]), flag, flag, flag
    )


def install_mapping(sampler, resident):
    sampler.frame_to_bin.zero_()
    sampler.frame_to_bin[: len(resident.return_sampler_frame_bin)].copy_(
        resident.return_sampler_frame_bin
    )


def test_global_bins_preserve_native_per_clip_boundaries():
    dataset = source()
    index = SourceReferenceBins(dataset)
    assert index.prefix.tolist() == [0, 2, 4, 5]
    assert index.frame_prefix.tolist() == [0, 52, 153, 204]
    resident = index.bind_bank(bank(dataset, [2, 0]))
    assert resident.bin_global.tolist() == [4, 0, 1]
    assert resident.source_frame_start.tolist() == [153, 0]
    assert resident.return_sampler_frame_bin[0] == 4
    assert resident.return_sampler_frame_bin[50] == 4
    assert resident.return_sampler_frame_bin[51] == 0
    assert resident.return_sampler_frame_bin[-1] == 1
    assert resident.return_sampler_bins == 5
    assert index.summary()["persistent_sampler_tensor_bytes"] == 100
    assert index.summary()["metadata_prefix_bytes"] == 64


def test_source_bins_use_normalized_manifest_weights(tmp_path):
    dataset = source()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "async_dataset_groups": [
            {"name": window.raw_motion_key, "clip_prefix": window.raw_motion_key,
             "reset_weight": weight}
            for window, weight in zip(dataset.windows, (1, 2, 1), strict=True)
        ],
    }))
    dataset._manifest_paths = [manifest]
    index = SourceReferenceBins(dataset)
    assert [group["reset_probability"] for group in index.dataset_groups] == [0.25, 0.5, 0.25]


def test_source_pickle_keeps_exact_mapping_without_numpy_private_modules():
    original = SourceReferenceBins(source())
    payload = pickle.dumps(original, protocol=pickle.HIGHEST_PROTOCOL)
    # Workers may import another supported NumPy major than the bootstrap.
    # Unpickling must not need either version's private array module path.
    assert b"numpy" not in payload
    restored = pickle.loads(payload)
    assert restored.summary() == original.summary()
    for name in ("prefix", "frame_prefix"):
        actual, expected = getattr(restored, name), getattr(original, name)
        np.testing.assert_array_equal(actual, expected, strict=True)
        assert actual.flags.owndata and actual.flags.writeable
        assert not np.shares_memory(actual, expected)
    for indices in ((2, 0), (1, 2, 1)):
        expected = original.bind_bank(bank(original.dataset, indices))
        actual = restored.bind_bank(bank(restored.dataset, indices))
        for name in ("bin_global", "return_sampler_frame_bin",
                     "source_frame_start", "unique_reset_bins"):
            torch.testing.assert_close(getattr(actual, name),
                                       getattr(expected, name), rtol=0, atol=0)


def test_return_history_survives_replacement_and_reloading_same_source():
    dataset = source()
    index = SourceReferenceBins(dataset)
    first = index.bind_bank(bank(dataset, [0]))
    second = index.bind_bank(bank(dataset, [1]))
    sampler = OfficialReturnSampler(
        ReturnSamplerConfig(horizon=1),
        5,
        101,
        1,
        1.0,
        frame_to_bin=torch.zeros(101, dtype=torch.long),
    )
    install_mapping(sampler, first)
    record(sampler, 50)
    saved_value, saved_count, saved_effort = (
        x.clone()
        for x in (sampler.value[:2], sampler.count[:2], sampler.effort[:2])
    )
    assert sampler.count.tolist() == [0, 1, 0, 0, 0]
    install_mapping(sampler, second)
    record(sampler, 50)
    assert sampler.count.tolist() == [0, 1, 0, 1, 0]
    torch.testing.assert_close(sampler.value[:2], saved_value, rtol=0, atol=0)
    torch.testing.assert_close(sampler.count[:2], saved_count, rtol=0, atol=0)
    assert torch.all(sampler.effort[:2] >= saved_effort)
    before = sampler.state_dict()
    reloaded = index.bind_bank(bank(dataset, [0]))
    install_mapping(sampler, reloaded)
    # No sampler reconstruction or lossy reconstruction of keep statistics.
    torch.testing.assert_close(sampler.value, before["value"], rtol=0, atol=0)
    torch.testing.assert_close(sampler.count, before["count"], rtol=0, atol=0)
    torch.testing.assert_close(
        sampler.effort, before["effort"], rtol=0, atol=0
    )
    assert reloaded.bin_global.tolist() == first.bin_global.tolist()


def test_duplicate_resident_aliases_share_one_global_history():
    dataset = source()
    index = SourceReferenceBins(dataset)
    resident = index.bind_bank(bank(dataset, [0, 0]))
    assert resident.bin_global.tolist() == [0, 1, 0, 1]
    assert torch.equal(
        resident.return_sampler_frame_bin[:52],
        resident.return_sampler_frame_bin[52:],
    )


def test_metadata_identity_is_stable_and_detects_reordered_source():
    dataset = source()
    original = SourceReferenceBins(dataset)
    assert SourceReferenceBins(source()).identity == original.identity
    dataset.windows.reverse()
    assert SourceReferenceBins(dataset).identity != original.identity


def test_rejects_source_windows_that_truncate_a_clip():
    dataset = source()
    dataset.windows[0].length -= 1
    with pytest.raises(ValueError, match="full eligible"):
        SourceReferenceBins(dataset)


def test_rejects_bank_identity_changes_even_with_equal_lengths():
    dataset = source()
    index = SourceReferenceBins(dataset)
    resident = bank(dataset, [0])
    resident.names[0] = "another_source"
    with pytest.raises(ValueError, match="identity"):
        index.bind_bank(resident)


def test_native_backend_projects_global_weights_into_ready_resident_bins():
    pytest.importorskip("mujoco_warp")
    from holomotion.src.env.reference_tracking.warp_backend import (
        WarpTrackingBackend,
    )

    dataset = source()
    index = SourceReferenceBins(dataset)
    resident = index.bind_bank(bank(dataset, [1]))
    resident.bin_start = torch.tensor([0, 50])
    resident.bin_clip = torch.zeros(2, dtype=torch.long)
    resident.clip_end = torch.tensor([100])
    resident.reset_bin_mask = torch.ones(2, dtype=torch.bool)
    # Global bins 0 and 4 have high mass but are absent from the current bank.
    weights = torch.tensor([0.4, 0.1, 0.01, 0.09, 0.4])
    original = weights.clone()
    env = SimpleNamespace(
        motion=resident,
        device="cpu",
        reset_sampler=SimpleNamespace(weights=weights, cfg=SimpleNamespace(mixture="global")),
    )
    _, bins = WarpTrackingBackend.sample_frames(env, 4096)
    assert int((bins == 1).sum()) > 3000
    torch.testing.assert_close(weights, original, rtol=0, atol=0)
    resident.reset_bin_mask[1] = False
    _, bins = WarpTrackingBackend.sample_frames(env, 100)
    assert torch.all(bins == 0)


def test_source_rate_mismatch_fails_before_history_can_be_shared():
    dataset = source()
    dataset.clips["clip_0"]["motion_fps"] = 60.0
    with pytest.raises(ValueError, match="50-Hz"):
        SourceReferenceBins(dataset)


def test_sampled_coverage_counts_frames_instead_of_whole_clips():
    from holomotion.src.algo.supermimic.reference_source import sampled_coverage_from_bitmap
    frames = np.array([0, 44, 115], dtype=np.int64)
    bins = np.array([0, 1, 3], dtype=np.int64)
    words = np.zeros(4, dtype=np.uint32)
    for frame in (0, 31, 43, 44, 94, 114):
        words[frame // 32] |= np.uint32(1 << (frame % 32))
    result = sampled_coverage_from_bitmap(words.view(np.int32), frames, bins)
    assert result['sampled_unique_source_frames'] == 6
    assert result['sampled_unique_source_clips'] == 2
    assert result['sampled_unique_source_bins'] == 3
    assert result['sampled_frame_fraction'] == 6 / 115
    # Re-observing/evicting a physical slot cannot inflate a persistent bitmap.
    assert sampled_coverage_from_bitmap(words.copy(), frames, bins) == result
