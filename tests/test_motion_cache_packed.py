"""Frame budgets preserve complete source coverage without length padding."""

import time
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.training.h5_dataloader import (
    ClipBatch,
    MotionClipBatchCache,
    MotionClipSample,
    _FrameBudgetBatchSampler,
)


class Dataset:
    max_frame_length = 2998

    def __init__(self):
        self.windows = [
            SimpleNamespace(length=n) for n in (44, 50, 2998, 71, 44, 80)
        ]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        n = self.windows[index].length
        t = torch.arange(n, dtype=torch.float32)[:, None] + index * 10000
        return MotionClipSample(
            str(index), str(index), index, {"ref_dof_pos": t}, n
        )

    def set_progress_counter(self, counter):
        pass

    def close(self):
        pass


def test_budget_preserves_order_all_clips_and_first_singleton():
    dataset = Dataset()
    order = [4, 1, 2, 0, 3, 5, 2]
    batches = list(_FrameBudgetBatchSampler(
        order, dataset.windows, 3100, 4, 1
    ))
    assert batches[0] == [4]
    assert [i for batch in batches for i in batch] == order
    for batch in batches:
        assert len(batch) <= 4
        assert sum(dataset.windows[i].length for i in batch) <= 3100
    with pytest.raises(ValueError, match="every complete"):
        _FrameBudgetBatchSampler(order, dataset.windows, 100, 4, 1)


def test_packed_payload_has_no_padding_and_gathers_match_dense():
    dataset = Dataset()
    samples = [dataset[i] for i in range(len(dataset))]
    packed = ClipBatch.collate_packed(samples)
    dense = ClipBatch.collate_fn(samples)
    expected_frames = sum(s.length for s in samples)
    assert packed.tensors["ref_dof_pos"].shape == (expected_frames, 1)
    assert expected_frames < dense.tensors["ref_dof_pos"].numel() / 5
    clips = torch.tensor([0, 1, 2, 3, 4, 5])[:, None]
    frames = torch.tensor([[0, 1, 43]])
    torch.testing.assert_close(
        packed.gather("ref_dof_pos", clips, frames),
        dense.gather("ref_dof_pos", clips, frames), rtol=0, atol=0
    )


@pytest.mark.parametrize("workers", [0, 1])
def test_real_cache_packed_cpu_refill_and_offset_gathers(workers):
    dataset = Dataset()
    cache = MotionClipBatchCache(
        dataset, batch_size=6, asynchronous_refill=True,
        initial_batch_size=1, packed_batches=True, frame_budget=3100,
        num_workers=workers, pin_memory=False, persistent_workers=workers > 0,
    )
    try:
        assert cache.clip_count == 1
        for _ in range(3):
            deadline = time.monotonic() + 20
            while not cache.try_advance():
                assert time.monotonic() < deadline
                time.sleep(0.002)
            batch = cache.current_batch
            assert int(batch.lengths.sum()) <= 3100
            assert batch.tensors["ref_dof_pos"].shape[0] == int(
                batch.lengths.sum()
            )
            clips = torch.arange(cache.clip_count)
            ends = batch.lengths - 1
            values, valid = cache.gather_tensor_offsets(
                "ref_dof_pos", clip_indices=clips,
                frame_indices=ends, frame_offsets=[-1, 0, 1]
            )
            expected = ends + batch.window_indices * 10000
            torch.testing.assert_close(values[:, 1, 0], expected.float())
            torch.testing.assert_close(values[:, 2, 0], expected.float())
            assert valid[:, :2].all() and not valid[:, 2].any()
            continuous = cache.gather_tensor(
                "ref_dof_pos", clip_indices=clips, frame_indices=ends,
                n_future_frames=1,
            )
            torch.testing.assert_close(
                continuous[..., 0], expected[:, None].expand(-1, 2).float()
            )
    finally:
        cache.close()
