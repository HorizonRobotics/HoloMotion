"""Index construction must preserve native per-clip reset bins exactly."""

import torch

from holomotion.src.env.reference_tracking.compact_motion import (
    CompactMotionLib,
)


def test_chunked_indices_preserve_full_clip_and_bin_boundaries():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        lens = [44, 50, 51, 52, 1_000_003, 99]
        m = CompactMotionLib.__new__(CompactMotionLib)
        m.device = "cpu"
        m.num_frames = sum(lens)
        m._initialize_indices(lens)
        probes = torch.tensor(
            [
                0,
                43,
                44,
                93,
                94,
                144,
                145,
                196,
                197,
                999_999,
                1_000_000,
                m.num_frames - 1,
            ]
        )
        starts = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()[:-1]])
        ends = starts + torch.tensor(lens) - 1
        clip = torch.searchsorted(ends, probes)
        torch.testing.assert_close(m.clip_id[probes], clip, rtol=0, atol=0)
        bins = (torch.tensor(lens) - 2) // 50 + 1
        prefix = bins.cumsum(0) - bins
        expected = prefix[clip] + torch.minimum(
            (probes - starts[clip]) // 50, bins[clip] - 1
        )
        torch.testing.assert_close(
            m.frame_bin[probes], expected, rtol=0, atol=0
        )
        torch.testing.assert_close(m.clip_start, starts, rtol=0, atol=0)
        assert m.num_bins == int(bins.sum())
    finally:
        torch.set_num_threads(previous)
