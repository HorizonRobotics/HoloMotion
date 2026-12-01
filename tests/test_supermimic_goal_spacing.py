"""Reference timestamps stay inside clips and preserve the nearest target."""

import pytest
import torch

from holomotion.src.env.reference_tracking.motion import MotionLib


def motion(stride):
    result = MotionLib.__new__(MotionLib)
    result.goal_stride = stride
    result.clip_id = torch.tensor([0] * 7 + [1] * 6)
    result.clip_end = torch.tensor([6, 12])
    result.root_p = torch.zeros(13, 3)
    result.root_p[:, 0] = torch.arange(13)
    result.root_R = torch.eye(3).repeat(13, 1, 1)
    result.root_v_local = torch.zeros(13, 3)
    result.root_w_local = torch.zeros(13, 3)
    result.q = torch.zeros(13, 29)
    result.qd = torch.zeros(13, 29)
    return result


@pytest.mark.parametrize("stride", [1, 2, 4, 5])
def test_goal_spacing_keeps_width_nearest_target_and_clip_bounds(stride):
    library = motion(stride)
    current = torch.tensor([0, 5, 7, 11])
    frames = library.future_frames(current, 3)
    assert torch.equal(frames[:, 0], current + 1)
    assert (library.clip_id[frames] == library.clip_id[current, None]).all()
    features = library.goal(current, 3).reshape(4, 3, 73)
    assert features.shape == (4, 3, 73)
    assert torch.equal(features[:, :, 0], (frames - current[:, None]).float())
    if stride == 2:
        assert frames.tolist() == [
            [1, 3, 5],
            [6, 6, 6],
            [8, 10, 12],
            [12, 12, 12],
        ]


def test_stride_five_uses_goal_offsets_one_six_eleven_sixteen():
    library = MotionLib.__new__(MotionLib)
    library.goal_stride = 5
    library.clip_id = torch.zeros(25, dtype=torch.long)
    library.clip_end = torch.tensor([24])
    frames = library.future_frames(torch.tensor([0]), 4)
    assert frames.tolist() == [[1, 6, 11, 16]]


def test_stride_one_is_exact_original_reference_sequence():
    library = motion(1)
    current = torch.arange(13)
    expected = torch.minimum(
        current[:, None] + torch.arange(1, 11),
        library.clip_end[library.clip_id[current], None],
    )
    assert torch.equal(library.future_frames(current, 10), expected)
