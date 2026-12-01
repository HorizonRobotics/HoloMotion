"""Quaternion branch selection preserves rotations and differentiability."""

import pytest
import torch

from holomotion.src.env.reference_tracking.rotations import (
    mat_to_quat,
    quat_to_mat,
    so3_exp,
)


@pytest.mark.parametrize(
    "dtype,tolerance", [(torch.float32, 2e-6), (torch.float64, 1e-12)]
)
def test_all_dominant_branches_match_axis_angle_quaternions(dtype, tolerance):
    axes = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0]],
        dtype=dtype,
    )
    axes = axes / axes.norm(dim=-1, keepdim=True)
    angles = torch.tensor([0.0, 0.3, 1.9, 2.9], dtype=dtype)
    vectors = axes[:, None, :] * angles[None, :, None]
    matrix = so3_exp(vectors)
    expected = torch.cat(
        (
            torch.cos(angles / 2)[None, :, None].expand(4, -1, -1),
            axes[:, None, :] * torch.sin(angles / 2)[None, :, None],
        ),
        -1,
    )
    actual = mat_to_quat(matrix)
    torch.testing.assert_close(
        actual, expected, rtol=tolerance, atol=tolerance
    )
    torch.testing.assert_close(
        quat_to_mat(actual), matrix, rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize(
    "axis",
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0]],
)
def test_selected_branch_jacobian_matches_finite_differences(axis):
    vector = torch.tensor(axis, dtype=torch.float64)
    vector = 2.9 * vector / vector.norm()
    matrix = so3_exp(vector).detach().requires_grad_(True)
    assert torch.autograd.gradcheck(
        mat_to_quat, (matrix,), eps=1e-6, atol=1e-5, rtol=1e-3
    )
