"""Numerical and call-contract checks for shared tensor math."""

import pytest
import torch

from holomotion.src.core.math import tensor_math as math


def rotation_polynomial(q, v):
    """Independent matrix oracle, including the legacy non-unit extension."""
    w, x, y, z = q.unbind(-1)
    row0 = torch.stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1
    )
    row1 = torch.stack(
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1
    )
    row2 = torch.stack(
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1
    )
    matrix = torch.stack((row0, row1, row2), -2)
    return torch.matmul(matrix, v.unsqueeze(-1)).squeeze(-1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0, 1.0001, 2.0])
@pytest.mark.parametrize("inverse", [False, True])
def test_rotation_preserves_nonunit_values_and_input_gradients(
    dtype, scale, inverse
):
    original = torch.tensor([[0.8, 0.6, 0.0, 0.0]], dtype=dtype) * scale
    vectors = torch.tensor([[1.0, 2.0, 3.0]], dtype=dtype)
    actual_q = original.clone().requires_grad_()
    expected_q = original.clone().requires_grad_()
    actual_v = vectors.clone().requires_grad_()
    expected_v = vectors.clone().requires_grad_()
    operation = math.quat_apply_inverse if inverse else math.quat_apply
    actual = operation(quat=actual_q, vec=actual_v)
    signs = expected_q.new_tensor([1.0, -1.0, -1.0, -1.0])
    oracle_q = expected_q * signs if inverse else expected_q
    expected = rotation_polynomial(oracle_q, expected_v)
    torch.testing.assert_close(actual, expected)
    actual_gradients = torch.autograd.grad(actual.sum(), (actual_q, actual_v))
    expected_gradients = torch.autograd.grad(
        expected.sum(), (expected_q, expected_v)
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize(
    "layout", ["single", "broadcast", "flattened", "strided"]
)
def test_rotation_retains_vector_shape_and_flattened_broadcast(
    inverse, layout
):
    q = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
    v = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    if layout == "single":
        v = v[0]
    elif layout == "flattened":
        q = q.repeat(4, 1).reshape(2, 2, 4)
    elif layout == "strided":
        q = q.repeat(4, 1)
        v = torch.arange(24, dtype=torch.float64).reshape(4, 6)[:, ::2]
    operation = math.quat_apply_inverse if inverse else math.quat_apply
    actual = operation(quat=q, vec=v)
    expected_q = q.reshape(-1, 4)
    if inverse:
        expected_q = expected_q * q.new_tensor([1.0, -1.0, -1.0, -1.0])
    expected = rotation_polynomial(expected_q, v.reshape(-1, 3)).reshape_as(v)
    assert actual.shape == v.shape
    torch.testing.assert_close(actual, expected)


def test_legacy_keyword_arguments_remain_callable():
    q = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
    t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    conjugate = math.quat_conjugate(a=q)
    torch.testing.assert_close(math.quat_inv(q=q), conjugate)
    torch.testing.assert_close(
        math.quat_mul(q1=q, q2=conjugate), q.new_tensor([1.0, 0.0, 0.0, 0.0])
    )
    torch.testing.assert_close(math.xyzw_to_wxyz(q=math.wxyz_to_xyzw(q=q)), q)
    torch.testing.assert_close(math.quat_normalize_wxyz(q_wxyz=q), q)
    matrix = math.matrix_from_quat(q)
    restored = math.quat_from_matrix(mat=matrix)
    torch.testing.assert_close(math.matrix_from_quat(restored), matrix)
    a, b = math.subtract_frame_transforms(t01=t, q01=q, t02=2 * t, q02=q)
    torch.testing.assert_close(a, math.quat_apply(quat=conjugate, vec=t))
    torch.testing.assert_close(b, q.new_tensor([1.0, 0.0, 0.0, 0.0]))
    a, b = math.subtract_frame_transforms(t01=t, q01=q)
    torch.testing.assert_close(a, math.quat_apply(quat=conjugate, vec=-t))
    torch.testing.assert_close(b, conjugate)
    x = torch.arange(6, dtype=torch.float64).reshape(1, 3, 2)
    torch.testing.assert_close(
        math.grad_t(x=x, dt=0.5), torch.full_like(x, 4.0)
    )


@pytest.mark.parametrize(
    "name",
    [
        "quat_apply",
        "quat_apply_inverse",
        "quat_mul",
        "quat_conjugate",
        "quat_inv",
        "quat_from_matrix",
    ],
)
def test_established_scripted_math_functions_remain_scriptable(name):
    scripted = torch.jit.script(getattr(math, name))
    q = torch.tensor([[0.8, 0.6, 0.0, 0.0]], dtype=torch.float64)
    if name in ("quat_apply", "quat_apply_inverse"):
        inputs = (q, torch.ones(1, 3, dtype=torch.float64))
    elif name == "quat_mul":
        inputs = (q, q)
    elif name == "quat_from_matrix":
        inputs = (math.matrix_from_quat(q),)
    else:
        inputs = (q,)
    torch.testing.assert_close(scripted(*inputs), getattr(math, name)(*inputs))


@pytest.mark.parametrize(
    ("angle_shape", "expected_shape"),
    [
        ((), (1, 1, 2, 3, 3)),
        ((2,), (1, 1, 2, 3, 3)),
        ((4, 2), (1, 4, 2, 3, 3)),
        ((3, 4, 2), (3, 4, 2, 3, 3)),
    ],
)
def test_joint_rotation_matrices_keep_legacy_leading_axes(
    angle_shape, expected_shape
):
    angles = torch.full(
        angle_shape, 0.4, dtype=torch.float64, requires_grad=True
    )
    axes = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64
    )
    result = math.axis_angle_to_matrix(angles=angles, axes=axes)
    assert result.shape == expected_shape
    torch.testing.assert_close(
        result.transpose(-1, -2) @ result,
        torch.eye(3, dtype=result.dtype).expand_as(result),
    )
    gradient = torch.autograd.grad(result.sum(), angles)[0]
    assert gradient.isfinite().all()
