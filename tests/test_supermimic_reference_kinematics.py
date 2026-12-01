"""Constant-reference FK preserves state arithmetic and captured frame updates."""

from contextlib import contextmanager

import mujoco
import pytest
import torch

from holomotion.src.env.reference_tracking.kinematics import G1Kinematics
from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES


@contextmanager
def training_precision():
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


def kinematics(device):
    # An asset-free chain exercises all signed coordinate axes, a generic
    # diagonal axis, identity/nonidentity rotations, and zero/nonzero offsets.
    axes = ("1 0 0", "0 -1 0", "0 0 1", "1 1 0")
    inertia = '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
    bodies = ['<body name="base"><freejoint/>', inertia]
    for i, name in enumerate(G1_JOINT_NAMES):
        position = "0 0 0" if i % 3 == 0 else "0.03 -0.02 0.1"
        quaternion = "1 0 0 0" if i % 2 else "0.98 0 0.2 0"
        bodies.extend(
            (
                f'<body name="link_{i}" pos="{position}" quat="{quaternion}">',
                f'<joint name="{name}" axis="{axes[i % 4]}"/>',
                inertia,
            )
        )
    xml = (
        "<mujoco><worldbody>"
        + "".join(bodies)
        + "</body>" * 30
        + "</worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    return G1Kinematics(
        device, model, tracked=["base", *[f"link_{i}" for i in range(29)]]
    )


def state(count, device):
    generator = torch.Generator(device=device).manual_seed(91)
    return tuple(
        torch.randn((count,) + shape, generator=generator, device=device)
        for shape in ((3,), (3, 3), (3,), (3,), (29,), (29,))
    )


devices = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA required"
        ),
    ),
]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("count", [1, 5, 115, 4096])
def test_reference_full_and_position_only_preserve_values(device, count):
    kin = kinematics(device)
    inputs = state(count, device)
    inputs[4][0, :6] = torch.tensor(
        [0.0, -0.0, 1e-8, -1e-8, torch.pi, -torch.pi], device=device
    )
    with training_precision():
        expected = kin.forward(*inputs)
        actual = kin.reference_forward(*inputs)
        for before, after in zip(expected, actual, strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        torch.testing.assert_close(
            expected[0],
            kin.reference_forward(*inputs, positions_only=True),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("device", devices)
def test_gradient_inputs_keep_original_forward_graph(device):
    kin = kinematics(device)
    inputs = tuple(value.requires_grad_() for value in state(5, device))
    with training_precision():
        expected = kin.forward(*inputs)
        actual = kin.reference_forward(*inputs)
        coefficients = [torch.randn_like(value) for value in expected]
        before = torch.autograd.grad(
            sum((a * b).sum() for a, b in zip(expected, coefficients)), inputs
        )
        after = torch.autograd.grad(
            sum((a * b).sum() for a, b in zip(actual, coefficients)), inputs
        )
        for a, b in zip(before, after, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_reference_graph_replays_changed_inputs():
    kin = kinematics("cuda")
    inputs = state(4096, "cuda")
    with training_precision():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                kin.reference_forward(*inputs)
                kin.reference_forward(*inputs, positions_only=True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = kin.reference_forward(*inputs)
            positions = kin.reference_forward(*inputs, positions_only=True)
        for offset in (0.01, -0.2, 0.4):
            inputs[0].add_(offset)
            inputs[4].add_(offset)
            graph.replay()
            expected = kin.forward(*inputs)
            for a, b in zip(expected, output, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(expected[0], positions, rtol=0, atol=0)
