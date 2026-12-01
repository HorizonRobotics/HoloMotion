"""Native envelope parity at knees, free speed and both directions."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from holomotion.src.env.reference_tracking.unitree import (
    UnitreeTorque,
    joint_parameters,
)


def native_envelope():
    path = (
        Path(__file__).resolve().parents[1]
        / "holomotion/src/env/isaaclab_components/unitree_actuators.py"
    )
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "UnitreeActuator"
    )
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_clip_effort", "_compute_effort_limit")
    ]
    scope = {"torch": torch}
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(
                    body=[
                        ast.ClassDef(
                            name="Envelope",
                            bases=[],
                            keywords=[],
                            body=methods,
                            decorator_list=[],
                        )
                    ],
                    type_ignores=[],
                )
            ),
            str(path),
            "exec",
        ),
        scope,
    )
    return scope["Envelope"]()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_kernel_matches_native_envelope_and_postclip_friction(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA")
    wp.init()
    p = {
        k: torch.tensor(v, device=device)
        for k, v in joint_parameters().items()
    }
    n = 96
    generator = torch.Generator(device=device).manual_seed(41)
    q = torch.randn(n, 36, generator=generator, device=device)
    v = torch.randn(n, 35, generator=generator, device=device) * 35
    t = torch.randn(n, 29, generator=generator, device=device) * 5
    # Include zero, both knees, no-load velocity and overspeed.
    for i, value in enumerate((0.0, 0.999, 1.0, 1.001)):
        v[i, 6:] = p["X1"] * value
        v[i + 4, 6:] = -p["X1"] * value
        v[i + 8, 6:] = p["X2"] * value
        v[i + 12, 6:] = -p["X2"] * value
    effort = p["stiffness"] * (t - q[:, 7:]) - p["damping"] * v[:, 6:]
    obj = native_envelope()
    obj._joint_vel = v[:, 6:]
    for field, key in (
        ("_effort_y1", "Y1"),
        ("_effort_y2", "Y2"),
        ("_velocity_x1", "X1"),
        ("_velocity_x2", "X2"),
    ):
        setattr(obj, field, p[key])
    expected = (
        obj._clip_effort(effort)
        - p["Fs"] * torch.tanh(v[:, 6:] / p["Va"])
        - p["Fd"] * v[:, 6:]
    )
    actual = torch.zeros_like(t)
    data = SimpleNamespace(
        qpos=wp.from_torch(q),
        qvel=wp.from_torch(v),
        ctrl=wp.from_torch(actual),
    )
    controller = UnitreeTorque(device)
    stream = (
        wp.stream_from_torch(torch.cuda.current_stream())
        if device.startswith("cuda")
        else None
    )
    with wp.ScopedStream(stream) if stream else wp.ScopedDevice("cpu"):
        controller.update(data, t)
    wp.synchronize()
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=3e-5)
    assert torch.isfinite(actual).all()
    # Braking torque can exceed nominal fixed effort for small shoulder motors.
    assert p["Y2"][15] > p["Y1"][15]
