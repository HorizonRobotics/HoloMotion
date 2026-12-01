import mujoco
import pytest
import torch

from holomotion.src.env.reference_tracking.kinematics import G1Kinematics
from holomotion.src.env.reference_tracking.reset_ground_guard import (
    ResetGroundGuard,
)
from holomotion.src.env.reference_tracking.rotations import quat_to_mat


def model_and_kin():
    # Minimal robot with a free root and four supported analytic geometries.
    xml = """
<mujoco>
<worldbody>
<geom name="floor" type="plane" size="10 10 .1"/>
<body name="pelvis" pos="0 0 1">
<freejoint/>
<geom type="sphere" size=".15"/>
<body name="hinge_link" pos=".1 0 .1">
<joint name="left_hip_pitch_joint" axis="0 1 0" range="-30 30"/>
<geom type="box" size=".1 .1 .2"/>
<geom type="capsule" size=".04 .2" pos=".2 0 0"/>
<geom type="cylinder" size=".07 .1" pos="-.2 0 0"/>
</body>
</body>
</worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    return model, G1Kinematics("cpu", model, tracked=["pelvis", "hinge_link"])


def state(z=1.0, angle=0.0):
    return (
        torch.tensor([[0.0, 0.0, z]]),
        quat_to_mat(torch.tensor([[1.0, 0.0, 0.0, 0.0]])),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.tensor([[angle] + [0.0] * 28]),
        torch.zeros(1, 29),
    )


@pytest.mark.parametrize("angle", [-0.4, 0.0, 0.4])
def test_support_matches_mujoco_plane_contact(angle):
    m, k = model_and_kin()
    guard = ResetGroundGuard(m, k)
    s = state(0.01, angle)
    d = mujoco.MjData(m)
    d.qpos[:3] = s[0][0]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:] = angle
    mujoco.mj_forward(m, d)
    cpu = min(
        float(c.dist)
        for c in d.contact
        if c.geom1 == m.geom("floor").id or c.geom2 == m.geom("floor").id
    )
    assert float(guard.minimum_distance(s)) == pytest.approx(cpu, abs=2e-6)


def test_shallow_projection_is_bounded_and_deep_state_is_rejected():
    m, k = model_and_kin()
    g = ResetGroundGuard(m, k)
    s = state(0.14)
    before = tuple(x.clone() for x in s)
    assert not g.apply(s, torch.tensor([7])).any()
    assert float(g.minimum_distance(s)) >= 0.00099
    assert 0 < float(s[0][0, 2] - before[0][0, 2]) <= 0.021
    for a, b in zip(s[1:], before[1:], strict=True):
        assert torch.equal(a, b)
    deep = state(0.01)
    saved = tuple(x.clone() for x in deep)
    assert g.apply(deep, torch.tensor([8])).all()
    for a, b in zip(deep, saved, strict=True):
        assert torch.equal(a, b)
    assert g.summary()["rejected_fraction"] == 0.5


def test_finite_above_ground_state_is_unchanged_and_nonfinite_rejected():
    m, k = model_and_kin()
    g = ResetGroundGuard(m, k)
    s = state(1.0)
    saved = tuple(x.clone() for x in s)
    assert not g.apply(s, torch.tensor([0])).any()
    for a, b in zip(s, saved, strict=True):
        assert torch.equal(a, b)
    s[5][0, 0] = float("nan")
    assert g.apply(s, torch.tensor([1])).all()
