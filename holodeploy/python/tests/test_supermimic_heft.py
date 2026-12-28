"""Check pinned training observations, including clamped end frames."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

DEPLOY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEPLOY_ROOT / "scripts"))
source = os.environ.get("SUPERMIMIC_TRAINING_SOURCE")
if source:
    sys.path.insert(0, source)
from supermimic_heft import HeftDeploymentPolicy, pack_reference  # noqa: E402

training = pytest.importorskip(
    "holomotion.src.env.reference_tracking.representation_observation",
    reason="set SUPERMIMIC_TRAINING_SOURCE to the pinned training source",
)
from holomotion.src.env.reference_tracking.rotations import quat_to_mat  # noqa: E402


def test_heft_observation_matches_training():
    torch.manual_seed(11)
    n = 9
    qref = torch.randn(n, 29)
    p = torch.randn(n, 3)
    quat = torch.randn(n, 4)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    rot = quat_to_mat(quat)
    frames = torch.tensor([0, 3, 7, 8])
    batch = len(frames)
    rq = torch.randn(batch, 4)
    rq = rq / rq.norm(dim=-1, keepdim=True)
    robot_r = quat_to_mat(rq)
    robot_q = torch.randn(batch, 29)
    vel = torch.randn(batch, 29)
    omega_body = torch.randn(batch, 3)
    omega_world = (robot_r @ omega_body[..., None]).squeeze(-1)
    previous = torch.randn(batch, 29)
    default = torch.randn(29)
    motion = SimpleNamespace(
        root_p=p,
        root_R=rot,
        q=qref,
        root_v=torch.zeros(n, 3),
        root_v_local=torch.zeros(n, 3),
        root_w_local=torch.zeros(n, 3),
        clip_start=torch.tensor([0]),
        clip_end=torch.tensor([n - 1]),
        clip_id=torch.zeros(n, dtype=torch.long),
        goal_stride=1,
    )
    motion.future_frames = lambda f, k: (
        f[:, None] + torch.arange(1, k + 1)
    ).clamp(max=n - 1)
    state = (
        torch.zeros(batch, 3),
        robot_r,
        torch.zeros(batch, 3),
        omega_world,
        robot_q,
        vel,
    )
    expected = training.observation(
        state, previous, frames, motion, default, "heft_style", 4
    )
    wrapper = HeftDeploymentPolicy(torch.nn.Identity(), default, quat_to_mat)
    proprio = torch.cat((robot_q, vel, omega_body, rq), -1)
    actual = wrapper.observation(
        proprio, pack_reference(p, rot, qref, frames), previous
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
