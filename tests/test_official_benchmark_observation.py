"""The restricted SEED adapter must reproduce the training token exactly."""

from types import SimpleNamespace

import torch

from holomotion.scripts.evaluation.supermimic_benchmark_policy import (
    TensorSuperMimic,
)
from holomotion.src.env.reference_tracking.motion import MotionLib
from holomotion.src.env.reference_tracking.representation_observation import (
    observation,
)
from holomotion.src.env.reference_tracking.rotations import quat_to_mat


def test_heft_input_at_clip_start_and_clamped_endpoint():
    generator = torch.Generator().manual_seed(20261120)

    def rand(*shape):
        return torch.randn(shape, generator=generator)

    class Reference(SimpleNamespace):
        future_frames = MotionLib.future_frames

    frames = torch.tensor([0, 10, 19])
    clip_quat = rand(20, 4)
    motion = Reference(
        goal_stride=5,
        clip_start=torch.tensor([0]),
        clip_end=torch.tensor([19]),
        clip_id=torch.zeros(20, dtype=torch.long),
        root_R=quat_to_mat(clip_quat),
        root_p=rand(20, 3),
        root_v=rand(20, 3),
        root_w_local=rand(20, 3),
        q=rand(20, 29),
    )
    ids = torch.cat((frames[:, None], motion.future_frames(frames, 4)), 1)
    quat = rand(3, 4)
    state = SimpleNamespace(
        joint_position_rad=rand(3, 29),
        joint_velocity_rad_s=rand(3, 29),
        root_orientation_xyzw=quat[:, [1, 2, 3, 0]],
        root_angular_velocity_world_rad_s=rand(3, 3),
    )
    reference = SimpleNamespace(
        root_position_world_m=motion.root_p[ids],
        joint_position_rad=motion.q[ids],
        root_orientation_xyzw=clip_quat[ids][..., [1, 2, 3, 0]],
    )
    actor = TensorSuperMimic.__new__(TensorSuperMimic)
    actor.last = rand(3, 29)
    actor.default = rand(29)
    native_state = (
        None,
        quat_to_mat(quat),
        None,
        state.root_angular_velocity_world_rad_s,
        state.joint_position_rad,
        state.joint_velocity_rad_s,
    )
    expected = observation(
        native_state,
        actor.last,
        frames,
        motion,
        actor.default,
        "heft_style",
        4,
    )
    torch.testing.assert_close(
        actor.observation(state, reference), expected, atol=0, rtol=0
    )
