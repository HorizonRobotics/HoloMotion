"""Load the shared physical task for training and saved-policy evaluation."""

import torch

from holomotion.src.env.reference_tracking import scalebfm_repo
from holomotion.src.env.reference_tracking.kinematics import G1Kinematics
from holomotion.src.env.reference_tracking.mdp import MDP, RewardCfg
from holomotion.src.env.reference_tracking.model import build_model
from holomotion.src.env.reference_tracking.motion import MotionLib
from holomotion.src.env.reference_tracking.robot import default_joint_pos_list


def load_task(
    *,
    robot_urdf,
    manifest,
    output,
    device,
    profile,
    actor_input="supermimic",
    actor_future_frames=10,
    goal_stride=1,
    soft_termination_mode="product",
    tracking_recipe="native",
    terminate_height=True,
    terminate_tilt=True,
    actuator_model="implicit_pd",
    reference_config=None,
    reference_factory=None,
    before_reference=None,
):
    if type(goal_stride) is not int or goal_stride < 1:
        raise ValueError("Goal stride must be a positive integer")
    model = build_model(
        robot_urdf,
        output / "g1.xml",
        self_collisions=profile == "paper",
        actuator_model=actuator_model,
    )
    kinematics = G1Kinematics(device, model)
    if before_reference is not None:
        before_reference(model, device)
    if reference_factory is not None:
        motion = reference_factory(kinematics, model, device)
    elif reference_config is not None and getattr(reference_config, "reference_stationary_compact", False):
        from .stationary_compact_reference import StationaryCompactReference
        motion = StationaryCompactReference.from_hdf5(
            manifest, kinematics, robot_urdf, device, goal_stride=goal_stride
        )
    elif reference_config is not None and reference_config.reference_compact:
        from .compact_motion import CompactMotionLib
        motion = CompactMotionLib.from_hdf5(manifest, kinematics, robot_urdf, device,
            residency=reference_config.reference_residency, model=model)
    else:
        motion = MotionLib.from_hdf5(manifest, kinematics, robot_urdf, device)
    motion.goal_stride = goal_stride
    mdp = MDP(
        kinematics,
        motion,
        torch.tensor(default_joint_pos_list(), device=device),
        cfg=RewardCfg(
            tracking_recipe=tracking_recipe,
            soft_limit_factor=(scalebfm_repo.SOFT_LIMIT_FACTOR if tracking_recipe == "scalebfm_repo"
                               else RewardCfg.soft_limit_factor),
            terminate_height=terminate_height,
            terminate_tilt=terminate_tilt,
            soft_termination_mode=soft_termination_mode,
        ),
        reference_orientation=profile == "vibed",
        actor_input=actor_input,
        actor_future_frames=actor_future_frames,
    )
    mdp.physics_context = dict(
        geom_friction=model.geom_friction.copy(),
        floor_id=model.geom("floor").id,
        torso_com=model.body_ipos[model.body("torso_link").id].copy(),
        training_floor_friction=0.3,
    )
    return model, motion, mdp


def standard_evaluation_mdp(training_mdp):
    """Keep the native benchmark's two failure rules fixed across ablations."""
    return MDP(
        training_mdp.kin,
        training_mdp.motion,
        training_mdp.default_q,
        reference_orientation=training_mdp.reference_orientation,
        actor_input=training_mdp.actor_input,
        actor_future_frames=training_mdp.actor_future_frames,
    )
