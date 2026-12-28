"""Resolve archived configuration source bindings after package reorganization."""

_SOURCE_TARGETS = {
    "holomotion.src.motion_retargeting.utils.rotation_conversions": "holomotion.src.core.math.rotations",
    "holomotion.src.motion_tracking.global_tracking_rewards.body_rotation_tracking_exp_from_quaternions": "holomotion.src.core.rewards.tracking.body_rotation_tracking_exp_from_quaternions",
    "holomotion.src.motion_tracking.global_tracking_rewards.height_tracking_exp_from_positions": "holomotion.src.core.rewards.tracking.height_tracking_exp_from_positions",
    "holomotion.src.motion_tracking.global_tracking_rewards.quaternion_angle_error_wxyz": "holomotion.src.core.rewards.tracking.quaternion_angle_error_wxyz",
    "holomotion.src.motion_tracking.sparse_goals.configure_native_spatial_modes": "holomotion.src.env.mjlab.components.sparse_goals.configure_native_spatial_modes",
    "holomotion.src.motion_tracking.body_link_observation.forward_kinematics": "holomotion.src.core.kinematics.link_fk",
    "holomotion.src.inference.observations.native_actor_inputs_from_snapshot": "holomotion.src.env.mjlab.components.observation_snapshot.native_actor_inputs_from_snapshot",
    "holomotion.src.motion_tracking.build_motion_actor_observation_torch": "holomotion.src.core.representation.joint_observation.actor_observation.build_motion_actor_observation_torch",
    "holomotion.src.motion_tracking.global_tracking_rewards._check_std": "holomotion.src.core.rewards.tracking._check_std",
    "holomotion.src.motion_tracking.derive_reference_kinematics_torch": "holomotion.src.core.kinematics.reference_motion.derive_reference_kinematics_torch",
    "holomotion.src.motion_tracking.derive_reference_kinematics_numpy": "holomotion.src.core.kinematics.reference_motion.derive_reference_kinematics_numpy",
    "holomotion.src.motion_tracking.sparse_goals.gather_goal_values": "holomotion.src.data.reference.temporal_goals.gather_goal_values",
    "holomotion.src.motion_tracking.sparse_goals._GoalNoiseFeatures": "holomotion.src.env.mjlab.components.sparse_goals._GoalNoiseFeatures",
    "holomotion.src.motion_tracking.derive_motion_actor_terms_torch": "holomotion.src.core.representation.joint_observation.actor_observation.derive_motion_actor_terms_torch",
    "holomotion.src.motion_tracking.sparse_goals.TemporalGoalPlan": "holomotion.src.data.reference.temporal_goals.TemporalGoalPlan",
    "holomotion.src.motion_tracking.motion_actor_observation_dim": "holomotion.src.core.representation.joint_observation.actor_observation.motion_actor_observation_dim",
    "holomotion.src.motion_tracking.MotionActorObservationInput": "holomotion.src.core.representation.joint_observation.actor_observation.MotionActorObservationInput",
    "holomotion.src.motion_tracking.sparse_goals.capture_goals": "holomotion.src.env.mjlab.components.sparse_goals.capture_goals",
    "holomotion.src.motion_tracking.MOTION_ACTOR_CURRENT_TERMS": "holomotion.src.core.representation.joint_observation.actor_observation.MOTION_ACTOR_CURRENT_TERMS",
    "holomotion.src.motion_tracking.MOTION_ACTOR_FUTURE_TERMS": "holomotion.src.core.representation.joint_observation.actor_observation.MOTION_ACTOR_FUTURE_TERMS",
    "holomotion.src.motion_tracking.global_tracking_rewards": "holomotion.src.env.isaaclab.components.tracking_rewards",
    "holomotion.src.motion_tracking.body_link_observation": "holomotion.src.core.representation.link_observation",
    "holomotion.src.utils.unitree_g1_actuator_calculator": "holomotion.src.core.robot.actuators",
    "holomotion.src.motion_tracking.reference_kinematics": "holomotion.src.core.kinematics.reference_motion",
    "holomotion.src.motion_tracking.pack_reference_qpos": "holomotion.src.core.kinematics.reference_motion.pack_reference_qpos",
    "holomotion.src.motion_tracking.ReferenceKinematics": "holomotion.src.core.kinematics.reference_motion.ReferenceKinematics",
    "holomotion.src.motion_tracking.MOTION_ACTOR_TERMS": "holomotion.src.core.representation.joint_observation.actor_observation.MOTION_ACTOR_TERMS",
    "holomotion.src.motion_tracking.REFERENCE_QPOS_DIM": "holomotion.src.core.kinematics.reference_motion.REFERENCE_QPOS_DIM",
    "holomotion.src.training.data_production.robot_h5": "holomotion.src.data.retargeting.production.robot_h5",
    "holomotion.src.motion_tracking.joint_observation": "holomotion.src.core.representation.joint_observation",
    "holomotion.src.motion_tracking.REFERENCE_DOF_DIM": "holomotion.src.core.kinematics.reference_motion.REFERENCE_DOF_DIM",
    "holomotion.src.training.data.reference.sampling": "holomotion.src.data.reference.window_sampling",
    "holomotion.src.training.runtime.source_adaptive": "holomotion.src.data.reference.sampling.feedback",
    "holomotion.src.modules.policies.flow.contract": "holomotion.src.core.representation.trajectory_contract",
    "holomotion.src.motion_tracking.command_masks": "holomotion.src.core.representation.command_masks",
    "holomotion.src.motion_tracking.sparse_goals": "holomotion.src.core.representation.sparse_goals",
    "holomotion.src.utils.rotation_conversions": "holomotion.src.core.math.rotations",
    "holomotion.src.motion_tracking.kinematics": "holomotion.src.core.kinematics",
    "holomotion.src.training.runtime.metrics": "holomotion.src.env.learning_metrics",
    "holomotion.src.training.runtime.inputs": "holomotion.src.utils.runtime_inputs",
    "holomotion.src.utils.mjlab_diagnostics": "holomotion.src.env.mjlab.diagnostics",
    "holomotion.src.utils.mjlab_distributed": "holomotion.src.env.mjlab.distributed",
    "holomotion.src.training.h5_dataloader": "holomotion.src.data.reference",
    "holomotion.src.utils.reference_prefix": "holomotion.src.core.representation.reference_prefix",
    "holomotion.src.training.augmentation": "holomotion.src.data.reference.augmentation",
    "holomotion.src.utils.quaternion_wxyz": "holomotion.src.core.math.quaternion_wxyz",
    "holomotion.src.utils.quaternion_xyzw": "holomotion.src.core.math.quaternion_xyzw",
    "holomotion.src.motion_retargeting": "holomotion.src.data.retargeting",
    "holomotion.src.training.sampling": "holomotion.src.data.reference.sampling",
    "holomotion.src.utils.torch_utils": "holomotion.src.core.math.tensor_math",
    "holomotion.src.utils.frame_utils": "holomotion.src.env.isaaclab.frames",
    "holomotion.src.utils.g1_variants": "holomotion.src.env.robot_assets.g1_variants",
    "holomotion.src.training.data": "holomotion.src.data",
    "holomotion.src.modules.ops": "holomotion.src.models.layers.ops",
    "holomotion.src.inference": "holomotion.src.deploy.inference",
    "holomotion.src.modules": "holomotion.src.models",
    "holomotion.src.export": "holomotion.src.deploy.export",
    "holomotion.src.env.link_augmented_motion_tracking": "holomotion.src.env.isaaclab.link_augmented",
    "holomotion.src.env.mjlab_tracking": "holomotion.src.env.mjlab.motion_tracking",
    "holomotion.src.env.mode_masked_motion_tracking": "holomotion.src.env.isaaclab.mode_masked",
    "holomotion.src.env.motion_tracking": "holomotion.src.env.isaaclab.motion_tracking",
    "holomotion.src.env.velocity_tracking": "holomotion.src.env.isaaclab.velocity_tracking",
}


def resolve_source_target(value):
    if not isinstance(value, str):
        return value
    for source, target in _SOURCE_TARGETS.items():
        if value == source or value.startswith(source + "."):
            return target + value[len(source):]
    return value


def resolve_config_targets(config):
    """Resolve source bindings without changing scalar task settings."""
    from omegaconf import OmegaConf

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        return resolve_source_target(value)

    original = OmegaConf.to_container(config, resolve=False)
    resolved = resolve(original)
    return config if resolved == original else OmegaConf.create(resolved)


def load_saved_config(path):
    """Read saved task bytes, resolving only Python source bindings."""
    from omegaconf import OmegaConf
    return resolve_config_targets(OmegaConf.load(path))
