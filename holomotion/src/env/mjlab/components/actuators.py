"""Unitree G1 native position actuators, adapted to mjlab 1.6.

Source: unitreerobotics/unitree_rl_mjlab, revision
1425b15f73bd4095f0df53709d7c389c3eb9e790,
src/assets/robots/unitree_g1/g1_constants.py. Motor specifications and
parallel-link approximation are retained; Holo action/defaults stay task-owned.
"""
import re

# Formula copied from mjlab1.6 utils/actuator.py25-34, source SHA256
# 064435b65ac6f6c117c351882652ebe00a9cb36523d82f94a6aa9502276b1fbd.
# Keep operation order and all original motor constants unchanged.
def reflected_inertia_from_two_stage_planetary(
    rotor_inertia: tuple[float, float, float],
    gear_ratio: tuple[float, float, float],
) -> float:
    """Compute reflected inertia of a two-stage planetary gearbox."""
    assert gear_ratio[0] == 1
    r1 = rotor_inertia[0] * (gear_ratio[1] * gear_ratio[2]) ** 2
    r2 = rotor_inertia[1] * gear_ratio[2] ** 2
    r3 = rotor_inertia[2]
    return r1 + r2 + r3


def native_g1_actuator_parameters(joint_names):
    """Pure metadata; same native constructor kwargs, without importing mjlab."""
    inertia = reflected_inertia_from_two_stage_planetary
    a5020 = inertia((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16))
    a14 = inertia((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22))
    a22 = inertia((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5))
    a4010 = inertia((0.068e-4, 0., 0.), (1, 5, 5))
    families = (
        ((".*_elbow_joint", ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint",
          ".*_shoulder_yaw_joint", ".*_wrist_roll_joint"), a5020, 25.),
        ((".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"), a14, 88.),
        ((".*_hip_roll_joint", ".*_knee_joint"), a22, 139.),
        ((".*_wrist_pitch_joint", ".*_wrist_yaw_joint"), a4010, 5.),
        (("waist_pitch_joint", "waist_roll_joint"), 2 * a5020, 50.),
        ((".*_ankle_pitch_joint", ".*_ankle_roll_joint"), 2 * a5020, 50.),
    )
    names = tuple(joint_names)
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError("Native G1 requires 29 unique joint names")
    coverage = {name: 0 for name in names}
    configs = []
    omega = 10 * 2.0 * 3.1415926535
    for patterns, armature, effort in families:
        targets = tuple(name for name in names if any(re.fullmatch(p, name) for p in patterns))
        for name in targets:
            coverage[name] += 1
        configs.append(dict(
            target_names_expr=targets, stiffness=armature * omega**2,
            damping=2 * 2.0 * armature * omega, effort_limit=effort,
            armature=armature, frictionloss=0., viscous_damping=0.))
    if any(count != 1 for count in coverage.values()):
        raise ValueError(f"Native actuator coverage must be exactly one: {coverage}")
    return tuple(configs)


def native_g1_actuators(joint_names):
    """Construct the original native motors only on the actual mjlab path."""
    from mjlab.actuator import BuiltinPositionActuatorCfg

    return tuple(BuiltinPositionActuatorCfg(**parameters)
                 for parameters in native_g1_actuator_parameters(joint_names))
