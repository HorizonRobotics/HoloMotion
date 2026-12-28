"""Explicit Unitree PD, torque-speed envelope and friction at 200 Hz.

Matches UnitreeActuator with zero delay and ERFI disabled. The envelope uses
raw PD torque direction and clips before subtracting friction. It deliberately
has no additional fixed effort clamp, matching the repository implementation.
"""

import re

import mujoco
import torch
import warp as wp

from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES
from holomotion.src.core.robot.unitree_actuator_parameters import (
    UNITREE_G1_PARAMETERS,
)


def joint_parameters():
    result = {}
    for field in (
        "stiffness",
        "damping",
        "armature",
        "X1",
        "X2",
        "Y1",
        "Y2",
        "Fs",
        "Fd",
        "Va",
    ):
        values = []
        for name in G1_JOINT_NAMES:
            matches = [
                v
                for expression, v in UNITREE_G1_PARAMETERS[field].items()
                if re.fullmatch(expression, name)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Unitree {field}: expected one match for {name}"
                )
            values.append(matches[0])
        result[field] = values
    return result


def is_unitree_model(model):
    return (
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_NUMERIC, "unitree_actuator_v1"
        )
        >= 0
    )


@wp.kernel(enable_backward=False)
def _torque(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    target: wp.array2d[float],
    parameters: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    env, joint = wp.tid()
    velocity = qvel[env, joint + 6]
    effort = (
        parameters[0, joint] * (target[env, joint] - qpos[env, joint + 7])
        - parameters[1, joint] * velocity
    )
    peak = parameters[5, joint]
    if velocity * effort > 0.0:
        peak = parameters[4, joint]
    speed = wp.abs(velocity)
    limit = peak
    if speed >= parameters[2, joint]:
        limit = wp.max(
            0.0,
            peak
            - peak
            / (parameters[3, joint] - parameters[2, joint])
            * (speed - parameters[2, joint]),
        )
    ctrl[env, joint] = (
        wp.clamp(effort, -limit, limit)
        - parameters[6, joint] * wp.tanh(velocity / parameters[8, joint])
        - parameters[7, joint] * velocity
    )


class UnitreeTorque:
    def __init__(self, device):
        fields = (
            "stiffness",
            "damping",
            "X1",
            "X2",
            "Y1",
            "Y2",
            "Fs",
            "Fd",
            "Va",
        )
        p = joint_parameters()
        self.parameters = torch.tensor(
            [p[f] for f in fields], dtype=torch.float32, device=device
        )
        self.warp_parameters = wp.from_torch(self.parameters)

    def update(self, data, target):
        wp.launch(
            _torque,
            dim=target.shape,
            inputs=[
                data.qpos,
                data.qvel,
                wp.from_torch(target),
                self.warp_parameters,
            ],
            outputs=[data.ctrl],
        )


@wp.kernel(enable_backward=False)
def _mixed_torque(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    target: wp.array2d[float],
    parameters: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    env, joint = wp.tid()
    # Even worlds: original MuJoCo implicit-PD drive. Odd worlds: native
    # Unitree torque. Both are evaluated every physics substep.
    ctrl[env, joint] = target[env, joint]
    force = float(0.0)
    if env % 2 == 1:
        velocity = qvel[env, joint + 6]
        effort = parameters[0, joint] * (target[env, joint] - qpos[env, joint + 7]) - parameters[1, joint] * velocity
        peak = parameters[5, joint]
        if velocity * effort > 0.0:
            peak = parameters[4, joint]
        speed = wp.abs(velocity)
        limit = peak
        if speed >= parameters[2, joint]:
            limit = wp.max(0.0, peak - peak / (parameters[3, joint] - parameters[2, joint]) * (speed - parameters[2, joint]))
        force = wp.clamp(effort, -limit, limit) - parameters[6, joint] * wp.tanh(velocity / parameters[8, joint]) - parameters[7, joint] * velocity
    ctrl[env, joint + 29] = force


class MixedUnitreeTorque(UnitreeTorque):
    """Two batched parameter rows instead of one model copy per environment."""

    def __init__(self, device, model):
        super().__init__(device)
        gain = wp.to_torch(model.actuator_gainprm)
        bias = wp.to_torch(model.actuator_biasprm)
        limits = wp.to_torch(model.actuator_forcerange)
        if gain.shape != (2, 58, 10) or bias.shape != (2, 58, 10) or limits.shape != (2, 58, 2):
            raise ValueError('Mixed model needs two batched actuator parameter rows')
        # Only the implicit drives of odd/Unitree worlds are disabled. Their
        # explicit motors are zero in even/implicit worlds via _mixed_torque.
        gain[1, :29].zero_()
        bias[1, :29].zero_()
        limits[1, :29].zero_()

    def update(self, data, target):
        wp.launch(_mixed_torque, dim=target.shape,
                  inputs=[data.qpos, data.qvel, wp.from_torch(target), self.warp_parameters],
                  outputs=[data.ctrl])
