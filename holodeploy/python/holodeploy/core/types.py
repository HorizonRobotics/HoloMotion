"""Transport-independent data types shared by every layer.

Conventions (identical everywhere in this repository):

* Joint vectors are in the *robot joint order* declared by ``RobotSpec.joint_names``
  (for Unitree G1 this equals the motor/DDS order and the MuJoCo actuator order).
  Controllers that were trained in another order (e.g. IsaacLab) remap internally.
* Quaternions are ``wxyz`` (scalar first), Hamilton convention, unit length.
* Lengths in metres, angles in radians, timestamps in integer nanoseconds
  (``time.monotonic_ns()`` domain unless stated otherwise).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from holodeploy.core.actions import ActionEnvelope
    from holodeploy.core.brain import ActionContext

import numpy as np


def _f32(x: Any, n: int | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if n is not None and arr.shape != (n,):
        raise ValueError(f"expected {n} values, got shape {arr.shape}")
    return arr


@dataclass
class RemoteState:
    """Decoded handheld remote / gamepad state (Unitree wireless remote layout)."""

    buttons: frozenset[str] = frozenset()
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0

    def pressed(self, *names: str) -> bool:
        return all(n in self.buttons for n in names)


@dataclass
class RobotState:
    """One proprioceptive sample of the robot."""

    stamp_ns: int
    q: np.ndarray  # [N] joint positions
    dq: np.ndarray  # [N] joint velocities
    tau: np.ndarray  # [N] estimated joint torques
    base_quat_wxyz: np.ndarray  # [4] pelvis IMU orientation
    base_gyro: np.ndarray  # [3] pelvis angular velocity, body frame
    base_acc: np.ndarray  # [3] pelvis linear acceleration, body frame
    remote: RemoteState = field(default_factory=RemoteState)
    tick: int = 0
    # Only available from simulation / motion capture; never required by controllers.
    base_pos: np.ndarray | None = None
    base_lin_vel: np.ndarray | None = None
    motor_temperature: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def num_joints(self) -> int:
        return int(self.q.shape[0])

    def copy(self) -> "RobotState":
        return RobotState(
            stamp_ns=self.stamp_ns,
            q=self.q.copy(),
            dq=self.dq.copy(),
            tau=self.tau.copy(),
            base_quat_wxyz=self.base_quat_wxyz.copy(),
            base_gyro=self.base_gyro.copy(),
            base_acc=self.base_acc.copy(),
            remote=self.remote,
            tick=self.tick,
            base_pos=None if self.base_pos is None else self.base_pos.copy(),
            base_lin_vel=None if self.base_lin_vel is None else self.base_lin_vel.copy(),
            motor_temperature=None
            if self.motor_temperature is None
            else self.motor_temperature.copy(),
            extras=dict(self.extras),
        )


@dataclass
class JointCommand:
    """Low-level PD command in robot joint order.

    The motor driver applies ``tau = kp * (q - q_meas) + kd * (dq - dq_meas) + tau_ff``.
    """

    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    dq: np.ndarray | None = None
    tau_ff: np.ndarray | None = None
    stamp_ns: int = 0

    def __post_init__(self) -> None:
        n = self.q.shape[0]
        self.q = _f32(self.q, n)
        self.kp = _f32(self.kp, n)
        self.kd = _f32(self.kd, n)
        self.dq = np.zeros(n, np.float32) if self.dq is None else _f32(self.dq, n)
        self.tau_ff = np.zeros(n, np.float32) if self.tau_ff is None else _f32(self.tau_ff, n)

    @property
    def num_joints(self) -> int:
        return int(self.q.shape[0])

    @classmethod
    def damping(cls, n: int, kd: float | np.ndarray, q: np.ndarray | None = None) -> "JointCommand":
        kd_arr = np.broadcast_to(np.asarray(kd, np.float32), (n,)).copy()
        return cls(
            q=np.zeros(n, np.float32) if q is None else q,
            kp=np.zeros(n, np.float32),
            kd=kd_arr,
        )

    @classmethod
    def zero_torque(cls, n: int) -> "JointCommand":
        z = np.zeros(n, np.float32)
        return cls(q=z, kp=z, kd=z)

    def copy(self) -> "JointCommand":
        return JointCommand(
            q=self.q.copy(),
            kp=self.kp.copy(),
            kd=self.kd.copy(),
            dq=self.dq.copy(),
            tau_ff=self.tau_ff.copy(),
            stamp_ns=self.stamp_ns,
        )


@dataclass
class Pose:
    """Rigid pose: position [3] + quaternion wxyz [4]."""

    pos: np.ndarray
    quat_wxyz: np.ndarray

    @classmethod
    def identity(cls) -> "Pose":
        return cls(np.zeros(3, np.float32), np.array([1, 0, 0, 0], np.float32))

    def as_array(self) -> np.ndarray:
        return np.concatenate([_f32(self.pos, 3), _f32(self.quat_wxyz, 4)])


@dataclass
class HandCommand:
    """Normalised hand command. ``closure`` in [0, 1] (0 open, 1 closed) and/or
    explicit hand joint targets for dexterous hands."""

    closure: float | None = None
    joints: np.ndarray | None = None


@dataclass
class LocomotionCommand:
    """Kinematic-planner style locomotion request (SONIC planner semantics).

    ``mode`` is a controller-defined integer (for SONIC: 0 idle, 1 slow walk,
    2 walk, 3 run, ...). Directions are unit vectors in the controller's
    reference-world frame (z ignored). ``speed``/``height`` < 0 mean "mode default".
    """

    mode: int = 0
    movement: tuple[float, float, float] = (0.0, 0.0, 0.0)
    facing: tuple[float, float, float] = (1.0, 0.0, 0.0)
    speed: float = -1.0
    height: float = -1.0

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [self.mode, *self.movement, *self.facing, self.speed, self.height], dtype=np.float32
        )

    @classmethod
    def from_array(cls, a: np.ndarray) -> "LocomotionCommand":
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        return cls(
            mode=int(round(a[0])),
            movement=(float(a[1]), float(a[2]), float(a[3])),
            facing=(float(a[4]), float(a[5]), float(a[6])),
            speed=float(a[7]),
            height=float(a[8]),
        )


@dataclass
class CommandFrame:
    """High-level whole-body command consumed by controllers.

    Every field is optional; a controller declares which channels it needs through
    ``Controller.required_channels`` and the runtime rejects mismatches at startup.

    Channels
    --------
    velocity:       [3] (vx, vy, yaw_rate) in the heading frame
    locomotion:     LocomotionCommand (planner-based controllers such as SONIC)
    base_height:    desired pelvis height offset / absolute height (controller defined)
    vr_3point:      head / left wrist / right wrist targets in the robot root frame,
                    ``{"head": Pose, "left_wrist": Pose, "right_wrist": Pose}``
    joint_reference:[T, N] future joint position window in robot joint order
                    (T>=1, spacing ``reference_dt``)
    root_reference: [T, 7] future root pose window (xyz + wxyz) in a reference world
    smpl_joints:    [T, 24, 3] SMPL body joint positions (root frame)
    smpl_root_quat: [T, 4]
    points5:        [T, 5, 7] HoloBrain 5-point interface (pelvis, wrists, ankles)
    """

    stamp_ns: int = 0
    source: str = "none"
    mode: str = "idle"
    velocity: np.ndarray | None = None
    locomotion: LocomotionCommand | None = None
    base_height: float | None = None
    vr_3point: dict[str, Pose] | None = None
    joint_reference: np.ndarray | None = None
    joint_velocity_reference: np.ndarray | None = None
    root_reference: np.ndarray | None = None
    reference_dt: float = 0.02
    reference_frame_index: int | None = None
    reference_source_frame_seq: int | None = None
    smpl_joints: np.ndarray | None = None
    smpl_root_quat: np.ndarray | None = None
    points5: np.ndarray | None = None
    left_hand: HandCommand | None = None
    right_hand: HandCommand | None = None
    # Operator events such as {"takeover": True}; not interpreted by controllers.
    events: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    reference_gap_filled: bool = False
    action: ActionEnvelope | None = None
    action_context: "ActionContext | None" = None

    def channels(self) -> set[str]:
        names = (
            "velocity",
            "locomotion",
            "base_height",
            "vr_3point",
            "joint_reference",
            "root_reference",
            "smpl_joints",
            "points5",
            "left_hand",
            "right_hand",
        )
        return {n for n in names if getattr(self, n) is not None}
