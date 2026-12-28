from dataclasses import asdict, dataclass, replace
import hashlib
import json


@dataclass(frozen=True)
class TrajectoryContract:
    version: str = "b54_joint_sa_fm_v1"
    policy_hz: int = 50
    history_steps: int = 10
    horizon: int = 20
    command_frames: int = 5
    num_links: int = 14
    num_actions: int = 29
    proprio_dim: int = 93
    state_dim: int = 199
    # State = root position3, orientation xz6, local linear/angular velocity6,
    # joint position29, joint velocity29, and 14 root-frame link poses126.
    action_semantics: str = "teacher_normalized_PD_target_in_teacher_joint_order"
    state_frame: str = "future_root_and_links_in_anchor_root_frame"
    target_timing: str = "state_before_action_t_plus_k__action_t_plus_k"
    quaternion_order: str = "wxyz"
    history_order: str = "oldest_to_current"

    joint_names: tuple[str, ...] = ()
    link_names: tuple[str, ...] = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_pitch_link", "right_hip_roll_link", "right_knee_link", "right_ankle_pitch_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")

    def __post_init__(self):
        object.__setattr__(self, "joint_names", tuple(self.joint_names))
        object.__setattr__(self, "link_names", tuple(self.link_names))

    @property
    def token_dim(self):
        return self.state_dim + self.num_actions

    @property
    def command_dim(self):
        # 9 target features per link, per-link mask, offset, valid flag and root reference height.
        return self.num_links * 10 + 3

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def shortened(self, horizon):
        """Read a shorter target window without changing framewise source data."""
        if type(horizon) is not int or not 0 < horizon <= self.horizon:
            raise ValueError("Requested horizon must be a positive integer no longer than the source")
        return replace(self, horizon=horizon).validate()

    def validate(self):
        for name in ["policy_hz", "history_steps", "horizon", "command_frames", "num_links", "num_actions", "proprio_dim", "state_dim"]:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.proprio_dim != 6 + 3 * self.num_actions:
            raise ValueError("Proprioception contract is gravity, gyro, q, qvel, previous action")
        if self.state_dim != 15 + 2 * self.num_actions + 9 * self.num_links:
            raise ValueError("State layout does not match joint and link counts")
        if self.joint_names and len(self.joint_names) != self.num_actions:
            raise ValueError("Joint name count does not match actions")
        if len(self.link_names) != self.num_links:
            raise ValueError("Link name count does not match commands")
        return self
