"""Versioned brain/controller actions shared with the Rust deployment runtime.

Representation conversion requires an explicit adapter; matching numeric sizes alone
does not establish matching joint order, units, coordinate frames or decoder weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import prod

import numpy as np

VELOCITY_SCHEMA = "humanoid.velocity"
JOINT_TARGETS_SCHEMA = "humanoid.joint_targets"
JOINT_REFERENCE_SCHEMA = "humanoid.joint_reference"
SONIC_LATENT_SCHEMA = "sonic.latent64"
RIGID_BODY_TRAJECTORY_SCHEMA = "humanoid.rigid_body_trajectory"
_KNOWN = {VELOCITY_SCHEMA, JOINT_TARGETS_SCHEMA, JOINT_REFERENCE_SCHEMA, SONIC_LATENT_SCHEMA, RIGID_BODY_TRAJECTORY_SCHEMA}


def integer_ns(value, name: str) -> int:
    """Exact signed int64 clock/sequence value, never coerced from a float or bool."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} requires signed int64")
    if not -(2**63) <= value < 2**63:
        raise ValueError(f"{name} requires signed int64")
    return int(value)


@dataclass
class TrajectorySpec:
    link_names: list[str]
    sample_offsets_ns: list[int]
    control_modes: list[str]
    anchor: str

    def validate(self):
        if (not isinstance(self.link_names, list) or not 1 <= len(self.link_names) <= 256
                or any(not isinstance(n, str) or not n for n in self.link_names)
                or len(set(self.link_names)) != len(self.link_names)):
            raise ValueError("trajectory link names must be nonempty and unique")
        offsets = self.sample_offsets_ns
        if not isinstance(offsets, list) or not 1 <= len(offsets) <= 1024:
            raise ValueError("invalid trajectory offsets")
        for n in offsets:
            integer_ns(n, "trajectory offset")
        if offsets[0] < 0 or any(a >= b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("trajectory offsets must be nonnegative and strictly increasing")
        if (not isinstance(self.control_modes, list) or len(self.control_modes) != len(self.link_names)
                or any(m not in ("pose", "position", "orientation", "disabled") for m in self.control_modes)):
            raise ValueError("trajectory requires a supported control mode per link")
        if self.anchor not in ("world", "execution_root"):
            raise ValueError("unsupported trajectory anchor")


@dataclass
class ActionSpec:
    schema: str
    version: int
    robot: str
    joint_names: list[str]
    coordinate_frame: str
    units: list[str]
    channels: list[str]
    shape: list[int]
    sample_dt_ns: int
    max_age_ns: int
    model_sha256: str | None = None
    reference_dt_ns: int | None = None
    trajectory: TrajectorySpec | None = None

    def validate(self, *, consumer: bool = False) -> None:
        for key in ("schema", "robot", "coordinate_frame"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise ValueError(f"action {key} must be a nonempty string")
        for key in ("joint_names", "units", "channels"):
            values = getattr(self, key)
            if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values):
                raise ValueError(f"action {key} must be nonempty strings")
        if type(self.version) is not int or not 0 < self.version < 2**32:
            raise ValueError("action version requires positive uint32")
        for key in ("sample_dt_ns", "max_age_ns"):
            value = getattr(self, key)
            if type(value) is not int or not 0 < value < 2**63:
                raise ValueError(f"action {key} requires positive int64")
        if self.reference_dt_ns is not None and (
            type(self.reference_dt_ns) is not int or not 0 < self.reference_dt_ns < 2**63
        ):
            raise ValueError("action reference_dt_ns requires positive int64")
        if self.model_sha256 is not None and not isinstance(self.model_sha256, str):
            raise ValueError("action model_sha256 must be a string or null")
        if not isinstance(self.shape, list):
            raise ValueError("action shape must be a list of integers")
        if not self.schema or self.version < 1 or (self.schema in _KNOWN and self.version != 1):
            raise ValueError("unsupported action schema/version")
        if not self.robot or not self.coordinate_frame or not self.units:
            raise ValueError("action requires robot/frame/units")
        if not self.joint_names or any(not j for j in self.joint_names):
            raise ValueError("action joint names must be present")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("action joint names must be unique")
        if self.sample_dt_ns <= 0 or self.max_age_ns <= 0:
            raise ValueError("action timing must be positive")
        if not self.shape or any(
            type(d) is not int or d >= 2**64 or (d <= 0 and not (d == 0 and consumer and i == 0 and len(self.shape) == 2))
            for i, d in enumerate(self.shape)
        ):
            raise ValueError("invalid action shape")
        if prod(self.shape) >= 2**64:
            raise ValueError("action shape overflow")
        if self.schema == RIGID_BODY_TRAJECTORY_SCHEMA:
            if not isinstance(self.trajectory, TrajectorySpec):
                raise ValueError("trajectory schema requires metadata")
            self.trajectory.validate()
            if self.coordinate_frame != self.trajectory.anchor or self.units != ["m", "quaternion_wxyz"]:
                raise ValueError("trajectory frame/anchor/units mismatch")
            if self.shape != [len(self.trajectory.sample_offsets_ns), len(self.trajectory.link_names), 7]:
                raise ValueError("trajectory shape mismatch")
        elif self.trajectory is not None:
            raise ValueError("trajectory metadata on a different schema")
        expected = {
            VELOCITY_SCHEMA: [3], JOINT_TARGETS_SCHEMA: [len(self.joint_names)],
            JOINT_REFERENCE_SCHEMA: [self.shape[0], len(self.joint_names)], SONIC_LATENT_SCHEMA: [64],
        }.get(self.schema, self.shape)
        if self.shape != expected:
            raise ValueError("action schema/shape/joint count mismatch")
        if self.schema == JOINT_REFERENCE_SCHEMA:
            if self.reference_dt_ns is None or self.reference_dt_ns <= 0:
                raise ValueError("joint reference requires positive reference_dt_ns")
        elif self.reference_dt_ns is not None:
            raise ValueError("reference_dt_ns only applies to joint references")
        channel_sets = {
            VELOCITY_SCHEMA: {"velocity"}, JOINT_TARGETS_SCHEMA: {"positions"},
            SONIC_LATENT_SCHEMA: {"token"}, RIGID_BODY_TRAJECTORY_SCHEMA: {"poses"},
        }
        channels = set(self.channels)
        if not self.channels or len(channels) != len(self.channels):
            raise ValueError("action components must be nonempty and unique")
        if self.schema == JOINT_REFERENCE_SCHEMA:
            valid = "positions" in channels and channels <= {"positions", "velocities", "root"}
        else:
            valid = channels == channel_sets.get(self.schema, {"values"})
        if not valid:
            raise ValueError("invalid action components")
        if self.schema == SONIC_LATENT_SCHEMA:
            sha = self.model_sha256 or ""
            if len(sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha):
                raise ValueError("SONIC latent requires decoder SHA-256")

    def accepts(self, producer: ActionSpec) -> None:
        self.validate(consumer=True)
        producer.validate()
        for key in ("schema", "version", "robot", "joint_names", "coordinate_frame", "units", "sample_dt_ns", "model_sha256", "reference_dt_ns", "trajectory"):
            if getattr(self, key) != getattr(producer, key):
                raise ValueError(f"action {key} mismatch; select an explicit adapter")
        if not set(self.channels) <= set(producer.channels):
            raise ValueError("producer lacks required action components")
        if len(self.shape) != len(producer.shape) or any(a and a != b for a, b in zip(self.shape, producer.shape)):
            raise ValueError("action shape mismatch")
        if producer.max_age_ns > self.max_age_ns:
            raise ValueError("producer validity exceeds controller limit")

    def to_dict(self) -> dict:
        result = asdict(self)
        if self.trajectory is None:
            result.pop("trajectory")
        return result

    @classmethod
    def from_dict(cls, value: dict) -> ActionSpec:
        if not isinstance(value, dict):
            raise ValueError("action_spec must be a mapping")
        value = dict(value)
        if value.get("trajectory") is not None:
            try:
                value["trajectory"] = TrajectorySpec(**value["trajectory"])
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid trajectory metadata") from exc
        try:
            spec = cls(**value)
        except TypeError as exc:
            raise ValueError(f"invalid action_spec fields: {exc}") from exc
        spec.validate()
        return spec


@dataclass
class ActionEnvelope:
    spec: ActionSpec
    stamp_ns: int
    valid_until_ns: int
    payload: np.ndarray
    velocities: np.ndarray | None = None
    root: np.ndarray | None = None

    def validate(self, now_ns: int) -> None:
        self.spec.validate()
        integer_ns(self.stamp_ns, "action stamp_ns")
        integer_ns(self.valid_until_ns, "action valid_until_ns")
        integer_ns(now_ns, "action now_ns")
        if not (self.stamp_ns <= now_ns < self.valid_until_ns):
            raise ValueError("action is future-dated or expired")
        if self.valid_until_ns - self.stamp_ns > self.spec.max_age_ns:
            raise ValueError("action validity exceeds max_age_ns")
        if self.spec.trajectory is not None:
            integer_ns(self.stamp_ns + self.spec.trajectory.sample_offsets_ns[-1], "trajectory sample time")
        def array(a, shape):
            a = np.asarray(a)
            return list(a.shape) == shape and a.dtype.kind == "f" and np.isfinite(a).all() and np.all(np.abs(a) <= np.finfo(np.float32).max)
        if not array(self.payload, self.spec.shape):
            raise ValueError("action payload shape/type/finite mismatch")
        if self.spec.schema == RIGID_BODY_TRAJECTORY_SCHEMA:
            quats = np.asarray(self.payload, np.float64)[..., 3:]
            if np.any(np.abs(np.sum(quats ** 2, axis=-1) - 1.) >= .01):
                raise ValueError("trajectory quaternions must be normalized")
        if self.spec.schema != JOINT_REFERENCE_SCHEMA:
            if self.velocities is not None or self.root is not None:
                raise ValueError("unexpected action components")
            return
        if ("velocities" in self.spec.channels) != (self.velocities is not None):
            raise ValueError("action velocity component mismatch")
        if ("root" in self.spec.channels) != (self.root is not None):
            raise ValueError("action root component mismatch")
        if self.velocities is not None and not array(self.velocities, self.spec.shape):
            raise ValueError("action velocity shape/type/finite mismatch")
        if self.root is not None:
            if not array(self.root, [self.spec.shape[0], 7]):
                raise ValueError("action root shape/type/finite mismatch")
            if np.any(np.abs(np.sum(np.asarray(self.root, np.float64)[:, 3:] ** 2, axis=1) - 1.0) >= .01):
                raise ValueError("action root quaternions must be normalized")

    @property
    def num_values(self) -> int:
        return prod(self.spec.shape)
