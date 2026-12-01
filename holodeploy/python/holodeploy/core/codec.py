"""Serialization of CommandFrame / RobotState into flat named arrays + msgpack.

The flat form is the recording schema (``contracts/episode_schema.md``) and the
DAgger policy protocol payload (``contracts/policy_protocol.md``); keeping both
on one codec guarantees that what the learner is trained on is exactly what it
must emit at rollout.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from holodeploy.core.actions import ActionEnvelope, ActionSpec
from holodeploy.core.brain import ActionContext
from holodeploy.core.types import (
    CommandFrame,
    HandCommand,
    LocomotionCommand,
    Pose,
    RemoteState,
    RobotState,
)

VR_KEYS = ("left_wrist", "right_wrist", "head")
ENCODER_MODES = {"g1": 0, "teleop": 1, "smpl": 2, "idle": -1}
ENCODER_MODE_NAMES = {v: k for k, v in ENCODER_MODES.items()}


# ---------------------------------------------------------------- CommandFrame
def frame_to_arrays(f: CommandFrame, *, fixed: bool = True) -> dict[str, np.ndarray]:
    """Flatten a frame. With ``fixed=True`` every fixed-size channel is present
    (zeros + ``*_valid`` flag) so per-tick records stack into dense arrays."""
    out: dict[str, np.ndarray] = {
        "stamp_ns": np.asarray([f.stamp_ns], np.int64),
        "mode": np.asarray([ENCODER_MODES.get(f.mode, -1)], np.int8),
    }

    def put(name: str, value, size: int | None = None):
        if value is None:
            if fixed and size is not None:
                out[name] = np.zeros(size, np.float32)
                out[f"{name}_valid"] = np.zeros(1, np.bool_)
            return
        out[name] = np.asarray(value, np.float32).reshape(-1)
        out[f"{name}_valid"] = np.ones(1, np.bool_)

    put("velocity", f.velocity, 3)
    put("locomotion", None if f.locomotion is None else f.locomotion.as_array(), 9)
    put("base_height", None if f.base_height is None else [f.base_height], 1)
    vr = None
    if f.vr_3point is not None:
        vr = np.concatenate(
            [np.concatenate([f.vr_3point[k].pos for k in VR_KEYS]),
             np.concatenate([f.vr_3point[k].quat_wxyz for k in VR_KEYS])]  # fmt: skip
        )
    put("vr_3point", vr, 21)
    for side in ("left", "right"):
        h: HandCommand | None = getattr(f, f"{side}_hand")
        put(f"{side}_hand_closure", None if h is None or h.closure is None else [h.closure], 1)
        if h is not None and h.joints is not None:
            put(f"{side}_hand_joints", h.joints)
    ub = f.extras.get("upper_body_position")
    put("upper_body_position", ub, 17)
    # variable-size channels (only when present)
    for name in ("joint_reference", "joint_velocity_reference", "root_reference", "smpl_joints",
                 "smpl_root_quat", "points5"):  # fmt: skip
        v = getattr(f, name)
        if v is not None:
            arr = np.asarray(v, np.float32)
            out[name] = arr
            out[f"{name}_valid"] = np.ones(1, np.bool_)
    if f.joint_reference is not None:
        out["reference_dt"] = np.asarray([f.reference_dt], np.float32)
    out["reference_gap_filled"] = np.asarray([f.reference_gap_filled], np.bool_)
    for name in ("reference_frame_index", "reference_source_frame_seq"):
        value = getattr(f, name)
        out[name] = np.asarray([value if value is not None else 0], np.int64)
        out[name + "_valid"] = np.asarray([value is not None], np.bool_)
    _encode_action(f, out, fixed=fixed)
    return out


def arrays_to_frame(d: dict[str, Any], source: str = "decoded") -> CommandFrame:
    def ok(name: str) -> bool:
        return name in d and bool(np.asarray(d.get(f"{name}_valid", [True])).reshape(-1)[0])

    f = CommandFrame(source=source)
    f.stamp_ns = int(np.asarray(d.get("stamp_ns", [0])).reshape(-1)[0])
    f.mode = ENCODER_MODE_NAMES.get(int(np.asarray(d.get("mode", [-1])).reshape(-1)[0]), "idle")
    if ok("velocity"):
        f.velocity = np.asarray(d["velocity"], np.float32).reshape(3)
    if ok("locomotion"):
        f.locomotion = LocomotionCommand.from_array(d["locomotion"])
    if ok("base_height"):
        f.base_height = float(np.asarray(d["base_height"]).reshape(-1)[0])
    if ok("vr_3point"):
        v = np.asarray(d["vr_3point"], np.float32).reshape(21)
        f.vr_3point = {k: Pose(v[3 * i : 3 * i + 3], v[9 + 4 * i : 13 + 4 * i])
                       for i, k in enumerate(VR_KEYS)}  # fmt: skip
    for side in ("left", "right"):
        closure = float(np.asarray(d[f"{side}_hand_closure"]).reshape(-1)[0]) if ok(
            f"{side}_hand_closure") else None  # fmt: skip
        joints = np.asarray(d[f"{side}_hand_joints"], np.float32) if ok(f"{side}_hand_joints") else None
        if closure is not None or joints is not None:
            setattr(f, f"{side}_hand", HandCommand(closure=closure, joints=joints))
    if ok("upper_body_position"):
        f.extras["upper_body_position"] = np.asarray(d["upper_body_position"], np.float64)
    for name in ("joint_reference", "joint_velocity_reference", "root_reference", "smpl_joints",
                 "smpl_root_quat", "points5"):  # fmt: skip
        if ok(name):
            setattr(f, name, np.asarray(d[name], np.float32))
    if "reference_dt" in d:
        f.reference_dt = float(np.asarray(d["reference_dt"]).reshape(-1)[0])
    if "reference_gap_filled" in d:
        f.reference_gap_filled = bool(np.asarray(d["reference_gap_filled"]).reshape(-1)[0])
    for name in ("reference_frame_index", "reference_source_frame_seq"):
        if ok(name):
            setattr(f, name, int(np.asarray(d[name]).reshape(-1)[0]))
    try:
        f.action = _decode_action(d)
        f.action_context = _decode_action_context(d)
        if f.action_context is not None and f.action is None:
            raise ValueError("action context requires typed action")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid typed action: {exc}") from exc
    return f


# ---------------------------------------------------------------- RobotState
def state_to_arrays(s: RobotState) -> dict[str, np.ndarray]:
    out = {
        "stamp_ns": np.asarray([s.stamp_ns], np.int64),
        "q": s.q.astype(np.float32),
        "dq": s.dq.astype(np.float32),
        "tau": s.tau.astype(np.float32),
        "base_quat": s.base_quat_wxyz.astype(np.float32),
        "base_gyro": s.base_gyro.astype(np.float32),
        "base_acc": s.base_acc.astype(np.float32),
    }
    if s.base_pos is not None:
        out["base_pos"] = s.base_pos.astype(np.float32)
    if s.base_lin_vel is not None:
        out["base_lin_vel"] = s.base_lin_vel.astype(np.float32)
    return out


def arrays_to_state(d: dict[str, Any]) -> RobotState:
    return RobotState(
        stamp_ns=int(np.asarray(d["stamp_ns"]).reshape(-1)[0]),
        q=np.asarray(d["q"], np.float32),
        dq=np.asarray(d["dq"], np.float32),
        tau=np.asarray(d.get("tau", np.zeros_like(d["q"])), np.float32),
        base_quat_wxyz=np.asarray(d["base_quat"], np.float32),
        base_gyro=np.asarray(d["base_gyro"], np.float32),
        base_acc=np.asarray(d.get("base_acc", np.zeros(3)), np.float32),
        remote=RemoteState(),
        base_pos=None if "base_pos" not in d else np.asarray(d["base_pos"], np.float32),
        base_lin_vel=None if "base_lin_vel" not in d else np.asarray(d["base_lin_vel"], np.float32),
    )


# ---------------------------------------------------------------- msgpack
def _enc(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        return {"__nd__": True, "dtype": a.dtype.str, "shape": list(a.shape), "data": a.tobytes()}
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def _dec(obj: dict) -> Any:
    if obj.get("__nd__"):
        return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"]).copy()
    return obj


def packb(obj: Any) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=_enc, use_bin_type=True)


def unpackb(data: bytes) -> Any:
    import msgpack

    return msgpack.unpackb(data, object_hook=_dec, raw=False, strict_map_key=False)


# Typed action arrays stay numeric; the representation contract is UTF-8 JSON bytes.
def _encode_action(f: CommandFrame, out: dict, *, fixed: bool) -> None:
    a = f.action
    if fixed or a is not None:
        out["action_valid"] = np.asarray([a is not None], np.bool_)
    if f.action_context is not None:
        if a is None:
            raise ValueError("action context requires typed action")
        context = json.dumps(f.action_context.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        out["action_context"] = np.frombuffer(context, np.uint8).copy()
        out["action_context_len"] = np.asarray([len(context)], np.int64)
    if a is None:
        return
    a.validate(a.stamp_ns)
    spec = json.dumps(a.spec.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out["action_spec"] = np.frombuffer(spec, dtype=np.uint8).copy()
    out["action_spec_len"] = np.asarray([len(spec)], np.int64)
    out["action_stamp_ns"] = np.asarray([a.stamp_ns], np.int64)
    out["action_valid_until_ns"] = np.asarray([a.valid_until_ns], np.int64)
    out["action_payload"] = np.asarray(a.payload, np.float32)
    if a.velocities is not None:
        out["action_velocities"] = np.asarray(a.velocities, np.float32)
    if a.root is not None:
        out["action_root"] = np.asarray(a.root, np.float32)


def _decode_action_context(d):
    if "action_context" not in d:
        return None
    raw, size = np.asarray(d["action_context"]), np.asarray(d["action_context_len"])
    if size.dtype != np.int64 or size.shape != (1,):
        raise ValueError("action_context_len must be int64[1]")
    if size[0] == 0:
        return None
    if raw.dtype != np.uint8 or raw.ndim != 1 or not 0 < size[0] <= min(raw.size, 262144):
        raise ValueError("invalid action context bytes")
    return ActionContext.from_dict(json.loads(raw[:int(size[0])].tobytes().decode()))


def _decode_action(d: dict) -> ActionEnvelope | None:
    if "action_valid" not in d:
        if any(k.startswith("action_") for k in d):
            raise ValueError("typed action fields lack action_valid")
        return None
    valid = np.asarray(d["action_valid"])
    if valid.dtype != np.bool_ or valid.shape != (1,):
        raise ValueError("action_valid must be bool[1]")
    if not valid[0]:
        return None

    def integer(name):
        a = np.asarray(d[name])
        if a.dtype != np.dtype("int64") or a.shape != (1,):
            raise ValueError(f"{name} must be int64[1]")
        return int(a[0])

    raw = np.asarray(d["action_spec"])
    if raw.dtype != np.uint8 or raw.ndim != 1:
        raise ValueError("action_spec must be uint8 JSON bytes")
    size = integer("action_spec_len")
    if not 0 < size <= min(raw.size, 262144):
        raise ValueError("invalid action_spec_len")
    spec = ActionSpec.from_dict(json.loads(raw[:size].tobytes().decode("utf-8")))

    def array(name, shape):
        a = np.asarray(d[name])
        if a.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError(f"{name} must be float32 or float64")
        if name + "_length" in d:
            size = integer(name + "_length")
            if size != int(np.prod(shape)) or a.size < size:
                raise ValueError("invalid ragged action length")
            return a.reshape(-1)[:size].reshape(shape)
        if list(a.shape) != shape:
            raise ValueError(f"{name} action shape mismatch")
        return a

    for channel, key in (("velocities", "action_velocities"), ("root", "action_root")):
        if channel in spec.channels and key not in d:
            raise ValueError(f"typed action lacks {channel}")
        if channel not in spec.channels and key in d and key + "_length" not in d:
            raise ValueError(f"unexpected action component {channel}")
    a = ActionEnvelope(
        spec, integer("action_stamp_ns"), integer("action_valid_until_ns"),
        array("action_payload", spec.shape),
        array("action_velocities", spec.shape) if "velocities" in spec.channels else None,
        array("action_root", [spec.shape[0], 7]) if "root" in spec.channels else None,
    )
    a.validate(a.stamp_ns)
    return a


# Python raises ValueError on malformed declared typed envelopes.
arrays_to_frame_checked = arrays_to_frame
