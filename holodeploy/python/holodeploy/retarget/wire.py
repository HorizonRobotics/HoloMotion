"""HoloMotion numpy-over-ZMQ packet format (encode / decode) for the retarget sidecar.

One ZMQ frame per message (HoloMotion v1.4.1 ``reference_transport.py``, read by
``rust/crates/hd-app/src/zmq_reference.rs``)::

    topic bytes
    + 1280-byte NUL-padded JSON header {"v":1,"endian":"le","count":1,
                                        "fields":[{"name","dtype","shape"}, ...]}
    + the raw little-endian arrays in field order (f32 f64 i32 i64 u8 bool)

Only numpy is needed here (no GPU, no zmq) so the format is testable in any venv.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

HEADER_SIZE = 1280
SKELETON_TOPIC = b"body_poses"
REFERENCE_TOPIC = b"reference_qpos"
NUM_BODY_JOINTS = 24
QPOS_DIM = 36

_NAME_OF = {
    np.dtype(np.float32): "f32",
    np.dtype(np.float64): "f64",
    np.dtype(np.int32): "i32",
    np.dtype(np.int64): "i64",
    np.dtype(np.uint8): "u8",
    np.dtype(np.bool_): "bool",
}
_DTYPE_OF = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "i64": np.dtype("<i8"),
    "u8": np.dtype("u1"),
    "bool": np.dtype("?"),
}

# coordinate_space codes on the skeleton stream
COORDINATE_SPACES = {0: "godot_world", 1: "openxr_stage", 2: "xr_origin"}


class PacketError(ValueError):
    """A malformed packet (dropped and counted, never fatal)."""


def pack_message(payload: dict, topic: bytes) -> bytes:
    """Pack ``{name: array}`` (insertion order) into one message."""
    fields, chunks = [], []
    for name, value in payload.items():
        arr = np.ascontiguousarray(value)
        dname = _NAME_OF.get(arr.dtype)
        if dname is None:
            raise PacketError(f"field {name}: unsupported dtype {arr.dtype}")
        arr = arr.astype(_DTYPE_OF[dname], copy=False)
        fields.append({"name": name, "dtype": dname, "shape": list(arr.shape)})
        chunks.append(arr.tobytes())
    header = json.dumps({"v": 1, "endian": "le", "count": 1, "fields": fields},
                        separators=(",", ":")).encode()
    if len(header) > HEADER_SIZE:
        raise PacketError(f"header too large: {len(header)} > {HEADER_SIZE}")
    return topic + header.ljust(HEADER_SIZE, b"\x00") + b"".join(chunks)


def unpack_message(packet: bytes, topic: bytes) -> dict[str, np.ndarray]:
    """Strict inverse of :func:`pack_message` (topic, version, sizes, no trailing bytes)."""
    if not packet.startswith(topic):
        raise PacketError("topic mismatch")
    body = memoryview(packet)[len(topic):]
    if len(body) < HEADER_SIZE:
        raise PacketError(f"packet too short ({len(body)} < {HEADER_SIZE} header bytes)")
    raw = bytes(body[:HEADER_SIZE]).rstrip(b"\x00")
    try:
        header = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise PacketError(f"header is not JSON: {exc}") from None
    if not isinstance(header, dict) or header.get("v") != 1 or header.get("endian") != "le":
        raise PacketError(f"unsupported header {raw[:80]!r}")
    if header.get("count", 1) != 1:
        raise PacketError("header count != 1")
    fields = header.get("fields")
    if not isinstance(fields, list):
        raise PacketError("header has no fields")
    out: dict[str, np.ndarray] = {}
    off = HEADER_SIZE
    for f in fields:
        try:
            name, dname = str(f["name"]), str(f["dtype"])
            shape = tuple(int(d) for d in f.get("shape", []))
        except (KeyError, TypeError, ValueError):
            raise PacketError(f"bad field descriptor {f!r}") from None
        dtype = _DTYPE_OF.get(dname)
        if dtype is None or any(d < 0 for d in shape):
            raise PacketError(f"field {name}: bad dtype/shape {dname} {shape}")
        n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if off + n > len(body):
            raise PacketError(f"field {name} exceeds the packet")
        if name in out:
            raise PacketError(f"duplicate field {name}")
        out[name] = np.frombuffer(body[off:off + n], dtype=dtype).reshape(shape).copy()
        off += n
    if off != len(body):
        raise PacketError(f"{len(body) - off} trailing bytes")
    return out


@dataclass(frozen=True)
class SkeletonFrame:
    """One validated skeleton sample (``body_poses`` stream)."""

    body_poses: np.ndarray        # f32 [24, 7]: pos xyz + quat xyzw, raw Operator/PICO frame
    frame_seq: int
    sample_t_ns: int
    mono_ns: int                  # sender CLOCK_MONOTONIC ns (same host), 0 = unknown
    coordinate_space: int
    tracking_valid: bool


def _scalar(d: dict, name: str, default=None):
    v = d.get(name)
    if v is None:
        if default is None:
            raise PacketError(f"missing field {name}")
        return default
    if v.size != 1:
        raise PacketError(f"field {name} must hold one value, got shape {v.shape}")
    return v.reshape(-1)[0]


def decode_skeleton(packet: bytes, topic: bytes = SKELETON_TOPIC,
                    max_abs_pos_m: float = 100.0) -> SkeletonFrame:
    """Decode + validate a skeleton packet. Raises :class:`PacketError` on any defect.

    A frame with ``tracking_valid = 0`` is returned as is (its poses are not checked):
    the sidecar treats it as "tracking lost", not as a bad packet.
    """
    d = unpack_message(packet, topic)
    bp = d.get("body_poses")
    if bp is None:
        raise PacketError("missing field body_poses")
    if bp.shape != (NUM_BODY_JOINTS, 7) or bp.dtype.kind != "f":
        raise PacketError(f"body_poses must be f32[24,7], got {bp.dtype}{list(bp.shape)}")
    bp = bp.astype(np.float32)
    tracking_valid = bool(_scalar(d, "tracking_valid", 1))
    if tracking_valid:
        if not np.isfinite(bp).all():
            raise PacketError("body_poses contains NaN/Inf")
        if np.abs(bp[:, :3]).max() > max_abs_pos_m:
            raise PacketError("body_poses position out of range")
        if (np.linalg.norm(bp[:, 3:], axis=1) < 1e-6).any():
            raise PacketError("body_poses has a zero quaternion")
    cs = int(_scalar(d, "coordinate_space", 0))
    if cs not in COORDINATE_SPACES:
        raise PacketError(f"unknown coordinate_space {cs}")
    return SkeletonFrame(
        body_poses=bp,
        frame_seq=int(_scalar(d, "frame_seq")),
        sample_t_ns=int(_scalar(d, "sample_t_ns", 0)),
        mono_ns=int(_scalar(d, "mono_ns", 0)),
        coordinate_space=cs,
        tracking_valid=tracking_valid,
    )


def encode_skeleton(body_poses: np.ndarray, frame_seq: int, *, sample_t_ns: int = 0,
                    mono_ns: int = 0, coordinate_space: int = 1, tracking_valid: bool = True,
                    grips: tuple[float, float] | None = None,
                    topic: bytes = SKELETON_TOPIC) -> bytes:
    """Skeleton packet as holodeploy-rs (operator_xr, ``mode: holomotion``) publishes it."""
    payload = {
        "body_poses": np.asarray(body_poses, np.float32).reshape(NUM_BODY_JOINTS, 7),
        "frame_seq": np.asarray([frame_seq], np.int64),
        "sample_t_ns": np.asarray([sample_t_ns], np.int64),
        "mono_ns": np.asarray([mono_ns], np.int64),
        "coordinate_space": np.asarray([coordinate_space], np.uint8),
        "tracking_valid": np.asarray([1 if tracking_valid else 0], np.uint8),
    }
    if grips is not None:
        payload["grip_left"] = np.asarray([grips[0]], np.float32)
        payload["grip_right"] = np.asarray([grips[1]], np.float32)
    return pack_message(payload, topic)


def encode_reference(qpos: np.ndarray, frame_index: int, *, timestamp_realtime: float,
                     timestamp_monotonic: float, retarget_ms: float, source_frame_seq: int,
                     source_age_ms: float, topic: bytes = REFERENCE_TOPIC) -> bytes:
    """``reference_qpos`` packet as ``zmq_reference`` (hd-app) consumes it."""
    return pack_message({
        "reference_qpos": np.asarray(qpos, np.float32).reshape(QPOS_DIM),
        "frame_index": np.asarray([frame_index], np.int64),
        "timestamp_realtime": np.asarray([timestamp_realtime], np.float64),
        "timestamp_monotonic": np.asarray([timestamp_monotonic], np.float64),
        "retarget_ms": np.asarray([retarget_ms], np.float64),
        "source_frame_seq": np.asarray([source_frame_seq], np.int64),
        "source_age_ms": np.asarray([source_age_ms], np.float64),
    }, topic)
