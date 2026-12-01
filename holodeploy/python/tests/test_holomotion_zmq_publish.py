"""scripts/holomotion_zmq_publish.py: HoloMotion `reference_qpos` wire format + clip loading."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _mod():
    spec = importlib.util.spec_from_file_location("holomotion_zmq_publish", ROOT / "scripts/holomotion_zmq_publish.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _unpack(packet: bytes, topic: bytes) -> dict:
    """Independent decoder following HoloMotion `reference_transport.unpack_numpy_message`."""
    assert packet.startswith(topic)
    body = packet[len(topic):]
    header = json.loads(body[:1280].rstrip(b"\x00"))
    assert header["v"] == 1 and header["endian"] == "le" and header["count"] == 1
    dt = {"f32": "<f4", "f64": "<f8", "i32": "<i4", "i64": "<i8", "u8": "u1", "bool": "?"}
    out, off = {}, 1280
    for f in header["fields"]:
        d = np.dtype(dt[f["dtype"]])
        n = int(np.prod(f["shape"])) if f["shape"] else 1
        out[f["name"]] = np.frombuffer(body[off:off + n * d.itemsize], d).reshape(f["shape"])
        off += n * d.itemsize
    assert off == len(body)
    return out


def test_message_layout():
    m = _mod()
    q = np.arange(36, dtype=np.float32) * 0.01
    q[3:7] = [1, 0, 0, 0]
    pkt = m.message(q, 42, 50.0, b"reference_qpos")
    d = _unpack(pkt, b"reference_qpos")
    assert d["reference_qpos"].dtype == np.float32 and d["reference_qpos"].shape == (36,)
    np.testing.assert_array_equal(d["reference_qpos"], q)
    assert d["frame_index"].dtype == np.int64 and int(d["frame_index"][0]) == 42
    assert d["timestamp_realtime"].dtype == np.float64
    assert float(d["pico_fps"][0]) == 50.0
    with pytest.raises(ValueError):
        m.pack_numpy_message({f"field_{k:03d}_with_a_long_name": np.zeros(1) for k in range(40)})


def test_load_clip_xyzw_to_wxyz(tmp_path):
    m = _mod()
    t = 5
    np.savez(tmp_path / "c.npz",
             ref_dof_pos=np.tile(np.linspace(0, 1, 29, dtype=np.float32), (t, 1)),
             ref_global_translation=np.tile(np.array([[[0.1, 0.2, 0.75], [9, 9, 9]]], np.float32), (t, 1, 1)),
             ref_global_rotation_quat=np.tile(np.array([[[0, 0, 0.6, 0.8], [0, 0, 0, 1]]], np.float32), (t, 1, 1)),
             fps=np.array(50.0))
    q, fps = m.load_clip(tmp_path / "c.npz")
    assert q.shape == (t, 36) and q.dtype == np.float32 and fps == 50.0
    np.testing.assert_allclose(q[0, :7], [0.1, 0.2, 0.75, 0.8, 0, 0, 0.6], atol=1e-6)
    np.testing.assert_allclose(q[0, 7:], np.linspace(0, 1, 29), atol=1e-6)
