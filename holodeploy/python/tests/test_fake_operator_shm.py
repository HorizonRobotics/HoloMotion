"""scripts/fake_operator_shm.py: the HoloMotion Operator state-file stand-in used to
bench-test holodeploy-guard's PICO e-stop (layout cross-checked against HoloMotion's
xr_ipc.py golden files in rust/crates/hd-guard/tests/fixtures/operator_xr)."""

from __future__ import annotations

import importlib.util
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "rust/crates/hd-guard/tests/fixtures/operator_xr"


def _load():
    spec = importlib.util.spec_from_file_location("fake_operator_shm", ROOT / "scripts/fake_operator_shm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_layout_matches_xr_ipc_golden_files():
    m = _load()
    assert m.STATE_SIZE == 2224
    golden = (FIXTURES / "xr_state_idle.bin").read_bytes()
    assert len(golden) == m.STATE_SIZE
    magic, version, seq, hb, pid, status = m.HEADER.unpack_from(golden, 0)
    assert (magic, version, seq, status) == (m.MAGIC_STATE, m.VERSION, 2, 0)
    payload = golden[m.PAYLOAD_OFFSET : m.PAYLOAD_OFFSET + m.PAYLOAD.size]
    assert zlib.crc32(payload) == struct.unpack_from("<I", golden, m.STATE_SIZE - 4)[0]
    stamp, body_seq, flags, buttons = m.PAYLOAD.unpack(payload)[:4]
    assert (stamp, body_seq, flags, buttons) == (1_000_000_123, 7, m.FLAG_HAS_FRAME, 0)


def test_writer_pulse_and_clean_stop(tmp_path):
    m = _load()
    path = tmp_path / "xr_state"
    assert m.main(["--path", str(path), "--duration", "0.2", "--press-at", "0.0", "--press-for", "10"]) == 0
    data = path.read_bytes()
    assert len(data) == m.STATE_SIZE
    magic, version, seq, hb, pid, status = m.HEADER.unpack_from(data, 0)
    assert (magic, version, hb, status) == (m.MAGIC_STATE, m.VERSION, 0, m.WRITER_STOPPED_CLEANLY)
    assert seq == 2, "one snapshot: the buttons never changed"
    payload = data[m.PAYLOAD_OFFSET : m.PAYLOAD_OFFSET + m.PAYLOAD.size]
    assert zlib.crc32(payload) == struct.unpack_from("<I", data, m.STATE_SIZE - 4)[0]
    assert m.PAYLOAD.unpack(payload)[3] == m.BUTTONS["R3"]


def test_estop_held_schedule():
    m = _load()
    assert m.estop_held(1.5, [1.0], 1.0, None)
    assert not m.estop_held(2.0, [1.0], 1.0, None)
    assert m.estop_held(9.0, [], 1.0, 3.0)
