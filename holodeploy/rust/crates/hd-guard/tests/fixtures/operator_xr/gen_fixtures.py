"""Regenerate the golden Operator XR state files with HoloMotion's own xr_ipc.py.

Run by hand, once, when the format changes (stdlib only; needs a HoloMotion checkout):

    python3 gen_fixtures.py rust/crates/hd-guard/tests/fixtures/operator_xr

Not used at test time: the Rust tests only read the committed .bin files.
"""

import importlib.util
import os
import struct
import sys
import tempfile

XR_IPC = os.path.expanduser(
    "~/ws/holomotion/deployment/packages/holomotion_operator_ros2/"
    "holomotion_operator_ros2/xr_ipc.py"
)
spec = importlib.util.spec_from_file_location("xr_ipc", XR_IPC)
m = importlib.util.module_from_spec(spec)
sys.modules["xr_ipc"] = m
spec.loader.exec_module(m)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
tmp = tempfile.mkdtemp()


def mk(name, writes, hb, stop=None):
    p = os.path.join(tmp, name + ".shm")
    w = m.StateWriter(p)
    for st in writes:
        w.write(st)
    w.heartbeat(hb)
    if stop == "clean":
        w.mark_stopped_cleanly()
    w._buf.flush()
    data = bytearray(open(p, "rb").read())
    assert len(data) == m.STATE_SIZE
    struct.pack_into("<I", data, 24, 4242)  # writer pid: reproducible
    open(os.path.join(out, name + ".bin"), "wb").write(bytes(data))


an = (0.1, -0.2, 0.3, -0.4, 0.5, 0.6, 0.7, 0.8)
idle = m.XrState(stamp_ns=1_000_000_123, body_seq=7, flags=m.FLAG_HAS_FRAME, buttons=0, analog=an)
r3 = m.XrState(
    stamp_ns=1_000_000_456, body_seq=8, flags=m.FLAG_HAS_FRAME,
    buttons=m.BUTTON_RIGHT_AXIS_CLICK, analog=an,
)
r3b = m.XrState(
    stamp_ns=1_000_000_789, body_seq=9,
    flags=m.FLAG_HAS_FRAME | m.FLAG_STALLED | m.FLAG_LINK_DOWN,
    buttons=m.BUTTON_RIGHT_AXIS_CLICK | m.BUTTON_A | m.BUTTON_LEFT_MENU,
    analog=an, left_hand_active=True,
)
mk("xr_state_idle", [idle], 5_000_000_000)
mk("xr_state_r3", [idle, r3], 5_000_000_000)
mk("xr_state_r3_flags", [idle, r3, r3b], 6_000_000_000)
mk("xr_state_stopped_clean", [idle], 5_000_000_000, stop="clean")
mk("xr_state_never_written", [], 5_000_000_000)
print("wrote", out, "STATE_SIZE", m.STATE_SIZE)
