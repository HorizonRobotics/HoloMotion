"""Fake HoloMotion Operator: writes the `xr_service` shared-memory state file.

Stands in for HoloMotion's ``xr_service`` (Operator headset link) when testing
``holodeploy-guard``'s PICO e-stop (``guard.pico_estop``) without a headset. The format is
copied from ``holomotion_operator_ros2/xr_ipc.py`` (state channel, layout version 1;
not imported at runtime):

* header ``<IIQQII``: magic 0x53524D48 ("HMRS"), version 1, seqlock sequence (odd
  while writing), heartbeat (CLOCK_MONOTONIC ns, 0 = stopped), writer pid, writer
  status (0 running, 1 stopped cleanly);
* payload ``<qQII 8f 168f BB2x 182f 182f`` (stamp_ns, body_seq, flags, buttons,
  analog, body poses, hand flags, hands), then the zlib CRC32 of the payload.

Like the service it publishes every 5 ms (200 Hz): a new snapshot (seqlock + CRC)
only when something changed, the heartbeat on every step. The e-stop is the vendor
bit R3 (``BUTTON_RIGHT_AXIS_CLICK``); the real service holds it for 1.0 s after a
dual stick click (``controller_remap.ESTOP_PULSE_SEC``).

    python scripts/fake_operator_shm.py --duration 20 --press-at 5 --press-at 12
    python scripts/fake_operator_shm.py --interactive        # Enter = 1 s R3 pulse
    python scripts/fake_operator_shm.py --stuck-at 3          # R3 held from 3 s on
    python scripts/fake_operator_shm.py --crash-at 8          # stop beating (no clean stop)
    python scripts/fake_operator_shm.py --grip-period 2       # triggers/grips wave 0..1 (hand grip
                                                              # tests; new snapshot every step)

Default path: ``$OPERATOR_XR_STATE_PATH`` or ``/dev/shm/holomotion_operator_xr_state``
(the real one: do not run this next to a real ``xr_service``).
"""

from __future__ import annotations

import argparse
import mmap
import os
import select
import struct
import sys
import time
import zlib

DEFAULT_STATE_PATH = "/dev/shm/holomotion_operator_xr_state"
MAGIC_STATE = 0x53524D48
VERSION = 1
BODY_JOINTS = 24
HAND_JOINTS = 26
POSE_WIDTH = 7

HEADER = struct.Struct("<IIQQII")
SEQ_OFFSET = 8
HEARTBEAT_OFFSET = 16
PID_OFFSET = 24
STATUS_OFFSET = 28
WRITER_RUNNING = 0
WRITER_STOPPED_CLEANLY = 1
PAYLOAD = struct.Struct(
    "<qQII"
    "8f"
    f"{BODY_JOINTS * POSE_WIDTH}f"
    "BB2x"
    f"{HAND_JOINTS * POSE_WIDTH}f"
    f"{HAND_JOINTS * POSE_WIDTH}f"
)
CRC = struct.Struct("<I")
U64 = struct.Struct("<Q")
PAYLOAD_OFFSET = HEADER.size
STATE_SIZE = PAYLOAD_OFFSET + PAYLOAD.size + CRC.size  # 2224

FLAG_HAS_FRAME = 1 << 0
FLAG_STALLED = 1 << 1
FLAG_TELEOP_EXIT = 1 << 2
FLAG_LINK_DOWN = 1 << 3

BUTTONS = {
    "L3": 1 << 0,
    "X": 1 << 1,
    "A": 1 << 2,
    "R3": 1 << 3,
    "B": 1 << 4,
    "Y": 1 << 5,
    "left_menu": 1 << 6,
    "right_menu": 1 << 7,
}
ESTOP_PULSE_SEC = 1.0
PUBLISH_PERIOD_SEC = 0.005

_IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def pack_payload(stamp_ns: int, body_seq: int, flags: int, buttons: int,
                 analog: tuple[float, ...] = (0.0,) * 8) -> bytes:
    """One state payload: identity poses, hands inactive; sticks/triggers/grips = `analog`
    (`lx, ly, rx, ry, left_trigger, right_trigger, left_grip, right_grip`)."""
    return PAYLOAD.pack(
        int(stamp_ns),
        int(body_seq),
        int(flags),
        int(buttons),
        *(float(a) for a in analog),
        *(_IDENTITY * BODY_JOINTS),
        0,
        0,
        *(_IDENTITY * HAND_JOINTS),
        *(_IDENTITY * HAND_JOINTS),
    )


class StateWriter:
    """``xr_ipc.StateWriter``: map the file and write it in place (same inode)."""

    def __init__(self, path: str) -> None:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(fd).st_size != STATE_SIZE:
                os.ftruncate(fd, STATE_SIZE)
            self.buf = mmap.mmap(fd, STATE_SIZE)
        finally:
            os.close(fd)
        magic, version = struct.unpack_from("<II", self.buf, 0)
        if (magic, version) != (MAGIC_STATE, VERSION):
            self.buf[:] = bytes(STATE_SIZE)
            struct.pack_into("<II", self.buf, 0, MAGIC_STATE, VERSION)
        struct.pack_into("<I", self.buf, PID_OFFSET, os.getpid())
        struct.pack_into("<I", self.buf, STATUS_OFFSET, WRITER_RUNNING)
        self.seq = U64.unpack_from(self.buf, SEQ_OFFSET)[0]
        if self.seq % 2:
            self.seq += 1

    def write(self, payload: bytes) -> None:
        self.seq += 1
        U64.pack_into(self.buf, SEQ_OFFSET, self.seq)
        end = PAYLOAD_OFFSET + len(payload)
        self.buf[PAYLOAD_OFFSET:end] = payload
        CRC.pack_into(self.buf, end, zlib.crc32(payload))
        self.seq += 1
        U64.pack_into(self.buf, SEQ_OFFSET, self.seq)

    def heartbeat(self, now_ns: int | None = None) -> None:
        U64.pack_into(self.buf, HEARTBEAT_OFFSET, time.monotonic_ns() if now_ns is None else int(now_ns))

    def close(self, *, clean: bool) -> None:
        if clean:
            struct.pack_into("<I", self.buf, STATUS_OFFSET, WRITER_STOPPED_CLEANLY)
        U64.pack_into(self.buf, HEARTBEAT_OFFSET, 0)
        self.buf.close()


def grip_wave(t: float, period: float) -> tuple[float, ...]:
    """Triggers + grips in [0, 1]: left 0.5 - 0.5 cos(2 pi t / period), right a quarter period later."""
    import math

    left = 0.5 - 0.5 * math.cos(2 * math.pi * t / period)
    right = 0.5 - 0.5 * math.cos(2 * math.pi * (t / period - 0.25))
    return (0.0, 0.0, 0.0, 0.0, left, right, left, right)


def estop_held(t: float, presses: list[float], press_for: float, stuck_at: float | None) -> bool:
    if stuck_at is not None and t >= stuck_at:
        return True
    return any(p <= t < p + press_for for p in presses)


def _stdin_enter() -> bool:
    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    if ready:
        sys.stdin.readline()
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", default=os.environ.get("OPERATOR_XR_STATE_PATH") or DEFAULT_STATE_PATH)
    ap.add_argument("--rate", type=float, default=1.0 / PUBLISH_PERIOD_SEC, help="publish rate [Hz] (200)")
    ap.add_argument("--duration", type=float, default=None, help="seconds (default: until Ctrl-C)")
    ap.add_argument("--press-at", type=float, action="append", default=[], help="R3 pulse start [s] (repeatable)")
    ap.add_argument("--press-for", type=float, default=ESTOP_PULSE_SEC, help="pulse length [s] (1.0)")
    ap.add_argument("--stuck-at", type=float, default=None, help="hold the e-stop bit from this time on")
    ap.add_argument("--crash-at", type=float, default=None, help="stop beating without a clean stop")
    ap.add_argument("--button", default="R3", choices=sorted(BUTTONS), help="bit the press sets (R3)")
    ap.add_argument("--interactive", action="store_true", help="Enter on stdin = one pulse")
    ap.add_argument("--grip-period", type=float, default=0.0,
                    help="> 0: triggers/grips follow a 0..1 cosine of this period [s]")
    args = ap.parse_args(argv)

    bit = BUTTONS[args.button]
    period = 1.0 / args.rate
    writer = StateWriter(args.path)
    print(f"fake Operator: {args.path} pid {os.getpid()} at {args.rate:.0f} Hz", flush=True)
    t0 = time.monotonic()
    presses = list(args.press_at)
    body_seq = 0
    last = None
    clean = True
    try:
        while True:
            now = time.monotonic()
            t = now - t0
            if args.duration is not None and t >= args.duration:
                break
            if args.crash_at is not None and t >= args.crash_at:
                print(f"t={t:.2f}s: crash (heartbeat frozen, status running)", flush=True)
                clean = False
                writer.buf.close()
                return 0
            if args.interactive and _stdin_enter():
                presses.append(t)
                print(f"t={t:.2f}s: {args.button} pulse", flush=True)
            buttons = bit if estop_held(t, presses, args.press_for, args.stuck_at) else 0
            analog = grip_wave(t, args.grip_period) if args.grip_period > 0 else (0.0,) * 8
            state = (FLAG_HAS_FRAME, buttons, analog)
            if state != last:
                body_seq += 1
                writer.write(pack_payload(time.monotonic_ns(), body_seq, FLAG_HAS_FRAME, buttons, analog))
                if last is not None and buttons != last[1]:
                    print(f"t={t:.2f}s: buttons=0x{buttons:02x} seq={writer.seq}", flush=True)
                last = state
            writer.heartbeat()
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        if clean:
            writer.close(clean=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
