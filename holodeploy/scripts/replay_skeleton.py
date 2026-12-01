#!/usr/bin/env python
"""Publish a PICO skeleton sequence on the sidecar's skeleton stream (stand-in for
holodeploy-rs operator_xr `mode: holomotion`).

    .venv/bin/python scripts/replay_skeleton.py python/tests/fixtures/retarget/stand_wave_squat_72hz.npz \\
        --endpoint tcp://127.0.0.1:6003 --rate 72 --loop [--lead-in 2] [--drop-rate 0.05] \\
        [--pause-at 3 --pause-s 0.5] [--invalid-at 5 --invalid-s 0.5] [--no-mono]
    .venv/bin/python scripts/replay_skeleton.py --synthetic ...     # no file: synth motion

Packet (HoloMotion numpy-over-ZMQ, topic `body_poses`): body_poses f32[24,7] (pos xyz +
quat xyzw, raw Operator frame), frame_seq i64 (+1 per sent sample), sample_t_ns i64
(realtime ns), mono_ns i64 (CLOCK_MONOTONIC ns, 0 with --no-mono), coordinate_space u8,
tracking_valid u8, grip_left / grip_right f32.

Faults: --drop-rate skips samples (frame_seq still advances), --pause-at/--pause-s sends
nothing for a while (sidecar goes stale), --invalid-at/--invalid-s sends
tracking_valid=0 frames.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from holodeploy.retarget import synth  # noqa: E402
from holodeploy.retarget.wire import encode_skeleton  # noqa: E402


def load(path: Path | None, rate: float) -> tuple[np.ndarray, float]:
    if path is None:
        return synth.sequence(7.5, rate), rate
    a = np.load(path.expanduser())
    seq = np.asarray(a["body_poses"], np.float32)
    if seq.ndim != 3 or seq.shape[1:] != (24, 7):
        raise SystemExit(f"{path}: body_poses must be [T, 24, 7], got {seq.shape}")
    return seq, float(a["rate_hz"]) if "rate_hz" in a else rate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence", type=Path, nargs="?")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:6003")
    ap.add_argument("--mode", choices=["bind", "connect"], default="bind")
    ap.add_argument("--topic", default="body_poses")
    ap.add_argument("--rate", type=float, default=None, help="send rate (default: file rate, else 72)")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--lead-in", type=float, default=0.0, help="send frame 0 this long first")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--drop-rate", type=float, default=0.0)
    ap.add_argument("--pause-at", type=float, default=None)
    ap.add_argument("--pause-s", type=float, default=0.5)
    ap.add_argument("--invalid-at", type=float, default=None)
    ap.add_argument("--invalid-s", type=float, default=0.5)
    ap.add_argument("--coordinate-space", type=int, default=1)
    ap.add_argument("--no-mono", action="store_true", help="mono_ns = 0 (receive-time staleness)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    if args.sequence is None and not args.synthetic:
        ap.error("give a sequence npz or --synthetic")

    import zmq

    seq, file_rate = load(None if args.synthetic else args.sequence, args.rate or 72.0)
    rate = args.rate or file_rate
    n = len(seq)
    rng = random.Random(args.seed)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, 4)
    sock.setsockopt(zmq.LINGER, 0)
    (sock.bind if args.mode == "bind" else sock.connect)(args.endpoint)
    topic = args.topic.encode()
    lead = int(round(args.lead_in * rate))
    period = 1.0 / rate
    t0 = time.monotonic() + 0.3   # let subscribers connect
    k = sent = 0
    seq_no = 0
    if not args.quiet:
        print(f"[replay_skeleton] {n} frames @ {rate:g} Hz on {args.mode} {args.endpoint} "
              f"loop={args.loop}", flush=True)
    try:
        while True:
            t = k * period
            if args.duration is not None and t >= args.duration:
                break
            i = k - lead
            if i >= n and not args.loop:
                break
            row = seq[(i % n) if args.loop and i >= 0 else min(max(i, 0), n - 1)]
            delay = t0 + t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            paused = args.pause_at is not None and args.pause_at <= t < args.pause_at + args.pause_s
            invalid = args.invalid_at is not None and args.invalid_at <= t < args.invalid_at + args.invalid_s
            seq_no += 1
            if not paused and not (args.drop_rate > 0 and rng.random() < args.drop_rate):
                sock.send(encode_skeleton(
                    row, seq_no, sample_t_ns=time.time_ns(),
                    mono_ns=0 if args.no_mono else time.monotonic_ns(),
                    coordinate_space=args.coordinate_space, tracking_valid=not invalid,
                    grips=(0.0, 0.0), topic=topic))
                sent += 1
            k += 1
    except KeyboardInterrupt:
        pass
    finally:
        if not args.quiet:
            print(f"[replay_skeleton] done: sent={sent} last_frame_seq={seq_no}", flush=True)
        sock.close(0)
        ctx.term()


if __name__ == "__main__":
    main()
