#!/usr/bin/env python
"""Replay a HoloMotion motion clip npz as a live 50 Hz `reference_qpos` ZMQ stream.

Wire format = HoloMotion v1.4.1 `reference_transport.py` (`BestEffortReferencePublisher`,
also read by the Thor `v14_reference_bridge`): one ZMQ frame per pose

    topic (b"reference_qpos") + 1280-byte NUL-padded JSON header
    {"v":1,"endian":"le","count":1,"fields":[{"name","dtype","shape"}, ...]}
    + raw little-endian arrays in field order

with `reference_qpos` f32[36] (root pos xyz, root quat wxyz, 29 dof URDF order),
`frame_index` i64[1], `timestamp_realtime` / `timestamp_monotonic` f64[1],
`timestamp_ns` i64[1], `source_timestamp_*`, `pico_dt` / `pico_fps` f32[1].

Input: the `holomotion_clip` npz (`ref_dof_pos` [T,29], `ref_global_translation`
[T,Nb,3], `ref_global_rotation_quat` [T,Nb,4] xyzw; scripts/holomotion_make_clip.py).

    .venv/bin/python scripts/holomotion_zmq_publish.py ~/holodeploy_data/holomotion_clips/arm_wave.npz \\
        --endpoint tcp://127.0.0.1:6002 --lead-in 4 [--loop] [--drop-rate 0.02] \\
        [--jitter-ms 5] [--pause-at 10 --pause-s 1.0]

Fault injection: `--drop-rate` skips frames (frame_index still advances, like lost
packets), `--jitter-ms` delays each send by U(0, jitter) ms without shifting the 50 Hz
schedule, `--pause-at T --pause-s D` stops sending for D s at stream time T (the frame
index keeps advancing with time unless `--pause-freeze-index`).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

HEADER_SIZE = 1280
TOPIC = b"reference_qpos"
_DTYPES = {np.dtype(np.float32): "f32", np.dtype(np.float64): "f64", np.dtype(np.int32): "i32",
           np.dtype(np.int64): "i64", np.dtype(np.uint8): "u8", np.dtype(np.bool_): "bool"}


def pack_numpy_message(payload: dict, topic: bytes = TOPIC, version: int = 1) -> bytes:
    """Same packing as HoloMotion `reference_transport.pack_numpy_message`."""
    fields, data = [], []
    for key, value in payload.items():
        value = np.ascontiguousarray(value)
        name = _DTYPES.get(value.dtype)
        if name is None:
            value, name = value.astype(np.float32), "f32"
        value = value.astype(value.dtype.newbyteorder("<"), copy=False)
        fields.append({"name": key, "dtype": name, "shape": list(value.shape)})
        data.append(value.tobytes())
    header = json.dumps({"v": int(version), "endian": "le", "count": 1, "fields": fields},
                        separators=(",", ":")).encode()
    if len(header) > HEADER_SIZE:
        raise ValueError(f"header too large: {len(header)} > {HEADER_SIZE}")
    return topic + header.ljust(HEADER_SIZE, b"\x00") + b"".join(data)


def load_clip(path: Path) -> tuple[np.ndarray, float]:
    """qpos rows [T, 36] = root pos, root quat wxyz, dof (float32) and the clip fps."""
    a = np.load(path)
    dof = np.asarray(a["ref_dof_pos"], np.float64)
    pos = np.asarray(a["ref_global_translation"], np.float64)[:, 0, :]
    xyzw = np.asarray(a["ref_global_rotation_quat"], np.float64)[:, 0, :]
    if dof.ndim != 2 or dof.shape[1] != 29:
        raise SystemExit(f"{path}: ref_dof_pos must be T x 29, got {dof.shape}")
    wxyz = xyzw[:, [3, 0, 1, 2]]
    wxyz /= np.linalg.norm(wxyz, axis=1, keepdims=True)
    qpos = np.concatenate([pos, wxyz, dof], axis=1).astype(np.float32)
    if not np.isfinite(qpos).all():
        raise SystemExit(f"{path}: non-finite values")
    fps = float(np.asarray(a["fps"]).reshape(-1)[0]) if "fps" in a else 50.0
    return qpos, fps


def message(qpos: np.ndarray, frame_index: int, fps: float, topic: bytes) -> bytes:
    now_rt, now_mono, now_ns = time.time(), time.monotonic(), time.time_ns()
    return pack_numpy_message({
        "reference_qpos": np.asarray(qpos, np.float32),
        "frame_index": np.asarray([frame_index], np.int64),
        "timestamp_realtime": np.asarray([now_rt], np.float64),
        "timestamp_monotonic": np.asarray([now_mono], np.float64),
        "timestamp_ns": np.asarray([now_ns], np.int64),
        "source_timestamp_realtime": np.asarray([now_rt], np.float64),
        "source_timestamp_monotonic": np.asarray([now_mono], np.float64),
        "source_timestamp_ns": np.asarray([now_ns], np.int64),
        "pico_dt": np.asarray([1.0 / fps], np.float32),
        "pico_fps": np.asarray([fps], np.float32),
    }, topic=topic)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    ap.add_argument("--endpoint", default="tcp://*:6002")
    ap.add_argument("--mode", choices=["bind", "connect"], default="bind")
    ap.add_argument("--topic", default=TOPIC.decode())
    ap.add_argument("--fps", type=float, default=None, help="publish rate (default: clip fps)")
    ap.add_argument("--lead-in", type=float, default=0.0, help="publish frame 0 for this many seconds first")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--hold-end", type=float, default=0.0, help="publish the last frame for this many seconds")
    ap.add_argument("--drop-rate", type=float, default=0.0, help="probability to skip a frame")
    ap.add_argument("--jitter-ms", type=float, default=0.0, help="random extra send delay U(0, jitter)")
    ap.add_argument("--pause-at", type=float, default=None, help="stream time (s) to pause sending")
    ap.add_argument("--pause-s", type=float, default=1.0)
    ap.add_argument("--pause-freeze-index", action="store_true", help="frame index does not advance while paused")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    import zmq

    qpos, clip_fps = load_clip(args.clip.expanduser())
    fps = args.fps or clip_fps
    rng = random.Random(args.seed)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, 1000)
    sock.setsockopt(zmq.LINGER, 0)
    (sock.bind if args.mode == "bind" else sock.connect)(args.endpoint)
    topic = args.topic.encode()

    lead = int(round(args.lead_in * fps))
    hold = int(round(args.hold_end * fps))
    n = len(qpos)
    period = 1.0 / fps
    t0 = time.monotonic() + 0.2  # let subscribers connect
    k = 0              # schedule tick
    index = args.start_index
    sent = dropped = 0
    paused_ticks = 0
    if not args.quiet:
        print(f"[zmq_publish] {args.clip.name}: {n} frames @ {fps:g} Hz on {args.mode} {args.endpoint}, "
              f"lead-in {lead}, loop {args.loop}", flush=True)
    try:
        while True:
            t = k * period
            if args.duration is not None and t >= args.duration:
                break
            pausing = args.pause_at is not None and args.pause_at <= t < args.pause_at + args.pause_s
            if pausing and args.pause_freeze_index:
                paused_ticks += 1
            clip_k = k - paused_ticks - lead
            if clip_k >= n + hold and not args.loop:
                break
            row = qpos[clip_k % n] if args.loop and clip_k >= 0 else qpos[min(max(clip_k, 0), n - 1)]
            deadline = t0 + t + (rng.uniform(0.0, args.jitter_ms) * 1e-3 if args.jitter_ms > 0 else 0.0)
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            if not pausing:
                if args.drop_rate > 0 and rng.random() < args.drop_rate:
                    dropped += 1
                else:
                    sock.send(message(row, index, fps, topic))
                    sent += 1
            if not (pausing and args.pause_freeze_index):
                index += 1
            k += 1
            if not args.quiet and k % int(5 * fps) == 0:
                print(f"[zmq_publish] t={t:6.1f}s index={index} sent={sent} dropped={dropped}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if not args.quiet:
            print(f"[zmq_publish] done: sent={sent} dropped={dropped} last_index={index - 1}", flush=True)
        sock.close(0)
        ctx.term()


if __name__ == "__main__":
    main()
