#!/usr/bin/env python
"""Benchmark HoloRetarget for the sidecar on this machine (GPU required).

    HOLORETARGET_ROOT=<dir with holoretarget/> python scripts/retarget_bench.py \\
        python/tests/fixtures/retarget/stand_wave_squat_72hz.npz --seconds 60 --out /tmp/bench.npz \\
        [--compare other_machine.npz]

Deterministic input: tick k (50 Hz) retargets the newest fixture sample at t = k/50
(frame floor(k * rate / 50)), the fixture loops; HoloRetarget is reset once at the start.
The loop is paced at 50 Hz like the sidecar. Reports per-call latency (p50/p99/max),
process CPU %, GPU memory, startup / warm-up time and output sanity (finite, unit root
quaternion, joint limits, root height); `--out` stores the qpos of the first pass,
`--compare` prints the max abs difference against another machine's `--out`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from holodeploy.retarget.backend import HoloRetargetBackend  # noqa: E402
from holodeploy.retarget.cli import gpu_memory  # noqa: E402
from holodeploy.retarget.config import load_config  # noqa: E402

CFG = Path(__file__).resolve().parents[1] / "configs" / "retarget" / "holoretarget.yaml"


def stats(v) -> dict:
    v = np.asarray(v, float)
    return {"n": int(v.size), "mean": float(v.mean()), "p50": float(np.percentile(v, 50)),
            "p99": float(np.percentile(v, 99)), "max": float(v.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixture", type=Path)
    ap.add_argument("--config", type=Path, default=CFG)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--rate-hz", type=float, default=50.0)
    ap.add_argument("--no-pace", action="store_true", help="back-to-back calls (throughput)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    a = np.load(args.fixture)
    seq = np.asarray(a["body_poses"], np.float32)
    src_rate = float(a["rate_hz"])
    cfg = load_config(args.config)
    t_start = time.perf_counter()
    b = HoloRetargetBackend(cfg)
    b.warmup(cfg.warmup_iterations)
    startup_s = time.perf_counter() - t_start
    mem0 = gpu_memory(b.device, b.gpu_used0_mb)

    n_ticks = int(args.seconds * args.rate_hz)
    period = 1.0 / args.rate_hz
    one_pass = int(np.ceil(len(seq) / src_rate * args.rate_hz))
    first = []
    lat = []
    b.reset()
    cpu0, wall0 = time.process_time(), time.monotonic()
    nxt = time.monotonic()
    for k in range(n_ticks):
        if not args.no_pace:
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
            nxt += period
        i = int(np.floor(k * src_rate / args.rate_hz)) % len(seq)
        t = time.perf_counter()
        q = b.retarget(seq[i])
        lat.append((time.perf_counter() - t) * 1e3)
        if k < one_pass:
            first.append(q.copy())
    wall = time.monotonic() - wall0
    cpu = time.process_time() - cpu0
    Q = np.asarray(first, np.float64)
    dof = Q[:, 7:]
    norm = np.linalg.norm(Q[:, 3:7], axis=1)
    res = {
        "device": b.device, "holoretarget": b.module_path, "startup_s": startup_s,
        "startup": b.timing.__dict__, "ticks": n_ticks, "paced": not args.no_pace,
        "retarget_ms": stats(lat), "cpu_percent": 100 * cpu / wall, "gpu": gpu_memory(b.device, b.gpu_used0_mb),
        "gpu_after_warmup": mem0,
        "sanity": {
            "finite": bool(np.isfinite(Q).all()),
            "quat_norm_maxdev": float(np.abs(norm - 1).max()),
            "joint_limit_violations": int(((dof < b.q_lo - 1e-4) | (dof > b.q_hi + 1e-4)).sum()),
            "root_z_min": float(Q[:, 2].min()), "root_z_max": float(Q[:, 2].max()),
            "max_dof_step_rad": float(np.abs(np.diff(dof, axis=0)).max()),
        },
    }
    if args.out:
        np.savez(args.out, qpos=Q, fixture=str(args.fixture), device=b.device)
    if args.compare:
        other = np.load(args.compare)["qpos"]
        n = min(len(other), len(Q))
        d = np.abs(other[:n] - Q[:n])
        res["compare"] = {"file": str(args.compare), "frames": n, "max_abs": float(d.max()),
                          "max_abs_root_pos": float(d[:, :3].max()),
                          "max_abs_root_quat": float(d[:, 3:7].max()),
                          "max_abs_dof": float(d[:, 7:].max()),
                          "mean_abs_dof": float(d[:, 7:].mean())}
    txt = json.dumps(res, indent=2, default=float)
    print(txt)
    if args.json:
        args.json.write_text(txt)


if __name__ == "__main__":
    main()
