#!/usr/bin/env python
"""Summarise a HoloMotion (`holomotion_motion`) episode: upright, tracking, latency.

    .venv/bin/python scripts/holomotion_sim_report.py ~/holodeploy_data/episodes_sim_holomotion/<id> [--json]

Reports over the ACTIVE ticks: duration, fall (min pelvis height / max tilt),
joint tracking error |q - q_ref(current row)| (mean / p95 / max, per group, and
the arms during the clip; ticks without a reference window are skipped), root height
error, reference-freeze ticks, RoPE resets
and the controller's ONNX Runtime + total step latency (mean / p50 / p99 / max).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from holodeploy.collection.recorder import load_episode  # noqa: E402

GROUPS = {"legs": slice(0, 12), "waist": slice(12, 15), "arms": slice(15, 29)}


def tilt(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    # angle between body z and world z
    return np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))


def stats(v: np.ndarray) -> dict:
    v = np.asarray(v, float).reshape(-1)
    return {"mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "max": float(v.max())}


def report(ep: Path) -> dict:
    _, a = load_episode(ep)
    act = np.asarray(a["fsm"]).reshape(-1) == 4
    if not act.any():
        raise SystemExit(f"{ep}: no ACTIVE ticks")
    q = np.asarray(a["state/q"])[act]
    ref = np.asarray(a["command/joint_reference"])[act][:, 1, :]  # current row
    root_ref = np.asarray(a["command/root_reference"])[act][:, 1, :]
    pos = np.asarray(a["state/base_pos"])[act]
    quat = np.asarray(a["state/base_quat"])[act]
    # live sources send no window while (re)priming: those ticks have no reference
    has = np.isfinite(ref).all(axis=1) & np.isfinite(root_ref).all(axis=1)
    if not has.any():
        raise SystemExit(f"{ep}: no ACTIVE tick with a reference window")
    err = np.abs(q - ref)[has]
    out = {
        "episode": ep.name,
        "active_s": float(act.sum() / 50.0),
        "min_pelvis_z": float(pos[:, 2].min()),
        "max_tilt_rad": float(tilt(quat).max()),
        "fell": bool(pos[:, 2].min() < 0.45 or tilt(quat).max() > 0.8),
        "joint_err_rad": stats(err),
        "joint_err_by_group_mean": {g: float(err[:, s].mean()) for g, s in GROUPS.items()},
        "joint_err_by_group_max": {g: float(err[:, s].max()) for g, s in GROUPS.items()},
        "root_height_err_m": stats(np.abs(pos[has, 2] - root_ref[has, 2])),
        "no_window_ticks": int((~has).sum()),
        "reference_stale_ticks": int(np.asarray(a["controller/reference_stale"])[act].sum()),
        "rope_resets": int(np.asarray(a["controller/rope_resets"])[act].max()),
        "inference_ms": stats(np.asarray(a["controller/inference_s"])[act] * 1e3),
        "step_ms": stats(np.asarray(a["controller/step_total_s"])[act] * 1e3),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    for e in args.episodes:
        r = report(Path(e).expanduser())
        if args.json:
            print(json.dumps(r))
            continue
        je, inf, st = r["joint_err_rad"], r["inference_ms"], r["step_ms"]
        print(f"{r['episode']}: active {r['active_s']:.1f} s, fell={r['fell']} "
              f"(min pelvis z {r['min_pelvis_z']:.3f} m, max tilt {r['max_tilt_rad']:.3f} rad)")
        print(f"  joint |q - q_ref|: mean {je['mean']:.4f} p95 {je['p95']:.4f} max {je['max']:.4f} rad; "
              + ", ".join(f"{g} {v:.4f}/{r['joint_err_by_group_max'][g]:.3f}"
                          for g, v in r["joint_err_by_group_mean"].items()) + " (mean/max)")
        print(f"  root height err: mean {r['root_height_err_m']['mean']:.4f} max {r['root_height_err_m']['max']:.4f} m; "
              f"stale ticks {r['reference_stale_ticks']} (no window {r['no_window_ticks']}), RoPE resets {r['rope_resets']}")
        print(f"  inference: mean {inf['mean']:.2f} p50 {inf['p50']:.2f} p99 {inf['p99']:.2f} max {inf['max']:.2f} ms; "
              f"step: mean {st['mean']:.2f} p99 {st['p99']:.2f} max {st['max']:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
