"""Per-tick target-step statistics of recorded ACTIVE ticks, per joint group.

The runtime's per-tick step clamp (`max_target_step_rad`) is OFF by default. While it
is off, every ACTIVE tick records `controller/step_max_<group>` (largest
|q_target(t) - q_target(t-1)| of the group, the first tick against the measured pose)
and `controller/step_clip_<group>` (joints above `step_stats_threshold_rad`, 0.35).
This script summarises them and shows what clamps at other thresholds would cut:

    python scripts/analyze_steps.py ~/holodeploy_data/episodes [more dirs...] [--thresholds 0.25,0.35,0.5,0.75]

Also works on older episodes without the step keys when `joint_cmd/q` was recorded
with the clamp off (it then recomputes the steps from `joint_cmd/q`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_timing import find_episodes, load_episode  # noqa: E402

GROUPS = ("legs", "waist", "arms")


def group_slices(n: int) -> dict[str, np.ndarray]:
    # G1 order: 12 leg joints, 3 waist, then arms (the runtime groups by joint name)
    idx = np.arange(n)
    return {"legs": idx[:12], "waist": idx[12:15], "arms": idx[15:]}


def steps_of(ep: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    fsm = ep.get("fsm")
    if fsm is None:
        return None
    act = np.asarray(fsm).reshape(-1) == 4
    if all(f"controller/step_max_{g}" in ep for g in GROUPS):
        return {g: np.asarray(ep[f"controller/step_max_{g}"], float).reshape(-1)[act] for g in GROUPS}
    if "joint_cmd/q" not in ep:
        return None
    q = np.asarray(ep["joint_cmd/q"], float)[act]
    if len(q) < 2:
        return None
    d = np.abs(np.diff(q, axis=0))
    return {g: d[:, sl].max(axis=1) for g, sl in group_slices(q.shape[1]).items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--thresholds", default="0.25,0.35,0.5,0.75,1.0")
    a = ap.parse_args(argv)
    thr = [float(x) for x in a.thresholds.split(",")]
    eps = find_episodes(a.paths)
    if not eps:
        print("no episodes found")
        return 1
    acc: dict[str, list[np.ndarray]] = {g: [] for g in GROUPS}
    used = 0
    for d in eps:
        s = steps_of(load_episode(d))
        if s is None:
            continue
        used += 1
        for g in GROUPS:
            acc[g].append(s[g])
    if not used:
        print("no ACTIVE ticks with step data")
        return 1
    print(f"{used} episode(s)")
    head = "  group    ticks     p50     p90     p99   p99.9     max [rad/tick] | " + " ".join(f">{t:<5}" for t in thr)
    print(head)
    for g in GROUPS:
        x = np.concatenate(acc[g]) if acc[g] else np.zeros(0)
        if not len(x):
            continue
        q = np.quantile(x, [0.5, 0.9, 0.99, 0.999])
        fr = " ".join(f"{(x > t).mean() * 100:5.1f}%" for t in thr)
        print(f"  {g:<6} {len(x):7d} {q[0]:7.3f} {q[1]:7.3f} {q[2]:7.3f} {q[3]:7.3f} {x.max():7.3f}             | {fr}")
    print("  (right: share of ACTIVE ticks where a clamp at that threshold would have acted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
