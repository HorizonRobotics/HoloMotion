#!/usr/bin/env python3
"""Timing statistics of recorded episodes (GPU-contention stress test).

Reads the control-rate chunks (``ticks_*.npz``, keys ``group/field``, see
``contracts/episode_schema.md``) of one or many episode directories -- or of
directories containing episode directories -- and prints
count / mean / p50 / p99 / p99.9 / max (milliseconds) for:

* loop step time         -- any recorded ``loop|runtime|timing/...step...`` key (or ``--loop-key``)
* loop period            -- diff of ``t_ns`` between consecutive ticks
* controller step total  -- ``controller/step_total_s``
* inference              -- ``controller/inference_s`` (+ ``encoder_s`` / ``decoder_s``)
* planner sync in step   -- ``controller/planner_sync_s``
* planner latency        -- ``controller/planner_run_latency_s`` / ``planner_run_s``, one
                            sample per planner run (each increment of ``controller/planner_runs``)

Controller telemetry is only recorded while ACTIVE. Usage::

    .venv/bin/python scripts/analyze_timing.py ~/holodeploy_data/episodes/2026*  [--per-episode]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

LOOP_KEY_RE = re.compile(r"^(loop|runtime|timing)/.*step.*$")


def find_episodes(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        p = p.expanduser()
        if any(p.glob("ticks_*.npz")):
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(d.parent for d in p.rglob("ticks_000000.npz")))
        else:
            print(f"warning: {p}: no ticks_*.npz", file=sys.stderr)
    return sorted(set(out))


def load_episode(d: Path) -> dict[str, np.ndarray]:
    """Concatenate all chunks; keys missing in a chunk are NaN / 0 filled."""
    chunks = []
    for f in sorted(d.glob("ticks_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            chunks.append({k: z[k] for k in z.files})
    keys = sorted({k for c in chunks for k in c})
    out: dict[str, np.ndarray] = {}
    for k in keys:
        parts = []
        for c in chunks:
            n = len(next(iter(c.values())))
            if k in c:
                parts.append(c[k])
            else:
                ref = next(ch[k] for ch in chunks if k in ch)
                fill = np.nan if ref.dtype.kind == "f" else 0
                parts.append(np.full((n,) + ref.shape[1:], fill, dtype=ref.dtype))
        try:
            out[k] = np.concatenate(parts)
        except ValueError:  # variable trailing shape across chunks: skip (not a timing key)
            pass
    return out


def seconds(ep: dict[str, np.ndarray], key: str) -> np.ndarray:
    a = ep.get(key)
    if a is None or a.ndim != 1 or a.dtype.kind not in "fiu":
        return np.empty(0)
    a = a.astype(np.float64)
    return a[np.isfinite(a)]


def loop_step(ep: dict[str, np.ndarray], key: str | None) -> tuple[str, np.ndarray]:
    keys = [key] if key else sorted(k for k in ep if LOOP_KEY_RE.match(k))
    for k in keys:
        v = seconds(ep, k)
        if v.size:
            scale = 1e-3 if k.endswith("_ms") else 1e-9 if k.endswith("_ns") else 1.0
            return k, v * scale
    return "", np.empty(0)


def loop_period(ep: dict[str, np.ndarray]) -> np.ndarray:
    t = ep.get("t_ns")
    if t is None or t.size < 2:
        return np.empty(0)
    return np.diff(t.astype(np.int64)).astype(np.float64) * 1e-9


def planner_runs(ep: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(latency_s, run_s): one sample per increment of controller/planner_runs.

    The first recorded row is only the baseline (its run may predate the episode).
    """
    runs = ep.get("controller/planner_runs")
    lat = ep.get("controller/planner_run_latency_s")
    if runs is None or lat is None:
        return np.empty(0), np.empty(0)
    run_s = ep.get("controller/planner_run_s", np.full(lat.shape, np.nan))
    valid = np.isfinite(lat.astype(np.float64))
    idx = np.flatnonzero(valid)
    if idx.size < 2:
        return np.empty(0), np.empty(0)
    r = runs[idx].astype(np.int64)
    new = idx[1:][np.diff(r) > 0]
    skipped = int(np.sum(np.maximum(np.diff(r) - 1, 0)))
    if skipped:
        print(f"  note: {skipped} planner runs completed between two ticks (only the latest is recorded)",
              file=sys.stderr)
    return lat[new].astype(np.float64), run_s[new].astype(np.float64)


def fmt_stats(name: str, s: np.ndarray) -> str:
    s = s[np.isfinite(s)]
    if s.size == 0:
        return f"  {name:<28} {'-':>7}   (not recorded)"
    ms = s * 1e3
    p50, p99, p999 = np.percentile(ms, [50, 99, 99.9])
    return (f"  {name:<28} {ms.size:>7}  {ms.mean():>8.3f}  {p50:>8.3f}  {p99:>8.3f}  "
            f"{p999:>8.3f}  {ms.max():>8.3f}")


HEADER = f"  {'metric':<28} {'count':>7}  {'mean':>8}  {'p50':>8}  {'p99':>8}  {'p99.9':>8}  {'max':>8}   [ms]"


def collect(eps: list[dict[str, np.ndarray]], loop_key: str | None) -> list[tuple[str, np.ndarray]]:
    def cat(f):
        parts = [f(e) for e in eps]
        return np.concatenate(parts) if parts else np.empty(0)

    lk = next((k for k, v in (loop_step(e, loop_key) for e in eps) if v.size), "")
    pl = [planner_runs(e) for e in eps]
    return [
        (f"loop step ({lk})" if lk else "loop step", cat(lambda e: loop_step(e, loop_key)[1])),
        ("loop period (t_ns diff)", cat(loop_period)),
        ("controller step total", cat(lambda e: seconds(e, "controller/step_total_s"))),
        ("inference (enc+dec)", cat(lambda e: seconds(e, "controller/inference_s"))),
        ("  encoder", cat(lambda e: seconds(e, "controller/encoder_s"))),
        ("  decoder", cat(lambda e: seconds(e, "controller/decoder_s"))),
        ("planner sync in step", cat(lambda e: seconds(e, "controller/planner_sync_s"))),
        ("planner latency (per run)", np.concatenate([p[0] for p in pl]) if pl else np.empty(0)),
        ("planner inference (per run)", np.concatenate([p[1] for p in pl]) if pl else np.empty(0)),
    ]


def report(title: str, eps: list[dict[str, np.ndarray]], loop_key: str | None) -> None:
    print(title)
    print(HEADER)
    for name, s in collect(eps, loop_key):
        print(fmt_stats(name, s))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="episode dirs or roots containing episode dirs")
    ap.add_argument("--per-episode", action="store_true", help="also print one table per episode")
    ap.add_argument("--loop-key", help="tick key holding the loop step time (suffix _s/_ms/_ns)")
    a = ap.parse_args(argv)
    dirs = find_episodes(a.paths)
    if not dirs:
        print("no episodes found", file=sys.stderr)
        return 1
    eps = []
    for d in dirs:
        ep = load_episode(d)
        eps.append(ep)
        if a.per_episode:
            report(f"{d}  ({len(ep.get('t_ns', []))} ticks)", [ep], a.loop_key)
            print()
    total = sum(len(e.get("t_ns", [])) for e in eps)
    report(f"all: {len(eps)} episode(s), {total} ticks", eps, a.loop_key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
