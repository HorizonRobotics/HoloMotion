#!/usr/bin/env python
"""A/B experiment: Python HoloRetarget sidecar (GPU) vs `holodeploy-retarget-rs` (Rust, CPU).

Two modes:

replay  Deterministic, offline. Recorded PICO skeleton frames (hd-collect MCAP
        `/teleop/body_poses`, or an npz with `body_poses` [N,24,7]) go frame by frame
        through the Python `HoloRetargeter` and `holodeploy-retarget-rs --replay` with the same
        call sequence (reset at the start and after tracking loss / gaps). Differences come
        from the implementation only. A Python run with 1e-6 input noise gives the
        self-consistency baseline (the IK is chaotic on hard input, see docs).
        Needs CUDA + warp + newton (e.g. .venv-retarget) and the release binary:

          .venv-retarget/bin/python scripts/retarget_ab.py replay --npz frames.npz \\
              --holoretarget-root ~/hd_deps/holoretarget --out ./retarget_ab

live    Shadow, online, passive. While the system runs with one implementation (primary,
        PUB on 6002, e.g. HOLODEPLOY_RETARGET_IMPL=python), start the other one as a shadow on
        the same skeleton stream (SUB 6003) publishing on a spare port (6102), record both
        reference streams and compare them. Nothing in the control path changes: the
        shadow only binds its own port. Needs pyzmq + numpy:

          .venv/bin/python scripts/retarget_ab.py live --shadow-impl rust --duration 120 \\
              --out ./retarget_ab_live

        `--shadow-impl python` (with --retarget-py) is the other arm (primary = rust).
        Run the same command with the primary's own implementation as shadow for the
        same-implementation baseline (two sidecars never tick in phase, so their
        warm-start histories differ; see docs).

Both modes write `report.json` (+ the raw streams as npz) into --out and print a summary
with a verdict against the thresholds below (exit 0 PASS, 1 FAIL, 2 usage / setup error).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

DEFAULT_CONFIG = ROOT / "configs/retarget/holoretarget.yaml"
DEFAULT_RUST_BIN = Path(os.environ.get("HOLODEPLOY_RETARGET_BIN", ROOT / "rust/target/release/holodeploy-retarget-rs"))
DOF_NAMES = (
    "l_hip_p", "l_hip_r", "l_hip_y", "l_knee", "l_ank_p", "l_ank_r",
    "r_hip_p", "r_hip_r", "r_hip_y", "r_knee", "r_ank_p", "r_ank_r",
    "waist_y", "waist_r", "waist_p",
    "l_sh_p", "l_sh_r", "l_sh_y", "l_elbow", "l_wr_r", "l_wr_p", "l_wr_y",
    "r_sh_p", "r_sh_r", "r_sh_y", "r_elbow", "r_wr_r", "r_wr_p", "r_wr_y",
)

# replay: implementation parity on identical call sequences
REPLAY_DOF_P99 = 1e-3      # rad, or <= 2x the Python self-noise p99 (chaotic stretches)
REPLAY_DOF_MAX = 1e-2      # rad, or <= 2x the Python self-noise max
REPLAY_ROOT_POS_MAX = 1e-3  # m
# live: behavioural equivalence of two free-running sidecars. Their outputs differ by the
# 50 Hz tick phase / jitter (warm start + rerun history), not by the implementation (that
# is what `replay` checks), and the spread varies a lot between runs, so the divergence is
# judged against a same-implementation baseline run (--baseline) when one is given.
LIVE_DOF_P99_ABS = 0.15     # rad, without a baseline
LIVE_BASELINE_FACTOR = 3.0  # cross-implementation p99 / mean <= factor x baseline (+ floor)
LIVE_DOF_P99_FLOOR = 0.05   # rad
LIVE_DOF_MEAN_FLOOR = 1e-3  # rad
LIVE_RUST_IK_P99_MS = 1.0


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} [retarget_ab] {msg}", flush=True)


# ---------------------------------------------------------------- comparison
def quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def compare(a: np.ndarray, b: np.ndarray, t_s: np.ndarray | None = None) -> dict:
    """qpos [N,36] vs [N,36] (root xyz, quat wxyz, 29 dof)."""
    if len(a) == 0:
        return {"frames": 0}
    d = np.abs(a[:, 7:] - b[:, 7:])
    per_frame = d.max(axis=1)
    worst = np.argsort(per_frame)[::-1][:5]
    per_joint_p99 = np.percentile(d, 99, axis=0)
    jw = np.argsort(per_joint_p99)[::-1][:5]
    return {
        "frames": int(len(a)),
        "dof_mean": float(d.mean()),
        "dof_p50": float(np.percentile(per_frame, 50)),
        "dof_p99": float(np.percentile(per_frame, 99)),
        "dof_max": float(per_frame.max()),
        "frames_gt_1e-3": int((per_frame > 1e-3).sum()),
        "frames_gt_1e-2": int((per_frame > 1e-2).sum()),
        "frames_gt_1e-1": int((per_frame > 1e-1).sum()),
        "root_pos_max_m": float(np.abs(a[:, :3] - b[:, :3]).max()),
        "root_rot_max_rad": float(quat_angle(a[:, 3:7], b[:, 3:7]).max()),
        "worst_joints_p99": {DOF_NAMES[j]: float(per_joint_p99[j]) for j in jw},
        "worst_frames": [{"frame": int(i), "t_s": None if t_s is None else float(t_s[i]),
                          "dof_max": float(per_frame[i]), "joint": DOF_NAMES[int(np.argmax(d[i]))]}
                         for i in worst],
    }


def pct(v, p) -> float | None:
    v = np.asarray(v, float)
    return float(np.percentile(v, p)) if v.size else None


# ---------------------------------------------------------------- replay
def load_frames(args) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """-> body_poses [N,24,7] f32, reset [N] bool, t_s [N], description."""
    if args.npz:
        d = np.load(args.npz)
        bp = np.asarray(d["body_poses"], np.float32).reshape(-1, 24, 7)
        reset = np.asarray(d["reset"], bool) if "reset" in d.files else np.zeros(len(bp), bool)
        rate = float(d["rate_hz"]) if "rate_hz" in d.files else 72.0
        t = np.arange(len(bp)) / rate
        desc = f"npz {args.npz}"
    else:
        from holodeploy.collection.mcap_episode import read_episode

        ep = read_episode(args.mcap)
        ts = ep.teleop_skeleton
        if len(ts) == 0:
            raise SystemExit(f"{args.mcap}: no /teleop/body_poses samples (recorded without the raw teleop stream?)")
        bp_all = np.asarray(ts.fields["body_poses"], np.float32).reshape(-1, 24, 7)
        valid = np.asarray(ts.fields.get("tracking_valid", np.ones((len(ts), 1))), float).reshape(-1) > 0
        seq = np.asarray(ts.fields["frame_seq"], np.int64).reshape(-1) if "frame_seq" in ts.fields else None
        t_all = (ts.t_ns - ts.t_ns[0]) / 1e9
        keep = valid & np.isfinite(bp_all).all(axis=(1, 2))
        if seq is not None:  # drop re-sent frame_seq (the sidecar retargets each new sample once)
            keep &= np.concatenate([[True], np.diff(seq) != 0])
        idx = np.flatnonzero(keep)
        bp, t = bp_all[idx], t_all[idx]
        # a new sequence (sidecar: stale / tracking lost -> reset) when tracking was invalid
        # between two kept frames or they are further apart than the stale timeout
        reset = np.zeros(len(idx), bool)
        for i in range(1, len(idx)):
            lost = not valid[idx[i - 1] + 1: idx[i]].all()
            reset[i] = lost or (t[i] - t[i - 1]) > args.stale_timeout_s
        desc = f"mcap {args.mcap} ({len(ts)} samples, {len(bp)} valid new frames, {int(reset.sum())} resets)"
    if args.max_frames:
        bp, reset, t = bp[: args.max_frames], reset[: args.max_frames], t[: args.max_frames]
    reset = reset.copy()
    reset[0] = True
    return bp, reset, t, desc


def run_python(frames: np.ndarray, reset: np.ndarray, cfg) -> tuple[np.ndarray, np.ndarray]:
    from holoretarget import HoloRetargetConfig, HoloRetargeter

    r = HoloRetargeter(HoloRetargetConfig(**cfg.holoretarget))
    out = np.empty((len(frames), 36), np.float64)
    ms = np.empty(len(frames))
    for i, b in enumerate(frames):
        if reset[i]:
            r.reset_sequence()
        t0 = time.perf_counter()
        out[i] = r.retarget_qpos_from_body_poses(b)
        ms[i] = (time.perf_counter() - t0) * 1e3
    return out, ms


def cmd_replay(args) -> int:
    if args.holoretarget_root:
        sys.path.insert(0, str(Path(args.holoretarget_root).expanduser().resolve()))
    try:
        import warp as wp

        wp.config.quiet = True
        wp.init()
        if wp.get_cuda_device_count() == 0:
            raise RuntimeError("no CUDA device")
        import holoretarget  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        log(f"the Python side needs CUDA + warp + newton + holoretarget: {exc!r}")
        return 2
    rust = Path(args.rust_bin)
    if not os.access(rust, os.X_OK):
        log(f"missing {rust} (cargo build --release -p hd-retarget-sidecar)")
        return 2
    from holodeploy.retarget.config import load_config

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames, reset, t_s, desc = load_frames(args)
    log(f"{desc}: {len(frames)} frames")

    np.savez(out / "replay_in.npz", body_poses=frames, reset=reset)
    r = subprocess.run([str(rust), "--config", str(args.config), "--replay", str(out / "replay_in.npz"),
                        "--replay-out", str(out / "replay_rust.npz")], capture_output=True, text=True)
    if r.returncode != 0:
        log(f"rust replay failed ({r.returncode}): {r.stdout}{r.stderr}")
        return 2
    rs = np.load(out / "replay_rust.npz")
    q_rust = rs["qpos"].astype(np.float64)
    q_py, ms_py = run_python(frames, reset, cfg)
    noise = np.random.default_rng(1).normal(0, args.self_noise, frames.shape).astype(np.float32)
    q_py2, _ = run_python(frames + noise, reset, cfg)
    np.savez(out / "replay_out.npz", qpos_python=q_py, qpos_rust=q_rust, qpos_python_noise=q_py2,
             t_s=t_s, reset=reset)

    impl = compare(q_py, q_rust, t_s)
    base = compare(q_py, q_py2, t_s)
    dof_p99_ok = impl["dof_p99"] <= max(REPLAY_DOF_P99, 2 * base["dof_p99"])
    dof_max_ok = impl["dof_max"] <= max(REPLAY_DOF_MAX, 2 * base["dof_max"])
    root_ok = impl["root_pos_max_m"] <= max(REPLAY_ROOT_POS_MAX, 2 * base["root_pos_max_m"])
    finite = bool(np.isfinite(q_rust).all())
    verdict = "PASS" if (dof_p99_ok and dof_max_ok and root_ok and finite) else "FAIL"
    rep = {
        "mode": "replay", "input": desc, "frames": int(len(frames)), "resets": int(reset.sum()),
        "config": str(args.config), "self_noise": args.self_noise,
        "python_vs_rust": impl, "python_vs_python_noise": base,
        "latency": {"python_ms_p50": pct(ms_py, 50), "python_ms_p99": pct(ms_py, 99),
                    "rust_ms_p50": pct(rs["retarget_us"] / 1e3, 50), "rust_ms_p99": pct(rs["retarget_us"] / 1e3, 99)},
        "rust_lm_accept_rate": float(np.mean(rs["accepted"] > 0)),
        "checks": {"dof_p99": dof_p99_ok, "dof_max": dof_max_ok, "root_pos": root_ok, "finite": finite},
        "verdict": verdict,
    }
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print_replay(rep)
    return 0 if verdict == "PASS" else 1


def print_replay(rep: dict) -> None:
    a, b, lat = rep["python_vs_rust"], rep["python_vs_python_noise"], rep["latency"]
    print(f"\n=== replay A/B: {rep['input']}")
    print(f"frames {rep['frames']}, resets {rep['resets']}")
    print(f"{'':28s}{'Python vs Rust':>16s}{'Py vs Py+1e-6 noise':>22s}")
    for k, fmt in (("dof_mean", ".2e"), ("dof_p50", ".2e"), ("dof_p99", ".2e"), ("dof_max", ".2e"),
                   ("frames_gt_1e-3", "d"), ("frames_gt_1e-2", "d"), ("root_pos_max_m", ".2e"), ("root_rot_max_rad", ".2e")):
        print(f"  {k:26s}{format(a[k], fmt):>16s}{format(b[k], fmt):>22s}")
    print(f"  worst joints (p99): {', '.join(f'{k} {v:.1e}' for k, v in a['worst_joints_p99'].items())}")
    print(f"latency per call: python p50 {lat['python_ms_p50']:.3f} / p99 {lat['python_ms_p99']:.3f} ms, "
          f"rust p50 {lat['rust_ms_p50']:.3f} / p99 {lat['rust_ms_p99']:.3f} ms")
    print(f"checks {rep['checks']} -> {rep['verdict']}")


# ---------------------------------------------------------------- live
def start_shadow(args, out: Path) -> subprocess.Popen:
    common = ["--config", str(args.config), "--skeleton-endpoint", args.skeleton_endpoint,
              "--reference-endpoint", args.shadow_endpoint, "--status-file", str(out / "shadow.status.json"),
              "--stats-json", str(out / "shadow.stats.json")]
    if args.shadow_impl == "rust":
        cmd = [str(args.rust_bin), *common]
    else:
        cmd = [args.retarget_py, "-m", "holodeploy.retarget", *common]
        if args.holoretarget_root:
            cmd += ["--holoretarget-root", args.holoretarget_root]
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'python'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    log(f"shadow: {' '.join(cmd)}")
    return subprocess.Popen(cmd, stdout=open(out / "shadow.log", "w"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)


def wait_ready(path: Path, proc: subprocess.Popen, timeout_s: float) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            if json.loads(path.read_text()).get("state") in ("ready", "streaming", "stale"):
                return True
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    return False


def _scalar(d: dict, name: str, default: float = np.nan) -> float:
    return float(d[name].reshape(-1)[0]) if name in d else default


def record(endpoints: dict[str, str], duration_s: float) -> dict[str, list]:
    import zmq
    from holodeploy.retarget.wire import unpack_message

    ctx = zmq.Context()
    socks = {}
    poller = zmq.Poller()
    for k, ep in endpoints.items():
        s = ctx.socket(zmq.SUB)
        s.setsockopt(zmq.SUBSCRIBE, b"reference_qpos")
        s.setsockopt(zmq.RCVHWM, 10000)
        s.connect(ep)
        socks[k] = s
        poller.register(s, zmq.POLLIN)
    rec: dict[str, list] = {k: [] for k in endpoints}
    t_end = time.monotonic() + duration_s
    last_log = time.monotonic()
    while time.monotonic() < t_end:
        for s, _ in poller.poll(100):
            k = next(n for n, x in socks.items() if x is s)
            d = unpack_message(s.recv(), b"reference_qpos")
            rec[k].append((int(_scalar(d, "frame_index", -1)), int(_scalar(d, "source_frame_seq", -1)),
                           _scalar(d, "retarget_ms"), _scalar(d, "source_age_ms"),
                           _scalar(d, "timestamp_monotonic"), d["reference_qpos"].astype(np.float64)))
        if time.monotonic() - last_log > 10:
            log("recording: " + ", ".join(f"{k} {len(v)}" for k, v in rec.items()))
            last_log = time.monotonic()
    for s in socks.values():
        s.close(0)
    ctx.term()
    return rec


def stream_stats(r: list) -> dict:
    if not r:
        return {"packets": 0}
    idx = np.array([x[0] for x in r])
    mono = np.array([x[4] for x in r])
    gaps = np.diff(idx)
    dt = np.diff(mono) * 1e3
    return {
        "packets": len(r), "frame_index_runs": int(1 + np.sum(gaps != 1)),
        "frame_index_backwards": int(np.sum(gaps <= 0)),
        "rate_hz": float((len(r) - 1) / (mono[-1] - mono[0])) if len(r) > 1 and mono[-1] > mono[0] else None,
        "interval_ms_p99": pct(dt, 99), "interval_ms_max": float(dt.max()) if dt.size else None,
        "retarget_ms_p50": pct([x[2] for x in r], 50), "retarget_ms_p99": pct([x[2] for x in r], 99),
        "retarget_ms_max": float(np.nanmax([x[2] for x in r])),
        "source_age_ms_p50": pct([x[3] for x in r], 50), "source_age_ms_p99": pct([x[3] for x in r], 99),
        "nonfinite": int(sum(not np.isfinite(x[5]).all() for x in r)),
    }


def cmd_live(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.shadow_endpoint in (args.primary_endpoint, args.skeleton_endpoint):
        log("the shadow endpoint must differ from the primary / skeleton endpoints")
        return 2
    proc = None
    if not args.no_start_shadow:
        if args.shadow_impl == "rust" and not os.access(args.rust_bin, os.X_OK):
            log(f"missing {args.rust_bin}")
            return 2
        proc = start_shadow(args, out)
        if not wait_ready(out / "shadow.status.json", proc, args.ready_timeout_s):
            log(f"shadow not ready (see {out / 'shadow.log'})")
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            return 2
        log("shadow ready")
    try:
        rec = record({"primary": args.primary_endpoint, "shadow": args.shadow_endpoint}, args.duration)
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    np.savez(out / "live_streams.npz", **{
        f"{k}_{f}": np.array([x[i] for x in v]) for k, v in rec.items()
        for i, f in enumerate(("frame_index", "source_frame_seq", "retarget_ms", "source_age_ms", "t_mono", "qpos"))})
    first: dict[str, dict] = {k: {} for k in rec}
    for k, v in rec.items():
        for x in v:
            first[k].setdefault(x[1], x[5])  # first output per skeleton frame
    common = sorted(set(first["primary"]) & set(first["shadow"]))
    a = np.array([first["primary"][s] for s in common]).reshape(-1, 36)
    b = np.array([first["shadow"][s] for s in common]).reshape(-1, 36)
    cmp = compare(a, b)
    stats = {k: stream_stats(v) for k, v in rec.items()}
    try:
        shadow_counters = json.loads((out / "shadow.stats.json").read_text())["counters"]
    except (OSError, ValueError, KeyError):
        shadow_counters = None
    primary_impl = args.primary_impl or ("python" if args.shadow_impl == "rust" else "rust")
    rust_sides = [k for k, impl in (("primary", primary_impl), ("shadow", args.shadow_impl)) if impl == "rust"]
    baseline = None
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text())["primary_vs_shadow"]
    if baseline:
        p99_lim = max(LIVE_DOF_P99_FLOOR, LIVE_BASELINE_FACTOR * baseline["dof_p99"])
        mean_lim = max(LIVE_DOF_MEAN_FLOOR, LIVE_BASELINE_FACTOR * baseline["dof_mean"])
    else:
        p99_lim, mean_lim = LIVE_DOF_P99_ABS, np.inf
    checks = {
        "both_streamed": stats["primary"]["packets"] > 0 and stats["shadow"]["packets"] > 0,
        "no_nonfinite": stats["primary"].get("nonfinite", 0) == 0 and stats["shadow"].get("nonfinite", 0) == 0,
        "same_run_structure": abs(stats["primary"].get("frame_index_runs", 0) - stats["shadow"].get("frame_index_runs", 0)) <= 1,
        "dof_p99": cmp.get("dof_p99", np.inf) <= p99_lim,
        "dof_mean": cmp.get("dof_mean", np.inf) <= mean_lim,
        "rust_ik_p99": all((stats[k].get("retarget_ms_p99") or np.inf) <= LIVE_RUST_IK_P99_MS for k in rust_sides),
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    rep = {"mode": "live", "primary_impl": primary_impl, "shadow_impl": args.shadow_impl, "duration_s": args.duration,
           "baseline": {"file": args.baseline, "dof_p99": baseline["dof_p99"], "dof_mean": baseline["dof_mean"]} if baseline else None,
           "limits": {"dof_p99": p99_lim, "dof_mean": mean_lim},
           "endpoints": {"skeleton": args.skeleton_endpoint, "primary": args.primary_endpoint, "shadow": args.shadow_endpoint},
           "streams": stats, "primary_vs_shadow": cmp, "shadow_counters": shadow_counters,
           "checks": checks, "verdict": verdict}
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    print(f"\n=== live A/B: primary ({primary_impl}) {args.primary_endpoint} vs shadow ({args.shadow_impl}) "
          f"{args.shadow_endpoint}, {args.duration:g} s")
    for k, s in stats.items():
        if not s.get("packets"):
            print(f"  {k:8s} no packets")
            continue
        print(f"  {k:8s} packets {s['packets']}, runs {s['frame_index_runs']}, {s['rate_hz'] or 0:.1f} Hz, "
              f"IK p50/p99/max {s['retarget_ms_p50']:.3f}/{s['retarget_ms_p99']:.3f}/{s['retarget_ms_max']:.3f} ms, "
              f"age p50 {s['source_age_ms_p50']:.1f} ms")
    if cmp.get("frames"):
        print(f"  matched skeleton frames {cmp['frames']}: dof mean {cmp['dof_mean']:.1e} p99 {cmp['dof_p99']:.3f} "
              f"max {cmp['dof_max']:.3f} rad, root {cmp['root_pos_max_m'] * 1e3:.2f} mm / {cmp['root_rot_max_rad']:.4f} rad")
    if baseline:
        print(f"  baseline ({args.baseline}): dof mean {baseline['dof_mean']:.1e} p99 {baseline['dof_p99']:.3f}; "
              f"limits mean {mean_lim:.1e} p99 {p99_lim:.3f}")
    print(f"checks {checks} -> {verdict}")
    return 0 if verdict == "PASS" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for p in (sub.add_parser("replay", help="deterministic offline A/B on recorded skeleton frames"),
              sub.add_parser("live", help="passive shadow A/B on a running system")):
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--rust-bin", default=str(DEFAULT_RUST_BIN))
        p.add_argument("--holoretarget-root", default=os.environ.get("HOLORETARGET_ROOT", ""))
        p.add_argument("--out", help="Output directory (default: a fresh temporary directory)")
    rp = sub.choices["replay"]
    src = rp.add_mutually_exclusive_group(required=True)
    src.add_argument("--mcap", help="requires the optional MCAP episode reader")
    src.add_argument("--npz", help="npz with body_poses [N,24,7] (+ reset [N], rate_hz)")
    rp.add_argument("--max-frames", type=int, default=0)
    rp.add_argument("--stale-timeout-s", type=float, default=0.2, help="gap that starts a new sequence (MCAP)")
    rp.add_argument("--self-noise", type=float, default=1e-6, help="input noise of the Python baseline run")
    lp = sub.choices["live"]
    lp.add_argument("--shadow-impl", choices=("rust", "python"), required=True)
    lp.add_argument("--primary-impl", choices=("rust", "python"),
                    help="implementation behind the primary endpoint (default: the other one)")
    lp.add_argument("--baseline", help="report.json of a same-implementation live run (divergence reference)")
    lp.add_argument("--skeleton-endpoint", default="tcp://127.0.0.1:6003")
    lp.add_argument("--primary-endpoint", default="tcp://127.0.0.1:6002")
    lp.add_argument("--shadow-endpoint", default="tcp://127.0.0.1:6102")
    lp.add_argument("--duration", type=float, default=120.0)
    lp.add_argument("--retarget-py", default=os.environ.get("HOLODEPLOY_RETARGET_PY", str(ROOT / ".venv-retarget/bin/python")))
    lp.add_argument("--ready-timeout-s", type=float, default=150.0)
    lp.add_argument("--no-start-shadow", action="store_true", help="the shadow is already running")
    args = ap.parse_args(argv)
    if args.mode == "replay" and args.mcap:
        from importlib.util import find_spec

        if find_spec("holodeploy.collection.mcap_episode") is None:
            ap.error("MCAP replay is unavailable in this build. Use --npz with body_poses [N,24,7].")
    if args.out is None:
        args.out = tempfile.mkdtemp(prefix="holodeploy-retarget-ab-")
        log(f"Output directory: {args.out}")
    return cmd_replay(args) if args.mode == "replay" else cmd_live(args)


if __name__ == "__main__":
    sys.exit(main())
