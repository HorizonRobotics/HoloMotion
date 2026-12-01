"""Realtime end-to-end benchmark: stand up -> activate HoloMotion -> track clip -> stop, in
realtime MuJoCo, for the pure-Python stack and for the Rust core (holodeploy_rs)
with the Python MuJoCo simulator as HAL.

    .venv/bin/python scripts/bench_realtime_stack.py --backend rust --providers tensorrt
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

OVERRIDES = [
    "hal.realtime=true",
    "hal.viewer=false",
    "recording.enabled=false",
    "runtime.verbose=false",
    "controller.planner.threaded=true",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["python", "rust"], required=True)
    ap.add_argument("--providers", default="tensorrt")
    ap.add_argument("--planner-providers", default=None)
    ap.add_argument("--duration", type=float, default=12.0)
    args = ap.parse_args()
    ov = OVERRIDES + [
        f"controller.providers={args.providers}",
        f"controller.planner.providers={args.planner_providers or args.providers}",
    ]
    profile = "configs/profiles/sim_holomotion_v141_backpack.yaml"
    t0 = time.time()
    if args.backend == "python":
        from holodeploy.runtime.app import build_system, load_profile

        cfg = load_profile(profile, ov)
        system = build_system(cfg)
        load_s = time.time() - t0
        loop = system.loop
        steps: list[float] = []
        orig_tick = loop.tick

        def timed_tick():
            t = time.perf_counter()
            orig_tick()
            steps.append((time.perf_counter() - t) * 1e3)

        loop.tick = timed_tick
        loop.run(duration_s=args.duration)
        st = system.hal.read_state()
        s = np.asarray(steps)
        out = {
            "backend": "python", "load_s": round(load_s, 1), "ticks": loop.stats.ticks,
            "overruns": loop.stats.overruns, "step_mean_ms": round(float(s.mean()), 3),
            "step_p50_ms": round(float(np.median(s)), 3),
            "step_p99_ms": round(float(np.percentile(s, 99)), 3),
            "step_max_ms": round(float(s.max()), 2), "fault": loop.stats.last_fault,
            "fsm": loop.fsm.mode.name,
        }
    else:
        from holodeploy import rs

        system = rs.build_system(profile, ov, hal="auto")  # Python MujocoSim as HAL
        load_s = time.time() - t0
        system.run(args.duration)
        summ = system.summary()
        st = system.hal.read_state() if system.hal is not None else None
        step = summ.get("step", {})
        wake = summ.get("wake", {})
        out = {
            "backend": "rust", "load_s": round(load_s, 1), "ticks": summ.get("ticks"),
            "overruns": summ.get("overruns"), "step_mean_ms": summ.get("mean_step_ms"),
            "step_p50_ms": round(step.get("p50_us", 0) / 1e3, 3),
            "step_p99_ms": round(step.get("p99_us", 0) / 1e3, 3),
            "step_max_ms": round(summ.get("max_step_ms") or 0, 2),
            "wake_p99_ms": round(wake.get("p99_us", 0) / 1e3, 3),
            "fault": summ.get("last_fault"), "fsm": system.fsm(),
        }
    if st is not None and getattr(st, "base_pos", None) is not None:
        out["final_base_pos"] = [round(float(v), 3) for v in st.base_pos]
    out["providers"] = args.providers
    print("RESULT " + json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    main()
