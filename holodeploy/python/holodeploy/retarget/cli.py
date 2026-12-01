"""``holodeploy-retarget``: run the HoloRetarget sidecar.

    holodeploy-retarget --config configs/retarget/holoretarget.yaml
    holodeploy-retarget --warmup-only          # build the Warp kernel cache (install step)
    holodeploy-retarget --status-file /tmp/holodeploy/retarget.status.json

Exit codes: 0 clean stop (SIGTERM / SIGINT / --duration), 3 fatal init error (status
file state "error": no CUDA device, holoretarget or its assets missing, bad config,
ZMQ port in use), 1 unexpected crash.
    HOLORETARGET_ROOT=~/ws/loco-manip/robot-locomanip/third_party/HoloMotion holodeploy-retarget
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

EXIT_INIT = 3   # fatal init error: no CUDA, HoloRetarget / assets missing, bad config, port in use
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "retarget" / "holoretarget.yaml"


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="holodeploy-retarget", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    ap.add_argument("--skeleton-endpoint")
    ap.add_argument("--reference-endpoint")
    ap.add_argument("--rate-hz", type=float)
    ap.add_argument("--stale-timeout-s", type=float)
    ap.add_argument("--holoretarget-root", help="dir containing holoretarget/ (or env HOLORETARGET_ROOT)")
    ap.add_argument("--warp-cache-dir", help="Warp kernel cache directory (default ~/.cache/warp)")
    ap.add_argument("--duration", type=float, default=None, help="exit after N seconds")
    ap.add_argument("--warmup-only", action="store_true",
                    help="load HoloRetarget, compile/load the Warp kernels, warm up, print timing, exit")
    ap.add_argument("--stats-json", help="write counters / latency / CPU / startup timing on exit")
    ap.add_argument("--fake-backend", action="store_true", help="GPU-free fake retargeter (tests)")
    ap.add_argument("--fake-warmup-s", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--status-file", default=None,
                    help="status JSON (default $XDG_RUNTIME_DIR/holodeploy/retarget.status.json, "
                         "else /tmp/holodeploy-<uid>/...; '' = none)")
    args = ap.parse_args(argv)

    from .config import load_config
    from .sidecar import FakeRetargeter, Sidecar, write_json
    from .status import StatusFile, default_status_path

    status = StatusFile(default_status_path() if args.status_file is None else args.status_file)
    _log(f"[retarget] pid {os.getpid()} status file {status.path}")

    def fatal(msg: str) -> int:
        _log(f"[retarget] FATAL: {msg}")
        status.write("error", detail=msg)
        return EXIT_INIT

    # SIGTERM / SIGINT while warming: leave at once (nothing to flush); while running:
    # the loop stops at the next tick and closes the sockets (Sidecar.stop).
    def _interrupt(signum, _frame):
        raise _Interrupted(signum)

    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    try:
        status.write("warming", detail="config")
        try:
            cfg = load_config(args.config)
        except (OSError, ValueError, TypeError) as exc:
            return fatal(f"config {args.config}: {exc}")
        if args.skeleton_endpoint:
            cfg.skeleton.endpoint = args.skeleton_endpoint
        if args.reference_endpoint:
            cfg.reference.endpoint = args.reference_endpoint
        if args.rate_hz:
            cfg.rate_hz = args.rate_hz
        if args.stale_timeout_s:
            cfg.stale_timeout_s = args.stale_timeout_s
        if args.warp_cache_dir:
            cfg.warp_cache_dir = args.warp_cache_dir
        if args.holoretarget_root:   # flag > env HOLORETARGET_ROOT > config file
            cfg.holoretarget_root = args.holoretarget_root
            os.environ["HOLORETARGET_ROOT"] = args.holoretarget_root

        startup: dict = {}
        t_start = time.perf_counter()
        if args.fake_backend:
            status.write("warming", detail="fake backend")
            time.sleep(max(args.fake_warmup_s, 0.0))
            retargeter, q_lo, q_hi = FakeRetargeter(), None, None
        else:
            from .backend import FatalInitError, HoloRetargetBackend

            status.write("warming", detail="loading HoloRetarget + Warp kernels (cold kernel cache: "
                                           "~75 s on the Thor, once)")
            try:
                retargeter = HoloRetargetBackend(cfg, log=_log)
                status.write("warming", detail="warm-up solves")
                retargeter.warmup(cfg.warmup_iterations, log=_log)
            except FatalInitError as exc:
                return fatal(str(exc))
            except Exception as exc:  # noqa: BLE001 - CUDA / Newton init failures
                return fatal(f"HoloRetarget init failed: {exc!r}")
            q_lo, q_hi = retargeter.q_lo, retargeter.q_hi
            t = retargeter.timing
            startup = {"import_s": t.import_s, "init_s": t.init_s, "warmup_s": t.warmup_s,
                       "warmup_calls": t.warmup_calls, "first_call_ms": t.first_call_ms,
                       "warmup_last_ms": t.warmup_last_ms, "device": retargeter.device,
                       "holoretarget": retargeter.module_path,
                       "kernel_cache_dir": retargeter.kernel_cache_dir}
            startup.update(gpu_memory(retargeter.device, retargeter.gpu_used0_mb))
        startup["total_s"] = time.perf_counter() - t_start
        if args.warmup_only:
            _log(f"[retarget] warm-up done in {startup['total_s']:.2f}s")
            if args.stats_json:
                write_json(args.stats_json, {"startup": startup})
            status.write("stopped", detail="warmup-only", startup=startup)
            return 0
        try:
            sidecar = Sidecar(cfg, retargeter, q_lo=q_lo, q_hi=q_hi, log=_log, status=status,
                              status_extra={"startup_s": startup["total_s"]})
        except Exception as exc:  # noqa: BLE001 - zmq bind (port in use), bad endpoint
            return fatal(f"cannot open the ZMQ sockets: {exc}")
    except _Interrupted as exc:
        _log(f"[retarget] interrupted while starting ({signal.Signals(exc.args[0]).name})")
        status.write("stopped", detail="interrupted during warm-up")
        return 0

    signal.signal(signal.SIGTERM, sidecar.stop)
    signal.signal(signal.SIGINT, sidecar.stop)
    try:
        summary = sidecar.run(args.duration)
    finally:
        sidecar.close()
    summary["startup"] = startup
    if not args.fake_backend:
        summary["gpu_end"] = gpu_memory(retargeter.device, retargeter.gpu_used0_mb)
    _log(f"[retarget] exit: {summary['counters']} ik_ms={summary['retarget_ms']} "
         f"cpu={summary['cpu_percent']:.1f}%")
    sidecar.write_status("stopped")
    if args.stats_json:
        write_json(args.stats_json, summary)
    return 0


class _Interrupted(BaseException):
    pass


def gpu_memory(device: str, used0_mb: float | None = None) -> dict:
    """Device memory in use (whole GPU, all processes), its growth since ``used0_mb``
    (measured right after ``wp.init()``, i.e. ~ what HoloRetarget allocated; on the
    unified-memory Thor this includes other processes' churn) + the Warp mempool."""
    try:
        import warp as wp

        d = wp.get_device(device)
        used = (d.total_memory - d.free_memory) / 2**20
        out = {"gpu_total_mb": d.total_memory / 2**20, "gpu_used_mb": used}
        if used0_mb is not None:
            out["gpu_used_delta_mb"] = used - used0_mb
        try:
            out["warp_mempool_used_mb"] = wp.get_mempool_used_mem_current(d) / 2**20
        except Exception:  # noqa: BLE001 - older Warp
            pass
        return out
    except Exception:  # noqa: BLE001
        return {}


if __name__ == "__main__":
    sys.exit(main())
