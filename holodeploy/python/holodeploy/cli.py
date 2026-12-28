"""``holodeploy`` command line."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import yaml


def _profile(args) -> dict:
    from holodeploy.core.config import apply_overrides, expand_env, load_yaml

    return expand_env(apply_overrides(load_yaml(args.profile), args.set))


def _is_real(cfg: dict) -> bool:
    hal = cfg.get("hal") or {}
    kind = hal.get("kind") or cfg["robot"].get("transport", {}).get("kind")
    nic = hal.get("network_interface") or cfg["robot"].get("transport", {}).get("network_interface")
    return kind not in ("mujoco", "null") and nic != "lo"  # loopback = DDS simulator


def cmd_run(args) -> int:
    cfg = _profile(args)
    if _is_real(cfg) and not args.confirm_real:
        print("Refusing to run: this profile drives a REAL robot. Re-run with --confirm-real "
              "after checking the gantry, e-stop and `holodeploy preflight`.")
        return 2
    if getattr(args, "backend", "rust") == "rust":
        return _run_rust(args, cfg)
    hal_kind = (cfg.get("hal") or {}).get("kind") or (cfg.get("robot", {}).get("transport") or {}).get("kind")
    if hal_kind not in ("mujoco", "null"):
        print("Refusing to run: --backend python is the frozen simulation reference; "
              "only hal.kind=mujoco|null is supported. Use the Rust deployment runtime.")
        return 2
    from holodeploy.runtime.app import build_system, run_system

    system = build_system(cfg)
    info = system.controller.info
    print(f"[holodeploy] robot={system.robot.name} controller={info.name} ({info.kind}) "
          f"hal={type(system.hal).__name__} arbiter={system.arbiter.mode}")
    if system.server is not None:
        print(f"[holodeploy] episode server on :{system.server.port}")
    run_system(system, args.duration)
    s = system.loop.stats
    print(f"[holodeploy] done: ticks={s.ticks} overruns={s.overruns} max_step={s.max_step_ms:.1f}ms "
          f"last_fault={s.last_fault}")
    return 0


def _native_runtime() -> str | None:
    """Prefer the explicitly selected or installed native runtime over build artifacts."""
    explicit = os.environ.get("HOLODEPLOY_RS_BIN")
    if explicit:
        return explicit if Path(explicit).is_file() and os.access(explicit, os.X_OK) else None
    root = Path(os.environ.get("HOLODEPLOY_ROOT", Path(__file__).resolve().parents[2]))
    candidates = [root / "bin/holodeploy-rs", shutil.which("holodeploy-rs"),
                  root / "rust/target/release/holodeploy-rs"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _run_rust(args, cfg: dict) -> int:
    """Native deployment by default; MuJoCo uses the Rust binding with a Python HAL."""
    hal_kind = (cfg.get("hal") or {}).get("kind") or (cfg.get("robot", {}).get("transport") or {}).get("kind")
    native = _native_runtime()
    if native and hal_kind != "mujoco":
        argv = [native, "run", args.profile]
        for entry in args.set:
            argv.extend(["--set", entry])
        if args.duration is not None:
            argv.extend(["--duration", str(args.duration)])
        if args.confirm_real:
            argv.append("--confirm-real")
        os.execv(native, argv)
        return 0
    import holodeploy.rs as hdrs

    if not hdrs.backend_available():
        print(f"[holodeploy] Rust backend unavailable: {hdrs.backend_error()}\n"
              "  native runtime: make rust-build; set HOLODEPLOY_RS_BIN or install bin/holodeploy-rs\n"
              "  MuJoCo binding: cd rust/crates/hd-py && ../../../.venv/bin/maturin develop --release\n"
              "  --backend python explicitly selects the frozen null/MuJoCo reference")
        return 2
    system = hdrs.build_system(cfg)
    print(f"[holodeploy] backend=rust {system.describe()}")
    if system.server_port is not None:
        print(f"[holodeploy] episode server on :{system.server_port}")
    summary = system.run(args.duration)
    print(f"[holodeploy] done: {summary['status_line']}")
    if summary["error"]:
        print(f"[holodeploy] loop error: {summary['error']}")
        return 1
    return 0


def cmd_config(args) -> int:
    cfg = _profile(args)
    yaml.safe_dump(cfg, sys.stdout, sort_keys=False, allow_unicode=True)
    return 0


def cmd_model_check(args) -> int:
    from holodeploy.core.config import expand_env, load_yaml

    config = expand_env(load_yaml(args.config))
    if (config.get('controller') or config).get('kind') in ('holomotion_link', 'holomotion_v21_flow', 'supermimic_mlp', 'supermimic_transformer', 'supermimic_heft', 'holomotion_1_5'):
        argv = ['model-check', args.config, '--robot', args.robot]
        if args.print_sha:
            argv.append('--print-sha')
        return _native_check(argv)
    import numpy as np

    from holodeploy.controllers.base import create_controller
    from holodeploy.core.config import expand_env, load_yaml
    from holodeploy.inference.onnx_session import sha256_file
    from holodeploy.robots.spec import load_robot, robot_from_dict

    cfg = expand_env(load_yaml(args.config))
    if "controller" in cfg and "robot" in cfg:
        robot, ccfg = robot_from_dict(cfg["robot"]), cfg["controller"]
    else:
        robot, ccfg = load_robot(args.robot), cfg
    ctrl = create_controller(robot, ccfg)
    info = ctrl.info
    print(f"controller: {info.name} ({info.kind})  robot: {robot.name}")
    shas = {}
    for k, p in info.model_files.items():
        exists = Path(p).exists()
        sha = sha256_file(p) if exists else None
        shas[k] = sha
        pinned = info.model_sha256.get(k)
        status = "missing" if not exists else ("OK" if pinned == sha else
                                               ("UNPINNED" if not pinned else "MISMATCH"))
        print(f"  {k:<18} {status:<9} {p}")
        if args.print_sha and sha:
            print(f"      sha256: {sha}")
    if not all(Path(p).exists() for p in info.model_files.values()):
        return 1
    ctrl.load()
    from holodeploy.core.types import CommandFrame, RobotState

    n = robot.num_joints
    st = RobotState(stamp_ns=0, q=info.default_q.copy(), dq=np.zeros(n, np.float32),
                    tau=np.zeros(n, np.float32), base_quat_wxyz=np.array([1, 0, 0, 0], np.float32),
                    base_gyro=np.zeros(3, np.float32), base_acc=np.zeros(3, np.float32))
    ctrl.reset(st)
    t = time.perf_counter()
    for _ in range(50):
        cmd = ctrl.step(st, CommandFrame())
    dt = (time.perf_counter() - t) / 50 * 1e3
    budget = 1e3 / info.control_hz
    finite = bool(np.all(np.isfinite(cmd.q)))
    print(f"  step latency: {dt:.2f} ms (budget {budget:.1f} ms)  finite_output={finite}")
    if hasattr(ctrl, "layout") and ctrl.layout is not None:
        print(f"  layout: encoder={ctrl.layout.encoder_dim} decoder={ctrl.layout.decoder_dim} "
              f"modes={sorted(ctrl.layout.modes)}")
    ctrl.close()
    if args.print_sha:
        print(yaml.safe_dump({"sha256": {k: v for k, v in shas.items() if v}}, sort_keys=False))
    bad = [k for k, s in shas.items() if info.model_sha256.get(k) and info.model_sha256[k] != s]
    return 1 if bad or not finite or dt > budget * 0.5 else 0


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def cmd_preflight(args) -> int:
    """Non-actuating checks. Never publishes a LowCmd."""
    cfg = _profile(args)
    if (cfg.get('controller') or {}).get('kind') in ('holomotion_link', 'holomotion_v21_flow', 'supermimic_mlp', 'supermimic_transformer', 'supermimic_heft', 'holomotion_1_5'):
        argv = ['preflight', args.profile]
        for entry in args.set:
            argv.extend(['--set', entry])
        if args.skip_dds:
            argv.append('--skip-dds')
        return _native_check(argv)
    ok = True

    def report(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")

    from holodeploy.controllers.base import create_controller
    from holodeploy.inference.onnx_session import sha256_file
    from holodeploy.robots.spec import robot_from_dict

    robot = robot_from_dict(cfg["robot"])
    print(f"profile: {cfg.get('_source')}\nrobot:   {robot.name}")
    ctrl = create_controller(robot, cfg["controller"])
    info = ctrl.info
    for k, p in info.model_files.items():
        if not Path(p).exists():
            report(f"model {k}", False, f"missing {p}")
            continue
        pinned = info.model_sha256.get(k)
        if pinned:
            report(f"model {k} sha256", sha256_file(p) == pinned, p)
        else:
            report(f"model {k} sha256 pinned", not _is_real(cfg), "unpinned")
    rec = cfg.get("recording") or {}
    if rec.get("enabled"):
        root = Path(os.path.expanduser(rec.get("root", "~/holodeploy_data"))).resolve()
        root.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(root).free / 1e9
        report("recording dir writable", os.access(root, os.W_OK), str(root))
        report("disk space", free_gb > 20, f"{free_gb:.0f} GB free")
    srv = cfg.get("episode_server") or {}
    if srv.get("enabled"):
        report(f"episode server port {srv.get('port', 18080)} free", _port_free(int(srv.get("port", 18080))))
    for name, sc in (cfg.get("sources") or {}).items():
        if sc.get("kind") == "sonic_zmq":
            report(f"{name}: feedback port {sc.get('feedback_port', 5557)} free",
                   _port_free(int(sc.get("feedback_port", 5557))))
    if _is_real(cfg):
        nic = (cfg.get("hal") or {}).get("network_interface") or robot.transport.get("network_interface")
        report(f"network interface {nic}", Path(f"/sys/class/net/{nic}").exists())
        if not args.skip_dds and Path(f"/sys/class/net/{nic}").exists():
            try:
                from holodeploy.hal.unitree_hg import UnitreeHG

                hal = UnitreeHG(robot, network_interface=nic, release_motion_mode=False)
                hal.start()  # subscribes; publishes nothing until write_command
                t0 = time.time()
                n0 = None
                while time.time() - t0 < 2.0:
                    st = hal.read_state()
                    if st is not None and n0 is None:
                        n0 = st.tick
                    time.sleep(0.05)
                st = hal.read_state()
                report("lowstate received", st is not None,
                       "" if st is None else f"tick={st.tick} crc_errors={hal.crc_errors}")
                if st is not None:
                    import numpy as np

                    out = (st.q < robot.q_min) | (st.q > robot.q_max)
                    report("joint positions within limits", not bool(np.any(out)))
                    report("no lowcmd published", hal.writes == 0)
                hal._running = False
            except Exception as exc:  # noqa: BLE001
                report("lowstate received", False, str(exc))
    print("PREFLIGHT", "OK" if ok else "FAILED")
    return 0 if ok else 1


def cmd_episodes(args) -> int:
    root = Path(os.path.expanduser(args.root))
    rows = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        m = d / "meta.json"
        if m.exists():
            meta = json.loads(m.read_text())
            rows.append((meta["episode_id"], meta.get("mode"), meta.get("outcome"),
                         meta.get("num_ticks"), meta.get("num_interventions")))
    for r in rows[-args.limit:]:
        print(f"{r[0]:<48} mode={r[1]!s:<7} outcome={r[2]!s:<9} ticks={r[3]:<7} interventions={r[4]}")
    print(f"{len(rows)} episodes in {root}")
    return 0


def _native_check(argv: list[str]) -> int:
    native = _native_runtime()
    if not native:
        print('Native runtime required for HoloMotion v2 checks: make rust-build; '
              'or set HOLODEPLOY_RS_BIN to a freshly built holodeploy-rs')
        return 2
    os.execv(native, [native, *argv])
    return 0


def cmd_validate(args) -> int:
    argv = ['validate', args.profile]
    for entry in args.set:
        argv.extend(['--set', entry])
    return _native_check(argv)


def cmd_removed_replay(args) -> int:
    print('Legacy MCAP replay was removed with the collection stack. Use a v2 clip profile '
          'with normal preflight, --confirm-real and guard authorization.')
    return 2


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="holodeploy", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def prof(sp):
        sp.add_argument("profile")
        sp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    sp = sub.add_parser("run", help="run a profile")
    prof(sp)
    sp.add_argument("--duration", type=float, default=None)
    sp.add_argument("--confirm-real", action="store_true")
    sp.add_argument("--backend", choices=["python", "rust"], default="rust",
                    help="Rust deployment runtime (default); python is the frozen null/MuJoCo reference")
    sp.set_defaults(fn=cmd_run)
    sp = sub.add_parser("config", help="print the resolved profile")
    prof(sp)
    sp.set_defaults(fn=cmd_config)
    sp = sub.add_parser('validate', help='validate native profile composition without hardware')
    prof(sp)
    sp.set_defaults(fn=cmd_validate)
    sp = sub.add_parser("preflight", help="non-actuating checks")
    prof(sp)
    sp.add_argument("--skip-dds", action="store_true")
    sp.set_defaults(fn=cmd_preflight)
    sp = sub.add_parser("model-check", help="validate controller models, print hashes/latency")
    sp.add_argument("config", help="controller yaml or profile yaml")
    sp.add_argument("--robot", default="robots/unitree_g1_backpack.yaml")
    sp.add_argument("--print-sha", action="store_true")
    sp.set_defaults(fn=cmd_model_check)
    sp = sub.add_parser("episodes", help="list recorded episodes")
    sp.add_argument("root", nargs="?", default="~/holodeploy_data/episodes")
    sp.add_argument("--limit", type=int, default=30)
    sp.set_defaults(fn=cmd_episodes)
    sp = sub.add_parser('replay', help='removed legacy MCAP entrypoint')
    sp.add_argument('legacy_args', nargs=argparse.REMAINDER)
    sp.set_defaults(fn=cmd_removed_replay)
    args = p.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
