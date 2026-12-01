"""Optional Rust backend (``holodeploy_rs``, built from ``rust/crates/hd-py``).

    import holodeploy.rs as hdrs

    hdrs.backend_available()                       # False when the extension is absent
    ctrl = hdrs.make_controller(robot, cfg, backend="rust")    # drop-in Controller
    system = hdrs.build_system("profiles/sim_sonic_smoke.yaml")  # Rust runtime
    system.run(12.0)

The Rust runtime (control loop, FSM, safety, arbiter, recorder, episode server) is
driven with the HAL named by the profile: MuJoCo profiles get the Python
``MujocoSim`` wrapped as a Rust HAL (``PyHal``; "Rust core + Python MuJoCo"),
``null`` / ``unitree_hg`` use the Rust HALs.

Build / install::

    cd rust/crates/hd-py && ../../../.venv/bin/maturin develop --release

Nothing in the Python-only code path imports this module.
"""

from __future__ import annotations

from typing import Any

BACKENDS = ("python", "rust")

_rs = None
_err: str | None = None


def source_fingerprint(rust_root, dirs: list[str]) -> str:
    """sha256 over Cargo.toml / build.rs / src / csrc of the given crate dirs (relative to
    ``rust/``); same algorithm as ``rust/crates/hd-py/build.rs``."""
    import hashlib
    from pathlib import Path

    root = Path(rust_root)
    files = []
    for d in dirs:
        base = root / d
        for name in ("Cargo.toml", "build.rs"):
            if (base / name).is_file():
                files.append(base / name)
        for sub in ("src", "csrc"):
            if (base / sub).is_dir():
                files += [p for p in (base / sub).rglob("*") if p.is_file()]
    h = hashlib.sha256()
    for rel, f in sorted((f.relative_to(root).as_posix(), f) for f in files):
        h.update(rel.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def extension_staleness() -> str | None:
    """None if the installed extension was built from the current ``rust/`` sources, else a
    message saying it is stale/unverifiable and how to rebuild it."""
    from pathlib import Path

    m = _load()
    if m is None:
        return f"holodeploy_rs not importable ({_err})"
    rebuild = ("rebuild: cd rust/crates/hd-py && ../../../.venv/bin/maturin develop --release "
               "(with the same .venv the tests use)")
    built, dirs = getattr(m, "SOURCE_FINGERPRINT", None), getattr(m, "SOURCE_DIRS", None)
    if not built or not dirs:
        return f"holodeploy_rs extension is stale (built before source fingerprints); {rebuild}"
    root = Path(__file__).resolve().parents[2] / "rust"
    now = source_fingerprint(root, dirs.split(";"))
    if now != built:
        return (f"holodeploy_rs extension is stale: built from {built[:12]}, sources are {now[:12]} "
                f"({m.__file__}); {rebuild}")
    return None


def _load():
    global _rs, _err
    if _rs is None and _err is None:
        try:
            import holodeploy_rs as m

            _rs = m
        except ImportError as exc:  # extension not built / not installed
            _err = f"{type(exc).__name__}: {exc}"
    return _rs


def backend_available() -> bool:
    """True if the ``holodeploy_rs`` extension can be imported."""
    return _load() is not None


def backend_error() -> str | None:
    """Import error of the extension (None when available)."""
    _load()
    return _err


def native():
    """The ``holodeploy_rs`` module (raises ImportError with build hints)."""
    m = _load()
    if m is None:
        raise ImportError(
            f"holodeploy_rs is not available ({_err}); build it with "
            "`cd rust/crates/hd-py && ../../../.venv/bin/maturin develop --release`"
        )
    return m


# ---------------------------------------------------------------- controllers
def _robot_arg(robot: Any) -> Any:
    """RobotSpec -> its source dict; paths / dicts pass through."""
    raw = getattr(robot, "raw", None)
    if isinstance(raw, dict) and raw:
        return raw
    return robot


class RustController:
    """Adapter giving a Rust controller the Python ``Controller`` interface
    (``info`` property, ``step(RobotState, CommandFrame) -> JointCommand``), so it can
    be used by the Python ``ControlLoop`` or tests interchangeably."""

    def __init__(self, robot: Any, cfg: dict[str, Any]) -> None:
        from holodeploy.robots.spec import RobotSpec, load_robot

        self.robot = robot if isinstance(robot, RobotSpec) else load_robot(robot)
        self.cfg = cfg
        self.native = native().create_controller(_robot_arg(robot), cfg)
        self.kind = self.native.kind
        self.name = self.native.name

    @property
    def info(self):
        import numpy as np

        from holodeploy.controllers.base import ControllerInfo

        i = self.native.info()
        return ControllerInfo(
            name=i["name"], kind=i["kind"], control_hz=float(i["control_hz"]),
            default_q=np.asarray(i["default_q"], np.float32),
            kp=np.asarray(i["kp"], np.float32), kd=np.asarray(i["kd"], np.float32),
            model_files=dict(i["model_files"]), model_sha256=dict(i["model_sha256"]),
            compatible_robots=list(i["compatible_robots"]), extras={"backend": "rust"},
        )

    def load(self) -> None:
        self.native.load()

    def reset(self, state) -> None:
        self.native.reset(state)

    def step(self, state, frame):
        from holodeploy.core.types import JointCommand

        c = self.native.step(state, frame)
        return JointCommand(q=c["q"], kp=c["kp"], kd=c["kd"], dq=c["dq"], tau_ff=c["tau_ff"],
                            stamp_ns=int(c["stamp_ns"]))

    def telemetry(self) -> dict[str, Any]:
        return self.native.telemetry()

    def feedback(self) -> dict[str, Any]:
        return self.native.feedback()

    def close(self) -> None:
        self.native.close()


def make_controller(robot: Any, cfg: dict[str, Any], backend: str = "python"):
    """Controller for ``robot`` (RobotSpec, YAML path or dict) from ``cfg``.

    ``backend="python"``: the reference implementation; ``"rust"``: a
    :class:`RustController`; ``"auto"``: Rust when available, else Python.
    """
    if backend == "auto":
        backend = "rust" if backend_available() else "python"
    if backend == "rust":
        return RustController(robot, cfg)
    if backend != "python":
        raise ValueError(f"backend must be one of {BACKENDS} or 'auto', got {backend!r}")
    from holodeploy.controllers.base import create_controller
    from holodeploy.robots.spec import RobotSpec, load_robot

    spec = robot if isinstance(robot, RobotSpec) else load_robot(robot)
    return create_controller(spec, cfg)


# ---------------------------------------------------------------- system
def load_profile(path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    """Profile resolved by the Rust loader (same result as the Python one)."""
    return native().load_profile(path, list(overrides or []))


def make_python_hal(cfg: dict[str, Any]):
    """Python HAL for profiles the Rust side cannot drive itself (``hal.kind:
    mujoco``), else None (the Rust runtime builds ``null`` / ``unitree_hg``)."""
    from holodeploy.robots.spec import robot_from_dict

    robot = robot_from_dict(cfg["robot"])
    hal_cfg = dict(cfg.get("hal") or {"kind": robot.transport.get("kind", "mujoco")})
    kind = hal_cfg.pop("kind")
    if kind != "mujoco":
        return None
    from holodeploy.hal.base import create_hal

    return create_hal(kind, robot, **hal_cfg)


def build_system(profile: str | dict[str, Any], overrides: list[str] | None = None, *,
                 hal: Any = "auto", extra_sources: list[Any] | None = None,
                 load_models: bool = True):
    """Rust ``System`` for a profile path or resolved profile dict.

    ``hal="auto"``: Python ``MujocoSim`` for MuJoCo profiles, Rust HAL otherwise;
    ``None``: always the Rust HAL; any other object: used as the HAL (PyHal protocol).
    """
    m = native()
    cfg = m.load_profile(profile, list(overrides or [])) if isinstance(profile, str) else profile
    if isinstance(hal, str) and hal == "auto":
        hal = make_python_hal(cfg)
    return m.System.from_config(cfg, hal=hal, extra_sources=list(extra_sources or []),
                                load_models=load_models)


def PySource(name: str = "python", role: str = "human", active: bool = True):  # noqa: N802
    """Python-fed command source (``holodeploy_rs.PySource``)."""
    return native().PySource(name, role, active)
