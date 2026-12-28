"""Sidecar configuration (``configs/retarget/holoretarget.yaml``)."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EndpointConfig:
    endpoint: str
    mode: str          # "bind" | "connect"
    topic: str


@dataclass
class SanityConfig:
    root_z_min: float = 0.3          # plausible pelvis height of the reference (m)
    root_z_max: float = 1.3
    joint_limit_tol: float = 1.0e-3  # rad, against the HoloRetarget MJCF limits


@dataclass
class SidecarConfig:
    skeleton: EndpointConfig = field(default_factory=lambda: EndpointConfig(
        "tcp://127.0.0.1:6003", "connect", "body_poses"))
    reference: EndpointConfig = field(default_factory=lambda: EndpointConfig(
        "tcp://127.0.0.1:6002", "bind", "reference_qpos"))
    rate_hz: float = 50.0
    stale_timeout_s: float = 0.2
    # Re-run HoloRetarget with the newest pose when no new skeleton arrived since the
    # last tick (HoloMotion pico_local behaviour); False = repeat the last qpos.
    rerun_on_repeat: bool = True
    interp_delay_ms: float = 0.0     # Rust sidecar only (frame interpolation); ignored here
    accept_coordinate_spaces: tuple[int, ...] = (0, 1, 2)
    reset_on_coordinate_space_change: bool = True
    max_abs_position_m: float = 100.0
    warmup_iterations: int = 100
    log_every_s: float = 5.0
    sndhwm: int = 4
    holoretarget_root: str = ""      # dir containing the `holoretarget` package ("" = installed)
    warp_cache_dir: str = ""         # Warp kernel cache ("" = Warp default ~/.cache/warp)
    warp_device: str = ""            # "" = Warp default (cuda:0)
    holoretarget: dict[str, Any] = field(default_factory=dict)   # HoloRetargetConfig fields
    rust_auto_leg_length_norm: bool = False  # Rust sidecar only; ignored by the GPU backend
    sanity: SanityConfig = field(default_factory=SanityConfig)

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz


def _expand(v: Any) -> Any:
    return os.path.expandvars(os.path.expanduser(v)) if isinstance(v, str) else v


def config_from_dict(d: dict[str, Any] | None) -> SidecarConfig:
    d = dict(d or {})
    cfg = SidecarConfig()
    known = {f.name for f in dataclasses.fields(SidecarConfig)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown retarget config keys: {sorted(unknown)}")
    for key in ("skeleton", "reference"):
        if key in d:
            base = dataclasses.asdict(getattr(cfg, key))
            extra = set(d[key]) - set(base)
            if extra:
                raise ValueError(f"unknown keys in {key}: {sorted(extra)}")
            base.update(d.pop(key))
            if base["mode"] not in ("bind", "connect"):
                raise ValueError(f"{key}.mode must be bind|connect, got {base['mode']!r}")
            setattr(cfg, key, EndpointConfig(**base))
    if "sanity" in d:
        cfg.sanity = SanityConfig(**d.pop("sanity"))
    if "accept_coordinate_spaces" in d:
        cfg.accept_coordinate_spaces = tuple(int(x) for x in d.pop("accept_coordinate_spaces"))
    if "holoretarget" in d:
        cfg.holoretarget = {k: _expand(v) for k, v in dict(d.pop("holoretarget") or {}).items()}
    for k, v in d.items():
        setattr(cfg, k, _expand(v))
    if not isinstance(cfg.rust_auto_leg_length_norm, bool):
        raise ValueError("rust_auto_leg_length_norm must be a boolean")
    if cfg.rate_hz <= 0 or cfg.stale_timeout_s <= 0:
        raise ValueError("rate_hz and stale_timeout_s must be > 0")
    return cfg


def load_config(path: str | Path | None) -> SidecarConfig:
    if path is None:
        return SidecarConfig()
    import yaml

    with open(Path(path).expanduser()) as f:
        return config_from_dict(yaml.safe_load(f) or {})
