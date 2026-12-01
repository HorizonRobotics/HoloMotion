"""HoloRetarget (GPU, Newton/Warp IK) behind a small interface.

HoloRetarget is NOT vendored: it is imported from the environment (installed
``holomotion`` distribution, PYTHONPATH) or from ``HOLORETARGET_ROOT`` /
``holoretarget_root`` = the directory that contains the ``holoretarget/`` package
(e.g. ``robot-locomanip/third_party/HoloMotion`` or an rsynced copy on the Thor).
"""

from __future__ import annotations

import os
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import SidecarConfig


class FatalInitError(RuntimeError):
    """The sidecar cannot start (no CUDA, HoloRetarget or its assets missing)."""


class Retargeter(Protocol):
    def retarget(self, body_poses: np.ndarray) -> np.ndarray: ...
    def reset(self) -> None: ...


@dataclass
class StartupTiming:
    import_s: float = 0.0
    init_s: float = 0.0          # HoloRetargeter() incl. Warp kernel load/compile + 1 call
    warmup_s: float = 0.0
    warmup_calls: int = 0
    first_call_ms: float = 0.0
    warmup_last_ms: list[float] = field(default_factory=list)


def resolve_root(cfg: SidecarConfig) -> str | None:
    root = os.environ.get("HOLORETARGET_ROOT") or cfg.holoretarget_root
    if not root:
        return None
    root = str(Path(root).expanduser().resolve())
    if not (Path(root) / "holoretarget" / "__init__.py").is_file():
        raise FileNotFoundError(f"HOLORETARGET_ROOT={root} has no holoretarget/ package")
    return root


def joint_limits(asset_root: Path, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Joint ranges of the HoloRetarget MJCF in ``names`` order (±inf when absent)."""
    lo = np.full(len(names), -np.inf)
    hi = np.full(len(names), np.inf)
    xml = asset_root / "unitree_g1" / "g1_mocap_29dof.xml"
    if not xml.is_file():
        return lo, hi
    idx = {n: i for i, n in enumerate(names)}
    for j in ET.parse(xml).getroot().iter("joint"):
        i = idx.get(j.get("name", ""))
        r = j.get("range")
        if i is not None and r:
            lo[i], hi[i] = (float(x) for x in r.split())
    return lo, hi


class HoloRetargetBackend:
    """``holoretarget.HoloRetargeter``: body_poses[24,7] -> reference_qpos[36] (wxyz root)."""

    def __init__(self, cfg: SidecarConfig, log=print) -> None:
        self.timing = StartupTiming()
        t0 = time.perf_counter()
        try:
            root = resolve_root(cfg)
        except FileNotFoundError as exc:
            raise FatalInitError(str(exc)) from None
        if root and root not in sys.path:
            sys.path.insert(0, root)
        if cfg.warp_cache_dir:
            os.environ["WARP_CACHE_PATH"] = str(Path(cfg.warp_cache_dir).expanduser())
        try:
            import warp as wp
        except ImportError as exc:
            raise FatalInitError(f"warp-lang is not installed: {exc}") from None

        if cfg.warp_cache_dir:
            wp.config.kernel_cache_dir = str(Path(cfg.warp_cache_dir).expanduser())
        wp.config.quiet = True
        wp.init()
        if wp.get_cuda_device_count() == 0:
            raise FatalInitError("no CUDA device visible to Warp (driver / container GPU access?)")
        if cfg.warp_device:
            wp.set_device(cfg.warp_device)
        dev = wp.get_device()
        self.gpu_used0_mb = (dev.total_memory - dev.free_memory) / 2**20 if dev.is_cuda else 0.0
        try:
            import holoretarget
            from holoretarget import HoloRetargetConfig, HoloRetargeter
        except ImportError as exc:
            raise FatalInitError(f"cannot import holoretarget ({exc}); set HOLORETARGET_ROOT to the "
                                 "directory that contains holoretarget/") from None

        self.timing.import_s = time.perf_counter() - t0
        self.module_path = str(Path(holoretarget.__file__).parent)
        self.device = str(wp.get_device())
        self.warp_version = wp.config.version
        self.kernel_cache_dir = str(wp.config.kernel_cache_dir)
        known = set(HoloRetargetConfig.__dataclass_fields__)
        bad = set(cfg.holoretarget) - known
        if bad:
            raise FatalInitError(f"unknown holoretarget config keys: {sorted(bad)}")
        self.hr_config = HoloRetargetConfig(**cfg.holoretarget)
        assets = Path(self.hr_config.resolved_asset_root)
        # The JP5 production package calls this directory ik_configs; newer
        # HoloRetarget calls it target_configs. Both carry the same named table.
        tables = [assets / d / "smplx_to_g1.json" for d in ("target_configs", "ik_configs")]
        if not any(p.is_file() for p in tables):
            raise FatalInitError(f"HoloRetarget target table missing: {tables}")
        robot_asset = assets / "unitree_g1/g1_mocap_29dof.xml"
        if not robot_asset.is_file():
            raise FatalInitError(f"HoloRetarget asset missing: {robot_asset}")
        log(f"[retarget] holoretarget from {self.module_path} on {self.device} "
            f"(warp {self.warp_version}, cache {self.kernel_cache_dir})")
        t1 = time.perf_counter()
        self._r = HoloRetargeter(self.hr_config)
        self.timing.init_s = time.perf_counter() - t1
        self.dof_names = tuple(self._r.dof_names)
        self.asset_root = Path(self.hr_config.resolved_asset_root)
        self.q_lo, self.q_hi = joint_limits(self.asset_root, self.dof_names)

    def retarget(self, body_poses: np.ndarray) -> np.ndarray:
        return self._r.retarget_qpos_from_body_poses(body_poses)

    def reset(self) -> None:
        self._r.reset_sequence()

    def warmup(self, iterations: int, log=print) -> None:
        """Run the IK on a synthetic stand pose (CUDA graph replay, allocator, caches),
        then reset the sequence so the ground calibration starts from live data."""
        from .synth import standing_pose

        body = standing_pose()
        t0 = time.perf_counter()
        ms = []
        for _ in range(max(int(iterations), 1)):
            t = time.perf_counter()
            q = self.retarget(body)
            ms.append((time.perf_counter() - t) * 1e3)
        if not np.isfinite(q).all():
            raise RuntimeError("HoloRetarget warm-up produced NaN/Inf")
        self.reset()
        self.timing.warmup_s = time.perf_counter() - t0
        self.timing.warmup_calls = len(ms)
        self.timing.first_call_ms = ms[0]
        self.timing.warmup_last_ms = ms[-5:]
        log(f"[retarget] startup: import {self.timing.import_s:.2f}s, init "
            f"{self.timing.init_s:.2f}s (kernel load + first solve), warm-up {len(ms)} calls "
            f"{self.timing.warmup_s:.2f}s (first {ms[0]:.2f} ms, last {ms[-1]:.2f} ms)")
