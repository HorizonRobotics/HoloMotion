"""Declarative robot description used by HALs, controllers and safety.

The YAML format lives in ``configs/robots/*.yaml``. Adding a new humanoid means
writing one YAML (joint table, limits, stand pose, gains, sim asset) and, if its
transport differs from an existing one, one HAL module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from holodeploy.core.config import REPO_ROOT, load_yaml, resolve_path


@dataclass(frozen=True)
class Payload:
    """A rigid payload rigidly attached to a body (e.g. a backpack compute unit)."""

    name: str
    body: str
    mass: float
    pos: tuple[float, float, float]
    inertia: tuple[float, float, float] = (0.01, 0.01, 0.01)
    size: tuple[float, float, float] = (0.08, 0.12, 0.12)
    mesh: str | None = None


@dataclass
class RobotSpec:
    name: str
    family: str
    joint_names: list[str]
    motor_index: np.ndarray  # [N] index into the transport motor array
    q_min: np.ndarray
    q_max: np.ndarray
    dq_max: np.ndarray
    effort_limit: np.ndarray
    stand_q: np.ndarray
    stand_kp: np.ndarray
    stand_kd: np.ndarray
    damping_kd: np.ndarray
    transport: dict[str, Any] = field(default_factory=dict)
    sim: dict[str, Any] = field(default_factory=dict)
    payloads: list[Payload] = field(default_factory=list)
    hands: dict[str, Any] = field(default_factory=dict)
    safety: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def index(self, names: list[str]) -> np.ndarray:
        lookup = {n: i for i, n in enumerate(self.joint_names)}
        missing = [n for n in names if n not in lookup]
        if missing:
            raise KeyError(f"{self.name}: unknown joints {missing}")
        return np.asarray([lookup[n] for n in names], dtype=np.int64)

    def mjcf_path(self) -> Path:
        return resolve_path(self.sim["mjcf"], REPO_ROOT)

    @property
    def total_payload_mass(self) -> float:
        return float(sum(p.mass for p in self.payloads))


def _vec(table: list[dict[str, Any]], key: str, default: float | None = None) -> np.ndarray:
    vals = []
    for row in table:
        if key in row:
            vals.append(float(row[key]))
        elif default is not None:
            vals.append(float(default))
        else:
            raise KeyError(f"joint '{row.get('name')}' missing '{key}'")
    return np.asarray(vals, dtype=np.float32)


def robot_from_dict(cfg: dict[str, Any]) -> RobotSpec:
    table = cfg["joints"]
    n = len(table)
    names = [str(j["name"]) for j in table]
    if len(set(names)) != n:
        raise ValueError(f"{cfg.get('name')}: duplicate joint names")
    motor_index = np.asarray([int(j.get("motor", i)) for i, j in enumerate(table)], np.int64)
    payloads = [
        Payload(
            name=p["name"],
            body=p["body"],
            mass=float(p["mass"]),
            pos=tuple(float(v) for v in p.get("pos", (0.0, 0.0, 0.0))),
            inertia=tuple(float(v) for v in p.get("inertia", (0.01, 0.01, 0.01))),
            size=tuple(float(v) for v in p.get("size", (0.08, 0.12, 0.12))),
            mesh=p.get("mesh"),
        )
        for p in (cfg.get("payloads") or [])
    ]
    spec = RobotSpec(
        name=str(cfg["name"]),
        family=str(cfg.get("family", cfg["name"])),
        joint_names=names,
        motor_index=motor_index,
        q_min=_vec(table, "q_min"),
        q_max=_vec(table, "q_max"),
        dq_max=_vec(table, "dq_max", 30.0),
        effort_limit=_vec(table, "effort"),
        stand_q=_vec(table, "stand_q", 0.0),
        stand_kp=_vec(table, "stand_kp"),
        stand_kd=_vec(table, "stand_kd"),
        damping_kd=_vec(table, "damping_kd", 2.0),
        transport=dict(cfg.get("transport") or {}),
        sim=dict(cfg.get("sim") or {}),
        payloads=payloads,
        hands=dict(cfg.get("hands") or {}),
        safety=dict(cfg.get("safety") or {}),
        raw=cfg,
    )
    if np.any(spec.q_min >= spec.q_max):
        raise ValueError(f"{spec.name}: q_min must be < q_max for every joint")
    if np.any((spec.stand_q < spec.q_min) | (spec.stand_q > spec.q_max)):
        raise ValueError(f"{spec.name}: stand_q outside joint limits")
    return spec


def load_robot(path_or_cfg: str | dict[str, Any]) -> RobotSpec:
    cfg = load_yaml(path_or_cfg) if isinstance(path_or_cfg, str) else path_or_cfg
    return robot_from_dict(cfg)
