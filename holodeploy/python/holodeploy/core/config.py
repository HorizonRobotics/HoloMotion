"""YAML configuration loading with ``defaults`` composition and dotted overrides.

A profile file may contain::

    defaults:
      robot: robots/unitree_g1_backpack.yaml
      controller: controllers/sonic_g1_backpack.yaml
    runtime:
      policy_hz: 50

Each ``defaults`` entry is loaded (relative to the config root) and placed under the
given key before the profile's own keys are deep-merged on top. Command-line
overrides use ``a.b.c=value`` with YAML-parsed values.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPO_ROOT / "configs"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_path(path: str | os.PathLike[str], root: Path = CONFIG_ROOT) -> Path:
    p = Path(expand_str(str(path)))
    if p.is_absolute():
        return p
    for base in (root, REPO_ROOT, Path.cwd()):
        cand = base / p
        if cand.exists():
            return cand
    return root / p


def load_yaml(path: str | os.PathLike[str], root: Path = CONFIG_ROOT) -> dict[str, Any]:
    p = resolve_path(path, root)
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    defaults = data.pop("defaults", None) or {}
    merged: dict[str, Any] = {}
    if isinstance(defaults, list):
        for item in defaults:
            merged = deep_merge(merged, load_yaml(item, root))
    else:
        for key, sub in defaults.items():
            node: dict[str, Any] = load_yaml(sub, root)
            for part in reversed(key.split(".")):  # "sources.pico" -> {"sources": {"pico": ..}}
                node = {part: node}
            merged = deep_merge(merged, node)
    merged = deep_merge(merged, data)
    merged["_source"] = str(p)
    return merged


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override '{item}' must look like a.b=value")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


_ENV_DEFAULT = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")


def expand_str(value: str) -> str:
    """Expand ``~``, ``$VAR``, ``${VAR}`` and ``${VAR:-default}``."""
    value = _ENV_DEFAULT.sub(lambda m: os.environ.get(m.group(1)) or m.group(2), value)
    return os.path.expandvars(os.path.expanduser(value))


def expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return expand_str(value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value
