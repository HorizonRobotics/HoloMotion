"""Load a native MJLab task config for world-model RL independently of Teacher files.

New RL recipes select an environment preset (``environment.config_name``) or a
resolved snapshot (``environment.saved_config``). Optional ``environment.config_dir``
points Hydra at a copied configuration tree (for example ``$CONFIG_DIR``); when
omitted, the repository configuration tree is used. Archived recipes using
``teacher.saved_config`` remain supported unchanged.
"""
from __future__ import annotations

from pathlib import Path

from holomotion.src.utils.runtime_inputs import verify_input_file

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "config"


def _resolve_config_root(source):
    raw = source.get("config_dir")
    if raw is None:
        return CONFIG_ROOT.resolve()
    if not isinstance(raw, str) or not raw:
        raise ValueError("environment.config_dir must be a directory path")
    root = Path(raw).resolve()
    if not root.is_dir():
        raise ValueError(f"environment.config_dir does not exist: {root}")
    return root


def environment_config_source(recipe):
    """Validate and identify the RL environment input without importing Hydra."""
    source = recipe.get("environment")
    if source is None:
        source = recipe.get("teacher", {})
        if not source.get("saved_config"):
            raise ValueError("Provide environment.config_name or environment.saved_config")
        return verify_input_file(
            "saved_config",
            source["saved_config"],
            expected_sha256=source.get("expected_saved_config_sha256"),
        )
    if not isinstance(source, dict):
        raise ValueError("environment must be a configuration object")
    has_saved, has_preset = bool(source.get("saved_config")), bool(source.get("config_name"))
    if has_saved == has_preset:
        raise ValueError("environment requires exactly one of saved_config and config_name")
    allowed = (
        {"saved_config", "expected_saved_config_sha256"}
        if has_saved
        else {"config_name", "overrides", "config_dir"}
    )
    if set(source) - allowed:
        raise ValueError("Unknown environment configuration field")
    if has_saved:
        return verify_input_file(
            "environment config",
            source["saved_config"],
            expected_sha256=source.get("expected_saved_config_sha256"),
        )
    name = source["config_name"]
    if not isinstance(name, str) or not name:
        raise ValueError("environment.config_name must be a preset name")
    config_root = _resolve_config_root(source)
    path = (config_root / (name + ".yaml")).resolve()
    if not path.is_relative_to(config_root):
        raise ValueError("Environment preset must be inside the selected configuration tree")
    overrides = source.get("overrides", [])
    if not isinstance(overrides, list) or any(not isinstance(value, str) for value in overrides):
        raise ValueError("environment.overrides must be a list of Hydra override strings")
    result = verify_input_file("environment preset", path, attest=True)
    result.update(config_name=name, overrides=list(overrides), config_dir=str(config_root))
    return result


def load_environment_config(recipe):
    """Return a fresh resolved native task config and provenance."""
    source = environment_config_source(recipe)
    if "config_name" not in source:
        from holomotion.src.utils.import_targets import load_saved_config
        return load_saved_config(source["path"]), source
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    from holomotion.src.utils.config import setup_hydra_resolvers
    from holomotion.src.utils.import_targets import resolve_config_targets

    setup_hydra_resolvers()
    with initialize_config_dir(version_base="1.3", config_dir=source["config_dir"]):
        config = compose(config_name=source["config_name"], overrides=source["overrides"])
    with open_dict(config):
        config.experiment_name = "motion_tracking_collection"
        config.num_processes = 1
        config.main_process = True
        config.process_id = 0
        config.robot.motion.source_sampling.probabilities = recipe.get("dataset", {}).get(
            "source_probabilities", {}
        )
    OmegaConf.resolve(config)
    return resolve_config_targets(config), source


def bind_preset_config_dir(recipe, recipe_path):
    """Infer environment.config_dir from a copied config tree when not explicitly set."""
    source = recipe.get("environment")
    if not isinstance(source, dict) or not source.get("config_name") or source.get("config_dir"):
        return recipe
    name = source["config_name"]
    if not isinstance(name, str) or not name:
        return recipe
    candidate = Path(recipe_path).resolve().parent
    for parent in (candidate, *candidate.parents):
        if (parent / (name + ".yaml")).is_file():
            source["config_dir"] = str(parent)
            break
    return recipe
