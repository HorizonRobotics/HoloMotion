# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.



from pathlib import Path

from loguru import logger
from omegaconf import ListConfig, OmegaConf, open_dict

from holomotion.src.utils.import_targets import load_saved_config

def _get_config_value(config_obj, key: str):
    value = config_obj.get(key, None)
    if value is None and config_obj.get("eval", None) is not None:
        value = config_obj.eval.get(key, None)
    return value


def _normalize_ckpt_name_list(ckpt_onnx_names):
    if ckpt_onnx_names is None:
        return []
    if isinstance(ckpt_onnx_names, ListConfig):
        raw_names = list(ckpt_onnx_names)
    elif isinstance(ckpt_onnx_names, (list, tuple)):
        raw_names = list(ckpt_onnx_names)
    else:
        raise TypeError(
            "ckpt_onnx_names must be a list/tuple, "
            f"got {type(ckpt_onnx_names)}"
        )
    normalized_names = []
    for name in raw_names:
        name_str = str(name).strip()
        if name_str != "":
            normalized_names.append(name_str)
    return normalized_names


def _resolve_multi_ckpt_paths(ckpt_onnx_root_dir, ckpt_onnx_names):
    root_dir_str = str(ckpt_onnx_root_dir).strip()
    if root_dir_str == "":
        raise ValueError("ckpt_onnx_root_dir cannot be empty")
    root_dir = Path(root_dir_str)
    if not root_dir.is_dir():
        raise NotADirectoryError(
            f"ckpt_onnx_root_dir does not exist or is not a directory: {root_dir}"
        )

    requested_names = _normalize_ckpt_name_list(ckpt_onnx_names)
    if len(requested_names) == 0:
        raise ValueError(
            "ckpt_onnx_names is empty. Please provide checkpoint names "
            'like ["model_1000.onnx", "model_2000.onnx"].'
        )

    discovered_paths = sorted(root_dir.rglob("*.onnx"))
    if len(discovered_paths) == 0:
        raise FileNotFoundError(
            f"No .onnx files found under ckpt_onnx_root_dir={root_dir}"
        )

    paths_by_name = {}
    for path in discovered_paths:
        if path.name not in paths_by_name:
            paths_by_name[path.name] = []
        paths_by_name[path.name].append(path)

    selected_paths = []
    missing_names = []
    for name in requested_names:
        candidates = paths_by_name.get(name, [])
        if len(candidates) == 0:
            missing_names.append(name)
            continue
        if len(candidates) > 1:
            logger.warning(
                f"Found {len(candidates)} ONNX files named '{name}' under "
                f"{root_dir}; selecting the first one: {candidates[0]}"
            )
        selected_paths.append(candidates[0])

    if len(missing_names) > 0:
        logger.warning(
            "Some requested checkpoints were not found under "
            f"{root_dir}: {missing_names}"
        )
    if len(selected_paths) == 0:
        raise FileNotFoundError(
            "None of the requested checkpoints were found under "
            f"{root_dir}. Requested names: {requested_names}"
        )

    return selected_paths


def _resolve_eval_ckpt_paths(config_obj):
    ckpt_onnx_root_dir = _get_config_value(config_obj, "ckpt_onnx_root_dir")
    if (
        ckpt_onnx_root_dir is not None
        and str(ckpt_onnx_root_dir).strip() != ""
    ):
        ckpt_onnx_names = _get_config_value(config_obj, "ckpt_onnx_names")
        return _resolve_multi_ckpt_paths(ckpt_onnx_root_dir, ckpt_onnx_names)

    ckpt_onnx_path = _get_config_value(config_obj, "ckpt_onnx_path")
    if ckpt_onnx_path is None or str(ckpt_onnx_path).strip() == "":
        raise ValueError(
            "No ONNX checkpoint is provided. Set ckpt_onnx_path, or set "
            "ckpt_onnx_root_dir + ckpt_onnx_names."
        )
    ckpt_path = Path(str(ckpt_onnx_path))
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ONNX checkpoint not found: {ckpt_path}")
    return [ckpt_path]


def process_config(override_config):
    """Process the configuration, merging with training config if available."""
    ckpt_onnx_path = _get_config_value(override_config, "ckpt_onnx_path")
    ckpt_onnx_root_dir = _get_config_value(
        override_config, "ckpt_onnx_root_dir"
    )
    if (
        (ckpt_onnx_path is None or str(ckpt_onnx_path).strip() == "")
        and ckpt_onnx_root_dir is not None
        and str(ckpt_onnx_root_dir).strip() != ""
    ):
        ckpt_onnx_names = _get_config_value(override_config, "ckpt_onnx_names")
        resolved_paths = _resolve_multi_ckpt_paths(
            ckpt_onnx_root_dir, ckpt_onnx_names
        )
        ckpt_onnx_path = str(resolved_paths[0])
        logger.info(
            "Using the first resolved checkpoint as config anchor: "
            f"{ckpt_onnx_path}"
        )

    model_type = override_config.get("model_type") or "holomotion"
    require_supported_model_type(model_type)
    if ckpt_onnx_path is None or str(ckpt_onnx_path).strip() == "":
        raise ValueError(
            "Cannot locate training config.yaml for model_type='holomotion' "
            "without an ONNX checkpoint path. Set ckpt_onnx_path, or set "
            "ckpt_onnx_root_dir + ckpt_onnx_names."
        )
    onnx_path = Path(str(ckpt_onnx_path))
    # Load training config.yaml from one level above the ONNX path (../onnx_path)
    config_path = onnx_path.parent.parent / "config.yaml"
    logger.info(f"Loading training config file from {config_path}")

    # Ensure ${eval:'...'} expressions are supported during resolution
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", lambda expr: eval(expr))

    with open(config_path) as file:
        train_config = load_saved_config(file)

    # Merge training config with any overrides
    config = OmegaConf.merge(train_config, override_config)
    with open_dict(config):
        config.model_type = model_type

    # Resolve config values in-place
    OmegaConf.resolve(config)
    if (
        (
            config.get("ckpt_onnx_path", None) is None
            or str(config.get("ckpt_onnx_path")).strip() == ""
        )
        and ckpt_onnx_path is not None
        and str(ckpt_onnx_path).strip() != ""
    ):
        with open_dict(config):
            config.ckpt_onnx_path = str(ckpt_onnx_path)
    return config


def require_supported_model_type(model_type):
    if model_type != "holomotion":
        raise ValueError(
            f"model_type={model_type!r} is not included in this repository; "
            "the supported built-in adapter is 'holomotion'. "
            "External controllers require their own installed evaluation adapter."
        )
