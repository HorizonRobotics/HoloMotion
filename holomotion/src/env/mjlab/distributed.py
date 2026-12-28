# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Distributed process configuration and cross-rank recipe consistency."""

import hashlib
import json
from copy import deepcopy


def _positive_integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if parsed < 1 or str(value) != str(parsed):
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def validate_distributed_config(config):
    """Derive node count and reject inconsistent homogeneous allocations.

    Both total_gpus and gpus_per_worker are configurable. A worker is one
    node, with one process per GPU. If omitted, total_gpus defaults to one
    worker; workers is derived and may optionally be supplied for validation.
    """
    local = _positive_integer(config.get("gpus_per_worker", 8), "gpus_per_worker")
    total = _positive_integer(config.get("total_gpus", local), "total_gpus")
    if total % local:
        raise ValueError("total_gpus must be divisible by gpus_per_worker")
    workers = total // local
    if config.get("workers") is not None:
        declared = _positive_integer(config["workers"], "workers")
        if declared != workers:
            raise ValueError("Inconsistent distributed field: workers")
    return {"total_gpus": total, "workers": workers, "gpus_per_worker": local}


def contract_digest(config, source_sha):
    common = deepcopy(config)
    for key in ('process_id', 'main_process'):
        common.pop(key, None)
    # The composed recipe interpolates these same rank-local values into the
    # environment config before fingerprinting. Exclude only these known paths,
    # preserving all actual method/data/seed and other nested fields.
    env_config = common.get('env', {}).get('config', {})
    for key in ('process_id', 'main_process'):
        env_config.pop(key, None)
    return hashlib.sha256(json.dumps({'config': common, 'source': source_sha},
                                    sort_keys=True, default=str).encode()).hexdigest()


def verify_contract(digest, distributed):
    if not distributed.is_initialized():
        return
    gathered = [None] * distributed.get_world_size()
    distributed.all_gather_object(gathered, digest)
    if len(set(gathered)) != 1:
        raise ValueError('Distributed package/source/config contract mismatch before scene allocation')
