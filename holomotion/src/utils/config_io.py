"""Read reusable YAML or JSON configuration without importing training dependencies.

Only $include paths are resolved relative to their containing file. Ordinary
data, checkpoint and output paths keep their existing runtime interpretation.
"""

from copy import deepcopy
import json
from pathlib import Path


def _merge(base, override):
    """Merge objects recursively; lists, scalars and null replace prior values."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path):
    """Resolve root or nested $include entries into an independent configuration object.

    An include may name one configuration file or an ordered list. Later files override
    earlier files; local fields override all includes. Cycles are rejected.
    Plain JSON configurations retain their existing values and scalar types.
    """

    def read(file, stack):
        file = Path(file).resolve()
        if file in stack:
            chain = " -> ".join(str(p) for p in (*stack, file))
            raise ValueError(f"Configuration include cycle: {chain}")
        if len(stack) >= 64:
            raise ValueError(f"Configuration includes exceed 64 files: {file}")
        with file.open(encoding="utf-8") as stream:
            if file.suffix.lower() == ".json":
                value = json.load(stream)
            elif file.suffix.lower() in (".yaml", ".yml"):
                try:
                    import yaml
                except ImportError as error:
                    raise ImportError(
                        "YAML configuration requires PyYAML; install pyyaml."
                    ) from error
                value = yaml.safe_load(stream)
            else:
                raise ValueError(f"Unsupported configuration format: {file}")
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object or YAML mapping: {file}")
        return expand(value, file, (*stack, file))

    def expand(value, owner, stack):
        if isinstance(value, list):
            return [expand(item, owner, stack) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        if "$include" in value:
            includes = value["$include"]
            if isinstance(includes, str):
                includes = [includes]
            if (
                not isinstance(includes, list)
                or not includes
                or any(
                    not isinstance(item, str) or not item for item in includes
                )
            ):
                raise ValueError(
                    f"$include must name one or more configuration files: {owner}"
                )
            for item in includes:
                target = Path(item)
                if not target.is_absolute():
                    target = owner.parent / target
                result = _merge(result, read(target, stack))
        local = {
            key: expand(item, owner, stack)
            for key, item in value.items()
            if key != "$include"
        }
        return _merge(result, local)

    return read(path, ())
