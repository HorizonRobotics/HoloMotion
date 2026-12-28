"""World-model RL training process entry."""

from holomotion.src.utils.config_io import load_config

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="Check local files and pinned hashes without starting training")
    args = parser.parse_args()
    from holomotion.src.algo.mbrl.runner import preflight_run, run
    from holomotion.src.env.mjlab.task_config import bind_preset_config_dir
    recipe = bind_preset_config_dir(load_config(args.recipe), args.recipe)
    spec = load_config(args.spec)
    if args.preflight:
        print(json.dumps(preflight_run(recipe, spec, args.output), indent=2))
        return
    result = run(recipe, spec, args.output)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps({key: result[key] for key in ("status", "final_checkpoint", "actor_updates", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
