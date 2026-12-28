"""Distillation training process entry for BC and DAgger."""

from holomotion.src.utils.config_io import load_config

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight", action="store_true", help="Check replay and input files before training")
    args = parser.parse_args()
    from holomotion.src.algo.distillation.trainer import preflight_run, train
    config = load_config(args.config)
    if args.preflight:
        print(json.dumps(preflight_run(config), indent=2))
        return
    train(config)


if __name__ == "__main__":
    main()
