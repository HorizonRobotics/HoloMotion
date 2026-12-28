"""Launch the public HoloMotion-1.5 recipe with caller-supplied data."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.scripts.training.holomotion_1_5_recipe import (
    SIX_LIBRARY_ARGS,
    SIX_LIBRARY_NAMES,
    SPECIALIZATION_LIBRARIES,
    resolve as resolve_generalist,
    run,
)
from holomotion.src.algo.supermimic.baseline_config import BASELINE_RECIPE_ARGS
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.env.reference_tracking.release_objective import WHOLE_BODY_TRACKING
from holomotion.src.data.reference.h5_manifest import resolve_dataset_group_masses

ACTIVE_HOURS = {"generalist": 16, "specialist": 2, "router": 1, "gate": 2}
STEP_CAPS = {"generalist": 250_000, "specialist": 250_000, "router": 1_000_000, "gate": 1_000_000}
SMALL_GROUP = tuple(SIX_LIBRARY_NAMES[i] for i in (2, 0, 1))


def validate_catalog(path, phase):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest["motion_fps"] != 50:
        raise ValueError("HoloMotion-1.5 requires prepared 50 Hz G1 references")
    groups = resolve_dataset_group_masses(manifest["async_dataset_groups"])
    names = tuple(group["name"] for group in groups)
    masses = [group["reset_probability"] for group in groups]
    if any(group.get("clip_prefix") != group["name"] + "::" for group in groups):
        raise ValueError("Every library must have its own clip prefix")
    if phase == "specialist":
        if names != SMALL_GROUP and names not in tuple((name,) for name in SPECIALIZATION_LIBRARIES[3:]):
            raise ValueError("Use the LAFAN1/teleoperation/AMASS group or one shard of the other four libraries")
    else:
        expected_names = SPECIALIZATION_LIBRARIES if phase == "router" else SIX_LIBRARY_NAMES
        if names != expected_names:
            raise ValueError(f"The {phase} catalog must contain the expected libraries in source order")
        if phase == "router":
            expected_masses = [1 / 7] * 7
        else:
            expected_masses = [1 / 3 if name == "v14-train_lafan1" else 2 / 15 for name in names]
        if any(not math.isclose(a, b, abs_tol=1e-8) for a, b in zip(masses, expected_masses)):
            raise ValueError(f"Unexpected reset probabilities for {phase}: {masses}")
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "libraries": names,
        "reset_probability": masses,
    }


def resolve(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for phase, hours in ACTIVE_HOURS.items():
        options = phases.add_parser(phase)
        for path in ("manifest", "robot-urdf", "benchmark-plants", "output"):
            options.add_argument("--" + path, type=Path, required=True)
        options.add_argument("--training-hours", type=float, default=hours)
        options.add_argument("--max-vector-steps", type=int, default=STEP_CAPS[phase])
        options.add_argument("--print-config", action="store_true")
        if phase == "generalist":
            options.add_argument("--stage1-data-parallel", choices=("large-batch",))
        elif phase == "specialist":
            options.add_argument("--frozen-parent-policy", type=Path, required=True)
        else:
            for path in ("stage3-bank", "stage3-parent-training", "stage3-calibration"):
                options.add_argument("--" + path, type=Path, required=True)
    args = parser.parse_args(argv)
    flags = [
        "--manifest", str(args.manifest),
        "--robot-urdf", str(args.robot_urdf),
        "--benchmark-plants", str(args.benchmark_plants),
        "--output", str(args.output),
        "--training-hours", str(args.training_hours),
        "--max-vector-steps", str(args.max_vector_steps),
    ]
    if args.phase == "generalist":
        if args.stage1_data_parallel:
            flags.extend(("--stage1-data-parallel", args.stage1_data_parallel))
        if args.print_config:
            flags.append("--print-config")
        return resolve_generalist(["--stage1-reproduction", *flags])

    flags.extend(("--tracking-recipe", WHOLE_BODY_TRACKING, "--budget-mode", "wall"))
    if args.phase == "specialist":
        flags.extend((
            "--frozen-parent-policy", str(args.frozen_parent_policy),
            "--actor-fine-experts", "32", "--actor-top-k", "32",
            "--stage2-entmax-active-ramp", "--checkpoint-minutes", "1000000000",
            "--evaluate-minutes", "1000000000",
        ))
    else:
        flags.extend((
            "--stage3-bank", str(args.stage3_bank),
            "--stage3-parent-training", str(args.stage3_parent_training),
            "--stage3-calibration", str(args.stage3_calibration),
            "--stage3-residual-gate", "warmstart" if args.phase == "gate" else "off",
            "--actor-fine-experts", "1024", "--actor-top-k", "1024",
            "--max-updates", "1000000",
        ))
    try:
        catalog = validate_catalog(args.manifest, args.phase)
        native = build_parser().parse_args([*BASELINE_RECIPE_ARGS, *SIX_LIBRARY_ARGS, *flags])
        config = SuperMimicConfig.from_mapping(vars(native))
    except (ValueError, TypeError, OSError, KeyError) as error:
        parser.error(str(error))
    return config, catalog, args.print_config


def main(argv=None):
    config, catalog, print_config = resolve(argv)
    combined_bank = config.stage3_bank is not None
    runtime_defaults = {
        "JAX_PLATFORMS": "cuda,cpu",
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
        "XLA_PYTHON_CLIENT_ALLOCATOR": "default",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false" if combined_bank else "true",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.55" if combined_bank else "0.35",
        "HOLOMOTION_REFERENCE_DIRECT_STARTUP": "1",
        "HOLOMOTION_ASYNC_PROGRESS": "1",
    }
    run(config, catalog, print_config, runtime_defaults)


if __name__ == "__main__":
    main()
