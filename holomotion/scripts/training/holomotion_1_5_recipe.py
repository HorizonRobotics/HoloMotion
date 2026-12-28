"""Train the shared H8 policy for 150K steps or specialize on one library for 100K.

Override the run budget with --max-vector-steps or --training-hours
and --budget-mode wall. Both use the same training recipe.

The catalog declares relative reset weights or explicit reset probabilities. This entry composes the
native parser and configuration; it does not replace sampling or training.
Use --print-config for a CPU-only recipe/manifest preflight. Official benchmark
evaluation remains a separate eval_reference_policy entry.
"""

import hashlib
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.baseline_config import BASELINE_RECIPE_ARGS
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.env.reference_tracking.release_objective import (
    WHOLE_BODY_TRACKING,
    canonical_tracking_recipe,
)
from holomotion.src.data.reference.h5_manifest import resolve_dataset_group_masses

SIX_LIBRARY_NAMES = (
    "teleoperation_v14",
    "v14-train_amass",
    "v14-train_lafan1",
    "chingmu",
    "bones",
    "v14-train_motionmillion",
)

SPECIALIZATION_LIBRARIES = (*SIX_LIBRARY_NAMES, "omnihumo")

JAX_ENVIRONMENT = {
    "HOLOMOTION_XMIMIC_JAX": "1",
    "HOLOMOTION_XMIMIC_DEFERRED": "1",
    "HOLOMOTION_XMIMIC_REMAT": "1",
}

SIX_LIBRARY_ARGS = (
    "--jax-execution",
    "optimized",
    "--shared-stage-steps",
    "0",
    "--routed-stage-steps",
    "0",
    "--reference-storage",
    "async",
    "--reference-compact",
    "--reference-residency",
    "gpu",
    "--reference-actor-clip-clamp",
    "--skip-evaluation",
    "--policy-snapshot-active-minutes",
    "0",
    "--physics-constraint-capacity",
    "1536",
    "--training-physics-integrator",
    "implicitfast",
    "--training-physics-substeps",
    "4",
    "--reset-ground-guard",
    "--reset-ground-max-penetration",
    "0.02",
    "--reset-velocity-guard",
    "--reference-publication",
    "pages",
    "--reference-page-preparation",
    "workers",
    "--reference-ram-reuse",
    "off",
    "--reference-read-ahead",
    "region",
    "--reference-startup-overlap",
    "on",
    "--reference-workers",
    "4",
    "--max-hours",
    "72",
    "--return-sampler-mixture",
    "eligible-components",
    "--checkpoint-steps",
    "10000",
    "--checkpoint-start-step",
    "10000",
    "--reference-bank-frames",
    "262144",
    "--physics-sanity-v1",
    "--critic-k2-fma",
    "--reference-stationary-compact",
)


STAGE1_REPRODUCTION_ARGS = (
    "--tracking-recipe", WHOLE_BODY_TRACKING,
    "--budget-mode", "wall",
    "--training-hours", "16",
    "--max-vector-steps", "250000",
)


def validate_stage1_reproduction(config, catalog):
    if (
        config.benchmark_plants is None
        or config.actuator_model != "mixed"
        or canonical_tracking_recipe(config.tracking_recipe) != WHOLE_BODY_TRACKING
        or (config.num_envs, config.hist, config.horizon, config.seed) != (4096, 8, 24, 3)
        or config.reference_storage != "async"
        or config.reference_publication != "pages"
        or config.reference_residency != "gpu"
        or config.wm_normalization != "online"
        or config.no_critic
        or config.resume is not None
        or config.warmstart_models is not None
        or config.budget_mode != "wall"
        or config.training_hours is None
        or config.optimization_schedule != "blink_lr"
        or config.checkpoint_steps != 10000
        or config.checkpoint_start_step != 10000
        or not config.skip_evaluation
        or config.checkpoint_evaluation_hook is not None
    ):
        raise ValueError(
            "Stage 1 reproduction requires the fresh dual-plant C5 H8 recipe, "
            "24-step imagination, active-time Blink LR and separate evaluation"
        )
    expected = (
        (2 if name == "v14-train_lafan1" else 1) / 7 for name in SIX_LIBRARY_NAMES
    )
    if not all(
        math.isclose(actual, target, rel_tol=1e-12)
        for actual, target in zip(catalog["reset_probability"], expected, strict=True)
    ):
        raise ValueError("Stage 1 reproduction requires LAFAN1 weight 2 and weight 1 for each other library")


def validate_six_library_manifest(path, excluded_library=None, include_omnihumo=False, specialization=None):
    """Validate declarations, not HDF5 reachability or measured coverage."""
    path = Path(path)
    raw = path.read_bytes()
    manifest = json.loads(raw)
    groups = manifest.get("async_dataset_groups", [])
    names = tuple(group["name"] for group in groups)
    if excluded_library is not None and excluded_library not in SIX_LIBRARY_NAMES:
        raise ValueError("Excluded library must belong to the recorded six")
    if include_omnihumo and excluded_library is not None:
        raise ValueError("OmniHumo inclusion cannot be combined with library exclusion")
    expected_names = tuple(n for n in SIX_LIBRARY_NAMES if n != excluded_library)
    if include_omnihumo:
        expected_names += ("omnihumo",)
    if specialization:
        if specialization not in SPECIALIZATION_LIBRARIES or include_omnihumo or excluded_library:
            raise ValueError("Invalid specialization dataset")
        expected_names = (specialization,)
    if names != expected_names:
        raise ValueError("Expected the recorded libraries in source order")
    if any(group.get("clip_prefix") != group["name"] + "::" for group in groups):
        raise ValueError("Library groups require unique prefixes")
    groups = resolve_dataset_group_masses(groups)
    compact = manifest.get("compact_clip_index", {})
    return dict(
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        libraries=list(names),
        reset_probability=[group["reset_probability"] for group in groups],
        declared_clips=compact.get("clip_count")
        if isinstance(compact, dict)
        else None,
        declared_frames=compact.get("frame_count")
        if isinstance(compact, dict)
        else None,
        scope=(
            "Manifest declarations only; "
            "the native reader validates actual data"
        ),
    )


def resolve(argv):
    """Compose native options and reject routed-stage training."""
    parser = build_parser()
    parser.add_argument(
        "--print-config",
        action="store_true",
        help=(
            "Print the composed native configuration without training or CUDA"
        ),
    )
    parser.add_argument(
        "--exclude-library", choices=SIX_LIBRARY_NAMES, default=None,
        help="Exclude exactly this library for a recorded five-library ablation",
    )
    parser.add_argument("--include-omnihumo", action="store_true", help="Include the frozen OmniHumo catalog with seven equal library masses")
    parser.add_argument("--specialization-library", choices=SPECIALIZATION_LIBRARIES)
    parser.add_argument(
        "--stage1-reproduction",
        action="store_true",
        help="Reproduce HoloMotion-1.5 Stage 1 from scratch with the 16-hour weighted six-library recipe",
    )
    parser.add_argument(
        "--stage1-data-parallel", choices=("fixed-batch", "large-batch"),
        help="Run the Stage 1 reproduction with one torchrun worker per GPU",
    )
    parser.set_defaults(max_vector_steps=None)
    recipe = [*BASELINE_RECIPE_ARGS, *SIX_LIBRARY_ARGS]
    args = parser.parse_args([*recipe, *argv])
    if args.stage1_reproduction:
        args = parser.parse_args([*recipe, *STAGE1_REPRODUCTION_ARGS, *argv])
        args.tracking_recipe = canonical_tracking_recipe(args.tracking_recipe)
    stage1_reproduction = vars(args).pop("stage1_reproduction")
    print_config = vars(args).pop("print_config")
    excluded_library = vars(args).pop("exclude_library")
    include_omnihumo = vars(args).pop("include_omnihumo")
    specialization = vars(args).pop("specialization_library")
    if args.max_vector_steps is None:
        args.max_vector_steps = 100_000 if specialization else 150_000
    try:
        if bool(specialization) != bool(args.frozen_parent_policy):
            raise ValueError("Specialization requires a frozen parent policy and a training library")
        catalog = validate_six_library_manifest(args.manifest, excluded_library, include_omnihumo, specialization)
        if args.stage3_bank is not None:
            gate = args.stage3_residual_gate != "off"
            if specialization or excluded_library is not None or include_omnihumo == gate:
                raise ValueError(
                    "Stage 3 residual-gate arms use the Stage 1 six-library catalog"
                    if gate else "Stage 3 requires the complete seven-library catalog"
                )
        if (
            args.actor != "shared_transformer"
            or (not specialization and args.stage3_bank is None
                and (args.actor_fine_experts != 0 or args.actor_top_k != 0))
            or args.shared_stage_steps != 0
            or args.routed_stage_steps != 0
        ):
            raise ValueError(
                "This entry requires continuous shared-only training"
            )
        if stage1_reproduction and (
            specialization or excluded_library or include_omnihumo or args.stage3_bank
        ):
            raise ValueError("Stage 1 reproduction requires the complete six-library shared run")
        if args.stage1_data_parallel is not None:
            world_size = int(os.environ.get("WORLD_SIZE", "2"))
            if world_size < 2:
                raise ValueError("Stage 1 data parallelism requires at least two workers")
            if (
                not stage1_reproduction
                or not args.physics_sanity_v1
                or args.normalization_timing != "after_collection"
                or args.policy_eval_ema
                or args.policy_eval_ema_paired
                or args.policy_snapshot_active_minutes
                or args.policy_snapshot_minutes
            ) or (
                args.pi_batch, args.pi_microbatch, args.wm_batch, args.warmup_steps,
                args.world_only_updates, args.utd, args.device, args.lr,
            ) != (4096, 4096, 2048, 64, 500, "0.4", "cuda:0", 0.0004):
                raise ValueError("Stage 1 data parallelism requires the original optimizer and batch recipe")
            args.warmup_steps = max(args.wm_window, args.warmup_steps // world_size)
            if args.stage1_data_parallel == "fixed-batch":
                if world_size != 2:
                    raise ValueError("The fixed-batch comparison uses two workers")
                args.pi_batch = args.pi_microbatch = 2048
                args.wm_batch = 1024
                args.utd = "0.8"
            else:
                args.lr *= math.sqrt(world_size)
        config = SuperMimicConfig.from_mapping(vars(args))
        if stage1_reproduction:
            validate_stage1_reproduction(config, catalog)
    except (ValueError, TypeError, OSError, KeyError) as error:
        parser.error(str(error))
    return config, catalog, print_config


def main(argv=None):
    run(*resolve(sys.argv[1:] if argv is None else argv))


def run(config, catalog, print_config, runtime_defaults=None):
    defaults = JAX_ENVIRONMENT | (runtime_defaults or {})
    environment = {
        name: os.environ.get(name, value)
        for name, value in defaults.items()
    }
    if environment["HOLOMOTION_XMIMIC_JAX"] != "1":
        raise ValueError(
            "The six-library preset requires the native JAX learner"
        )
    if print_config:
        print(
            json.dumps(
                dict(
                    configuration=asdict(config),
                    catalog=catalog,
                    runtime_environment=environment,
                ),
                default=str,
                indent=2,
            )
        )
        return
    from holomotion.scripts.training.supermimic_torch_cache import (
        training_cache as torch_training_cache,
    )
    from holomotion.scripts.training.supermimic_warp_cache import (
        training_cache,
    )
    from holomotion.src.algo.supermimic.training import execute

    os.environ.update(environment)
    from contextlib import nullcontext

    # Benchmark workers restore Warp at the common execute() entry point.
    warp_cache = nullcontext() if config.benchmark_plants else training_cache()
    if config.stage1_data_parallel is None:
        with warp_cache, torch_training_cache(config.device, benchmark=bool(config.benchmark_plants)):
            execute(config)
    else:
        from holomotion.src.algo.supermimic.runtime.distributed_stage1 import stage1_rank

        with stage1_rank(config) as (rank_config, group):
            with torch_training_cache(rank_config.device, benchmark=True):
                execute(rank_config, distributed=group)
