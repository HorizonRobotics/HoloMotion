"""Build the native training configuration parser for HoloMotion-1.5."""

import argparse
from pathlib import Path

from holomotion.src.utils.artifacts import (  # noqa: F401
    atomic_json,
    fingerprint,
)


def build_parser():
    from holomotion.src.algo.supermimic.config import MUON_SCOPES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-plants", type=Path, help="Paired HumanTracker and MotionChallenge plant manifest")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-finetune-manifest", type=Path, help="Explicit reviewed checkpoint/source/LR/target transition manifest")
    parser.add_argument(
        "--actor-input",
        choices=(
            "supermimic",
            "original_moe",
            "sm823_style",
            "old38",
            "vel35",
            "new38",
            "sonic_style",
            "cuboi_style",
            "humit_style",
            "sonic11_style",
            "grit_style",
            "heft_style",
            "heft_endpos",
            "heft_heading",
            "heft_refvel",
            "humanoidgpt_style",
            "scalebfm_style",
        ),
        default="supermimic",
    )
    parser.add_argument(
        "--actor", choices=("mlp", "shared_transformer"), default="mlp"
    )
    parser.add_argument(
        "--world-model", choices=("mlp", "dense_transformer"), default="mlp"
    )
    parser.add_argument(
        "--wm-prediction",
        choices=("state_delta", "velocity_integrator"),
        default="state_delta",
    )
    parser.add_argument(
        "--critic-model", choices=("mlp", "dense_transformer"), default="mlp"
    )
    parser.add_argument(
        "--kv-reuse", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--actor-head-scale", type=float, choices=(0.01, 1.0), default=0.01
    )
    parser.add_argument(
        "--normalization-timing",
        choices=("before_action", "after_collection"),
        default="before_action",
    )
    parser.add_argument(
        "--wm-activation", choices=("silu", "gelu"), default="silu"
    )
    parser.add_argument("--actor-fine-experts", type=int, default=0)
    parser.add_argument("--actor-top-k", type=int, default=0)
    parser.add_argument(
        "--stage2-entmax-active-ramp", action="store_true",
        help="Ease expert output and dense-to-Top-2 routing over the active training budget",
    )
    parser.add_argument(
        "--policy-eval-ema",
        action=argparse.BooleanOptionalAction,
        help="Evaluate an exponential moving average of actor parameters",
    )
    parser.add_argument(
        "--policy-eval-ema-paired",
        action=argparse.BooleanOptionalAction,
        help="Evaluate raw and EMA weights at the identical checkpoint",
    )
    parser.add_argument(
        "--policy-eval-ema-decay",
        type=float,
        help="EMA decay per completed actor optimizer step (default 0.999)",
    )
    parser.add_argument("--shared-stage-steps", type=int, default=0)
    parser.add_argument("--routed-stage-steps", type=int, default=0)
    parser.add_argument("--frozen-moe", action="store_true")
    parser.add_argument("--train-shared-moe", action="store_true")
    parser.add_argument("--continue-shared", action="store_true")
    parser.add_argument("--frozen-parent-policy", type=Path)
    parser.add_argument("--stage3-bank", type=Path)
    parser.add_argument("--stage3-parent-training", type=Path)
    parser.add_argument("--stage3-calibration", type=Path)
    parser.add_argument("--stage3-train-experts", action="store_true")
    parser.add_argument(
        "--stage3-residual-gate", choices=("off", "joint", "fresh", "warmstart"), default="off"
    )
    parser.add_argument("--warmstart-models", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--profile", choices=("paper", "vibed"), default="paper"
    )
    parser.add_argument(
        "--physics-sanity-v1",
        action="store_true",
        help="Versioned training-only numerical anomaly and sample protection",
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--buffer-steps", type=int, default=1000)
    parser.add_argument("--max-hours", type=float, default=2.0)
    parser.add_argument(
        "--training-hours",
        type=float,
        help="Active training allowance; excludes setup, evaluation, saving and observed Torch compilation",
    )
    parser.add_argument("--max-vector-steps", type=int, default=800064)
    parser.add_argument("--max-updates", type=int, default=320000)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Repeatable states at matching iterations; active wall budgets can stop at different iterations",
    )
    parser.add_argument(
        "--budget-mode", choices=("wall", "steps"), default="wall"
    )
    parser.add_argument(
        "--checkpoint-evaluation-hook",
        type=Path,
        help="Synchronous isolated evaluator called at step checkpoints",
    )
    parser.add_argument("--checkpoint-steps", type=int, default=0)
    parser.add_argument("--checkpoint-start-step", type=int, default=0)
    parser.add_argument("--evaluate-start-step", type=int, default=0)
    parser.add_argument("--evaluate-steps", type=int, default=0)
    parser.add_argument("--utd", default="0.4")
    parser.add_argument("--reference-compact", action="store_true")
    parser.add_argument("--reference-stationary-compact", action="store_true")
    parser.add_argument(
        "--reference-residency", choices=("gpu", "host"), default="gpu"
    )
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--goal-frames", type=int, default=10)
    parser.add_argument("--goal-stride", type=int, default=1)
    parser.add_argument(
        "--eval-continue-after-failure",
        action="store_true",
        help=(
            "Run each clip once to its end; record first-failure "
            "and full-trajectory metrics"
        ),
    )
    parser.add_argument(
        "--soft-termination-mode",
        choices=("product", "normalized_max"),
        help="Imagined survival formula; native failure rules stay fixed",
    )
    from holomotion.src.env.reference_tracking.release_objective import RECIPES
    parser.add_argument("--tracking-recipe", choices=("native", "supermimic_official", "humanoid_gpt_paper", "scalebfm_repo", "sonic_release_no_contact", "sonic_v11_no_contact", "teleopit_no_contact", "heft_finetune_no_contact", *RECIPES), default="native")
    parser.add_argument("--hist", type=int, default=10)
    parser.add_argument("--wm-window", type=int, default=8)
    parser.add_argument("--wm-batches", type=int, default=10)
    parser.add_argument("--wm-batch", type=int, default=2048)
    parser.add_argument(
        "--training-cuda-graph",
        action="store_true",
        help="Capture world loss and transition labels as CUDA graphs",
    )
    parser.add_argument("--pi-batch", type=int, default=4096)
    parser.add_argument("--pi-microbatch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--muon-scope",
        choices=MUON_SCOPES,
        default="none",
        help="Choose public actor + world-model Muon or one component",
    )
    parser.add_argument(
        "--shared-actor-lr-multiplier", type=float, default=1.0
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--return-sampler",
        choices=("legacy", "official"),
        default="legacy",
        help="Training reset distribution; official uses 20-step bin-V statistics",
    )
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument(
        "--value-upper-bound",
        action=argparse.BooleanOptionalAction,
        help="Bound actor bootstrap and completed critic targets by max reward / (1-gamma)",
    )
    parser.add_argument("--action-noise", type=float, default=0.1)
    parser.add_argument("--critic-epochs", type=int, default=5)
    parser.add_argument("--critic-minibatches", type=int, default=4)
    parser.add_argument("--no-critic", action="store_true")
    parser.add_argument(
        "--critic-k2-fma",
        action="store_true",
        help="Experimental fixed-C8 indexed Critic-gradient K2 FMA; default off",
    )
    parser.add_argument("--warmup-steps", type=int, default=64)
    parser.add_argument("--world-only-updates", type=int, default=500)
    parser.add_argument(
        "--terminate-height",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use height termination in training and imagination; "
            "evaluation stays standard"
        ),
    )
    parser.add_argument(
        "--terminate-tilt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use gravity-z termination in training and imagination; "
            "evaluation stays standard"
        ),
    )
    parser.add_argument("--lr-decay-updates", type=int, default=250000)
    parser.add_argument(
        "--optimization-schedule",
        choices=("baseline", "blink_lr", "constant"),
        default="baseline",
        help="Budget-aligned learning-rate phases; update counts stay unchanged",
    )
    parser.add_argument("--policy-snapshot-minutes", type=float, default=0.0)
    parser.add_argument(
        "--policy-snapshot-active-minutes",
        type=float,
        help="Save actor snapshots at active-time targets in deterministic fixed-step training",
    )
    parser.add_argument("--checkpoint-minutes", type=float, default=15.0)
    parser.add_argument("--evaluate-minutes", type=float, default=30.0)
    parser.add_argument("--log-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--wm-normalization", choices=("online", "frozen"), default="online"
    )
    parser.add_argument(
        "--wm-loss-reduction", choices=("sum", "mean"), default="sum"
    )
    parser.add_argument(
        "--wm-window-sampling",
        choices=("prefix", "complete"),
        default="prefix",
    )
    parser.add_argument(
        "--wm-context", choices=("compact", "expanded"), default="compact"
    )
    parser.add_argument(
        "--actuator-model",
        choices=("implicit_pd", "unitree", "mixed"),
        default="implicit_pd",
    )
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--capture-graph", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--reuse-collision-workspace",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reuse pinned deterministic convex scratch across serial physics substeps",
    )
    parser.add_argument(
        "--release-phase-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Release unused Torch cache before returning to Warp physics",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Execution diagnostics only; cannot establish reproduction quality",
    )
    parser.add_argument(
        "--physics-backend",
        choices=("mujoco_warp", "isaac_physx"),
        default="mujoco_warp",
    )
    # Preserve the recorded async six-library runtime options.
    parser.add_argument(
        "--jax-execution",
        choices=("reference", "optimized"),
        default="optimized",
    )
    parser.add_argument(
        "--reference-storage", choices=("eager", "async"), default="eager"
    )
    parser.add_argument("--reference-bank-frames", type=int)
    parser.add_argument("--reference-cache-clips", type=int)
    parser.add_argument("--reference-workers", type=int, default=4)
    parser.add_argument(
        "--reference-publication", choices=("banks", "pages"), default="banks"
    )
    parser.add_argument(
        "--reference-page-preparation",
        choices=("parent", "workers"),
        default="parent",
    )
    parser.add_argument(
        "--reference-ram-reuse",
        choices=("off", "auto"),
        default="off",
        help=(
            "Retain a complete CPU page corpus "
            "if it fits the ready-byte budget"
        ),
    )
    parser.add_argument(
        "--reference-read-ahead",
        choices=("memory", "region"),
        default="memory",
        help=(
            "Bound FIFO pages by safe RAM or the next GPU region; "
            "region requires page publication and RAM reuse off"
        ),
    )
    parser.add_argument(
        "--reference-startup-overlap",
        choices=("off", "on"),
        help=(
            "Original parent loading/off; overlapped CPU staging/on. "
            "Omission preserves the existing path"
        ),
    )
    parser.add_argument("--reset-ground-guard", action="store_true")
    parser.add_argument("--reset-velocity-guard", action="store_true")
    parser.add_argument(
        "--reset-ground-max-penetration", type=float, default=0.02
    )
    parser.add_argument(
        "--training-physics-integrator",
        choices=("implicitfast", "implicit"),
        default="implicitfast",
        help="Training only; final evaluation stays pinned",
    )
    parser.add_argument(
        "--training-physics-substeps",
        type=int,
        choices=(4, 8, 16, 32, 64),
        default=4,
        help="Training-only physics refinement; policy remains 50Hz",
    )
    parser.add_argument("--reference-actor-clip-clamp", action="store_true")
    parser.add_argument(
        "--return-sampler-mixture",
        choices=("global", "eligible-components"),
        default="global",
    )
    parser.add_argument("--physics-constraint-capacity", type=int, default=768)
    from dataclasses import MISSING, fields

    from holomotion.src.algo.supermimic.config import SuperMimicConfig

    parser.set_defaults(
        **{
            field.name: field.default
            for field in fields(SuperMimicConfig)
            if field.default is not MISSING
        }
    )
    return parser
