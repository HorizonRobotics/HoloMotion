"""Compare complete learning state and fixed-step evaluation across runs."""

import argparse
import json
from pathlib import Path

import torch

from holomotion.src.algo.supermimic.runtime.reproducibility import numerical_digest


LEARNING_FIELDS = (
    "wm",
    "pi",
    "critic",
    "opt_wm",
    "opt_pi",
    "opt_v",
    "schedule",
    "replay",
    "curriculum",
    "torch_rng",
    "cuda_rng",
    "python_rng",
    "numpy_rng",
)

OBSERVATIONAL_ARGUMENTS = {
    "output",
    "device",
    "max_hours",
    "checkpoint_minutes",
    "evaluate_minutes",
    "checkpoint_steps",
    "evaluate_steps",
    "log_steps",
    "release_phase_cache",
}


def numerical_contract(specification):
    """Reporting cadence may vary; training recipes and runtimes may not."""
    arguments = specification["arguments"]
    if (
        not arguments.get("deterministic")
        or arguments.get("budget_mode") != "steps"
    ):
        raise ValueError(
            "Repeatability qualification requires deterministic step-budget runs"
        )
    return dict(
        arguments={
            key: value
            for key, value in arguments.items()
            if key not in OBSERVATIONAL_ARGUMENTS
        },
        runtime={
            key: specification["runtime"][key]
            for key in (
                "torch",
                "mujoco",
                "warp",
                "mujoco_warp",
                "torch_cuda",
                "gpu",
                "cuda_allocator_backend",
            )
        },
    )


def compare(first, second):
    paths = [Path(first), Path(second)]
    bundles = [
        torch.load(
            path / "checkpoint_final.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        for path in paths
    ]
    fields = list(LEARNING_FIELDS)
    if all("repeatability_state" in b for b in bundles):
        fields.append("repeatability_state")
    else:
        raise ValueError("Run lacks physical/history repeatability evidence")
    components = {
        name: [numerical_digest(bundle[name]) for bundle in bundles]
        for name in fields
    }
    evaluation_fields = (
        "normalized_return",
        "failed_clips",
        "frame_weighted_normalized_return",
        "evaluated_clips",
        "clips",
        "reward_risk",
    )
    evaluated = [(path / "evaluation_final.json").is_file() for path in paths]
    if any(evaluated):
        if not all(evaluated):
            raise ValueError("Only one run has final evaluation")
        evaluations = [
            json.loads((p / "evaluation_final.json").read_text())
            for p in paths
        ]
        for name in evaluation_fields:
            components["evaluation/" + name] = [
                numerical_digest(e[name]) for e in evaluations
            ]
        # The last scheduled evaluation can supply evaluation_final.json.
        # Follow that report's actual trace, rather than assuming its filename.
        traces = [
            torch.load(
                p / e["rollout_file"],
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
            for p, e in zip(paths, evaluations)
        ]
        components["evaluation/trace"] = [numerical_digest(t) for t in traces]
    for name in (
        "source_sha256",
        "input_sha256",
        "generated_model_sha256",
        "physics",
        "parameters",
    ):
        components["contract/" + name] = [
            numerical_digest(b["specification"][name]) for b in bundles
        ]
    components["contract/recipe_and_runtime"] = [
        numerical_digest(numerical_contract(b["specification"]))
        for b in bundles
    ]
    curves = [
        json.loads((p / "training_reward_iteration_curve.json").read_text())
        for p in paths
    ]
    components["training/iteration_reward_curve"] = [
        numerical_digest(c) for c in curves
    ]
    mismatches = [
        name for name, values in components.items() if values[0] != values[1]
    ]
    return dict(
        passed=not mismatches,
        paths=[str(p) for p in paths],
        mismatches=mismatches,
        component_sha256=components,
        evaluation_compared=all(evaluated),
        exact_resume_claim=False,
        file_bytes_or_timing_compared=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.first, args.second)
    text = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(text)
    print(text)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
