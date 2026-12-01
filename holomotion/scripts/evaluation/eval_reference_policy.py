"""Run the three official suites or both training plants."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from holomotion.src.utils.artifacts import atomic_json


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["official"]:
        from holomotion.scripts.evaluation.official_benchmarks import (
            main as run_official,
        )

        return run_official(argv[1:])
    if argv[:1] == ["training-set"]:
        from holomotion.scripts.evaluation import eval_training_plants

        return eval_training_plants.main(argv[1:])
    parser = argparse.ArgumentParser(
        description="Run HumanTracker, LAFAN1 and BONES-SEED on one GPU"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat-rollout", action="store_true")
    args = parser.parse_args(argv)
    policy, output = args.checkpoint.resolve(), args.output.resolve()
    if not policy.is_file() or (output.exists() and any(output.iterdir())):
        parser.error(
            "Use an existing policy export and an empty output directory"
        )
    output.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                "bash",
                Path(__file__).with_name("run_official_three.sh"),
                policy,
                output,
                *(["--repeat-rollout"] if args.repeat_rollout else []),
            ],
            check=True,
        )
        from holomotion.scripts.evaluation.mjwarp_repeatability import (
            require_repeatability,
        )

        reports = {}
        for suite in ("lafan", "seed"):
            verified = json.loads(
                (
                    output / f"{suite}-ordered/rollout/verification.json"
                ).read_text()
            )
            if (
                verified.get("verification")
                != "independent_cpu_trace_recomputation_passed"
                or verified.get("clips")
                != {"lafan": 40, "seed": 129561}[suite]
            ):
                raise ValueError(f"Incomplete {suite} CPU verification")
            if not args.repeat_rollout:
                continue
            name = f"{suite}-ordered/reproduction.json"
            report = json.loads((output / name).read_text())
            require_repeatability(report)
            if report["physics_execution"] != "local_ordered_mjwarp":
                raise ValueError("MotionChallenge execution profiles differ")
            reports[suite] = name
        status = dict(
            completed=True,
            suites=["humantracker", "lafan", "seed"],
            motionchallenge_physics_execution="local_ordered_mjwarp",
            reproduction_reports=reports,
        )
    except BaseException as exc:
        atomic_json(
            output / "run_status.json",
            dict(
                completed=False,
                error=str(exc),
                reproduction_reports=[
                    name
                    for name in (
                        "seed-ordered/reproduction.json",
                        "lafan-ordered/reproduction.json",
                    )
                    if (output / name).is_file()
                ],
            ),
        )
        raise
    atomic_json(output / "run_status.json", status)
    return


if __name__ == "__main__":
    main()
