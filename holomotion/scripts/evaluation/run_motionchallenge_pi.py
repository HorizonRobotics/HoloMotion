"""Evaluate and verify a compact MotionChallenge policy."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from motion_challenge.evaluation.reproduction import compare
from motion_challenge.evaluation.tensor_run import (
    evaluate as official_evaluate,
)
from motion_challenge.evaluation.tensor_verify import verify
from motion_challenge.resources import resource_root

from holomotion.scripts.evaluation import (
    supermimic_benchmark_policy as adapter,
)
from holomotion.scripts.evaluation.benchmark_copy import copy_files
from holomotion.scripts.evaluation.benchmark_checkpoint import (
    training_command_path,
)


def publish_traces_and_verify(destination, publish_root, jobs):
    result = destination / "result.json"
    names = [entry["path"] for entry in json.loads(result.read_text())["traces"]]
    script = Path(__file__).with_name("benchmark_copy.py")
    command = [
        sys.executable, str(script), "traces", destination,
        publish_root / destination.name,
    ]
    with subprocess.Popen(command) as upload:
        verify(result, jobs=jobs)
        if upload.wait():
            raise subprocess.CalledProcessError(upload.returncode, command)
    return {Path(destination.name) / name for name in names}


def publish_verified_files(source, target, published):
    metadata = []
    receipts = []
    for path in source.rglob("*"):
        name = path.relative_to(source)
        if path.is_file() and name not in published:
            if name.name == "verification.json":
                receipts.append(name)
            else:
                metadata.append(name)
    copy_files(source, target, metadata, 4, existing=True)
    copy_files(source, target, receipts, 4, existing=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output", "checkpoint", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--local-ordered-physics",
        dest="local_ordered_physics",
        action="store_true",
    )
    mode.add_argument(
        "--official-physics",
        dest="local_ordered_physics",
        action="store_false",
    )
    parser.set_defaults(local_ordered_physics=True)
    parser.add_argument("--verify-jobs", type=int, default=8)
    parser.add_argument("--repeat-rollout", action="store_true")
    parser.add_argument("--slots", type=int)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dataset", choices=("seed", "lafan"), default="seed")
    args = parser.parse_args()
    if args.verify_jobs < 1:
        parser.error("--verify-jobs must be positive")
    from holomotion.scripts.evaluation import mjwarp_repeatability
    from holomotion.src.evaluation.reference_tracking.canonical_gpu import (
        row_kernels,
    )

    evaluate = official_evaluate
    schedule = nullcontext
    fast_sources = {}
    optimize_seed = args.local_ordered_physics and args.dataset == "seed" and args.slots in (None, 256)
    if args.local_ordered_physics:
        from holomotion.scripts.evaluation.motionchallenge_fast import (
            physics,
            runner,
        )

        evaluate = runner.evaluate
        schedule = partial(physics.ordered_physics, optimize_seed=optimize_seed)
        fast_sources = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(runner.__file__).parent.glob("*.py"))
        }

    _, actor_config = adapter.load_policy(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output / "model"
    root.mkdir()
    weights = root / "weights"
    weights.mkdir()
    shutil.copyfile(args.checkpoint, weights / "policy.pt")
    receipt = args.checkpoint.with_name("request.json")
    if receipt.is_file():
        shutil.copyfile(receipt, weights / "request.json")
        command = training_command_path(receipt)
        if command.is_file():
            shutil.copyfile(command, weights / "training_command.json")
    shutil.copyfile(adapter.__file__, root / "tensor_adapter.py")

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    protocol = json.loads(
        (
            resource_root()
            / "suites"
            / args.dataset
            / "protocol.mjwarp311-no-linear-velocity-v1.json"
        ).read_text()
    )

    def write(name, value):
        path = root / name
        path.write_text(json.dumps(value, indent=2) + "\n")
        return sha(path)

    config = write(
        "policy.json",
        dict(
            **actor_config,
            reference_offsets_s=adapter.REFERENCE_OFFSETS,
        ),
    )
    admission = write(
        "admission.mjwarp.json",
        dict(
            status="local_development",
            description="Private checkpoint evaluation",
        ),
    )
    write(
        "runtime.mjwarp.json",
        dict(
            **(
                {
                    "local_graph_sources_sha256": fast_sources,
                    "local_row_transform_sha256": sha(
                        Path(row_kernels.__file__)
                    ),
                    "local_physics_schedule_sha256": sha(
                        Path(physics.__file__)
                    ),
                }
                if args.local_ordered_physics
                else {}
            ),
            history=actor_config["history"],
            state_access=protocol["state_access"],
            control_period_s=0.02,
            tensor_entrypoint="tensor_adapter:TensorSuperMimic",
            inference_config="policy.json",
            inference_config_sha256=config,
            reference_offsets_s=adapter.REFERENCE_OFFSETS,
            weights_sha256=sha(weights / "policy.pt"),
            observation_contract={"admission_sha256": admission},
        ),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output / "rollout"

    target = os.environ.get("HOLOMOTION_THREE_PUBLISH_ROOT")
    published = set()
    if target:
        publish_root = Path(target)
        publish_root.mkdir(parents=True, exist_ok=False)

    def rollout(destination):
        with schedule():
            evaluate(
                root, args.dataset, args.data, args.cache, destination, weights,
                slots=args.slots, device=args.device,
            )
        finish_rollout(destination)

    def finish_rollout(destination):
        if target:
            published.update(
                publish_traces_and_verify(destination, publish_root, args.verify_jobs)
            )
        else:
            verify(destination / "result.json", jobs=args.verify_jobs)

    rollout(output)
    if args.repeat_rollout or (args.dataset == "lafan" and not args.local_ordered_physics):
        repeat = args.output / "repeat"
        rollout(repeat)
        report = compare(output, repeat)
        report["physics_execution"] = (
            "local_ordered_mjwarp"
            if args.local_ordered_physics
            else "upstream_mjwarp"
        )
        report["identical_trajectory_bytes"] = (
            mjwarp_repeatability.trace_comparison(output, repeat)
        )
        if args.local_ordered_physics:
            report["local_repeatability_passed"] = (
                report["identical_trajectory_bytes"]
                and report["numerically_identical_metrics"]
            )
        (args.output / "reproduction.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(
            json.dumps(
                {
                    "changed_success_motions": report[
                        "changed_success_motions"
                    ],
                    "numerically_identical_metrics": report[
                        "numerically_identical_metrics"
                    ],
                    "identical_trajectory_bytes": report[
                        "identical_trajectory_bytes"
                    ],
                    "comparison": str(args.output / "reproduction.json"),
                }
            ),
            flush=True,
        )

        if args.local_ordered_physics:
            mjwarp_repeatability.require_repeatability(report)

    if target:
        publish_verified_files(args.output, publish_root, published)


if __name__ == "__main__":
    main()
