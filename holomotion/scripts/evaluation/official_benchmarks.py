"""Run a released reference or native policy in a pinned evaluator."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

HT = "492f128dc903d1c859d2ff535c549c149f9adda8"
SIM2REAL = "0962762449a902eae0646d108cd57b355d79e093"
MC = "f323b5440c8697b2ec1dd9e13313298f520dd04f"
CORE = "e4b5c723dcc96be7ede18eb1277ef6ec447e2df0"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Official release checksum mismatch: {path}")


def checkout(root, revision, clean=True):
    head = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()
    if head != revision:
        raise ValueError(f"{root} must be at {revision}, found {head}")
    if clean:
        subprocess.run(
            ["git", "-C", root, "diff", "--quiet", "HEAD", "--"], check=True
        )


def verify_humantracker_results(path, manifest):
    rows = json.loads(manifest.read_text())
    data = json.loads(path.read_text())
    overall = data["overall_summary"]
    expected = [(r["category"], Path(r["path"]).name) for r in rows]
    observed = [
        (r["category"], r["file_name"]) for r in data["per_trajectory"]
    ]
    if (
        sorted(expected) != sorted(observed)
        or overall["valid"] != len(rows)
        or overall["total"] != len(rows)
        or overall["error_count"]
    ):
        raise ValueError(
            "HumanTracker reported missing or invalid trajectories"
        )


def humantracker(args):
    root = args.source.resolve()
    data = args.data.resolve()
    sim = root / "thirdparty/sim2real"
    checkout(root, HT)
    checkout(sim, SIM2REAL, clean=False)
    for patch in sorted(
        (root / "thirdparty/patches/sim2real").glob("*.patch")
    ):
        subprocess.run(
            ["git", "-C", sim, "apply", "--reverse", "--check", patch],
            check=True,
        )
    manifest = data / "test.json"
    verify_file(
        manifest,
        "fdfb77ef7fce280658f61070722c1a241df1d84ec214a58a4dcb006a743364d2",
    )
    inventory = Path(__file__).with_name("humantracker-e93959fe.sha256")
    for row in inventory.read_text().splitlines():
        sha, name = row.split("  ", 1)
        verify_file(data / name, sha)
    reward = args.reward.resolve()
    verify_file(
        reward,
        "f1bec3c1a6f8596bda0b5aa2891a8c8e3b90d7f24c1f3eb7068ac760393adca0",
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(root / "src"), str(Path(__file__).resolve().parents[3]))
        ),
        ANY4HDMI_QPOS_CACHE_ROOT=str(output / "fk-cache"),
        ANY4HDMI_CACHE_BUILD_NUM_WORKERS="0",
        SIM2REAL_ORT_NUM_THREADS="1",
    )
    python = sim / ".venv/bin/python"
    version = subprocess.check_output(
        [python, "-c", "import mujoco;print(mujoco.__version__)"],
        cwd=root,
        env=env,
        text=True,
    ).strip()
    if version != "3.10.0":
        raise ValueError(
            f"sim2real lock requires MuJoCo 3.10.0, found {version}"
        )
    if args.motion_view is None and not args.checkpoint:
        raise ValueError(
            "Released HoloMotion needs --motion-view on the dataset filesystem"
        )
    view = args.motion_view.resolve() if args.motion_view else output
    common = ["--mocap_path", data, "--test_json", manifest]
    if not args.checkpoint:
        policy_sha = (
            "859174937272747e762075db482e2b8d05d40dacb3a09884fc9d7d42086bbffe"
        )
        for row in (
            (root / "src/humantracker/eval/sim2real/assets.sha256")
            .read_text()
            .splitlines()
        ):
            sha, name = row.split(maxsplit=1)
            if name.startswith("checkpoints/holomotion/v1_4_0/"):
                verify_file(sim / name, sha)
        subprocess.run(
            [
                python,
                "-m",
                "humantracker.eval.sim2real.prepare_motion_view",
                *common,
                "--output",
                view,
            ],
            cwd=root,
            env=env,
            check=True,
        )
    policy = [
        "humantracker.eval.eval_parallel_tracker",
        "--tracker",
        "holomotion",
        "--sim2real_root",
        sim,
    ]
    if (
        args.prepared_references or args.trace_policy_step
    ) and not args.checkpoint:
        raise ValueError(
            "Fast inference requires a native SuperMimic checkpoint"
        )
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        policy_sha = file_sha256(checkpoint)
        policy = [
            "holomotion.scripts.evaluation.run_humantracker_pi",
            "--tracker",
            "supermimic-compact",
            "--checkpoint",
            checkpoint,
            "--policy-sha256",
            policy_sha,
        ]
        if args.prepared_references:
            policy.append("--prepared-references")
        if args.trace_policy_step:
            policy.append("--trace-policy-step")
    subprocess.run(
        [
            python,
            "-m",
            *policy,
            "--motion_view",
            view,
            *common,
            "--rm_checkpoint",
            reward,
            "--rm_device",
            "cuda:0",
            "--termination_metric",
            "whole_body",
            "--workers",
            str(args.workers),
            "--seed",
            "0",
            "--output_json",
            output / "result.json",
        ],
        cwd=root,
        env=env,
        check=True,
    )

    verify_humantracker_results(output / "result.json", manifest)
    (output / "benchmark_inputs.json").write_text(
        json.dumps(
            {
                "humantracker_commit": HT,
                "sim2real_commit": SIM2REAL,
                "mujoco_version": version,
                "test_json_sha256": hashlib.sha256(
                    manifest.read_bytes()
                ).hexdigest(),
                "policy": "supermimic-compact"
                if args.checkpoint
                else "holomotion",
                "policy_sha256": policy_sha,
                "prepared_references": args.prepared_references,
                "trace_policy_step": args.trace_policy_step,
            },
            indent=2,
        )
        + "\n"
    )


def motionchallenge(args):
    slots = [] if args.slots is None else ["--slots", str(args.slots)]
    if args.local_ordered_physics is None:
        args.local_ordered_physics = bool(args.checkpoint)
    if args.local_ordered_physics and not args.checkpoint:
        raise ValueError(
            "--local-ordered-physics requires a private checkpoint"
        )
    if args.slots is not None and args.slots < 1:
        raise ValueError("--slots must be positive")
    if args.repeat_rollout and not args.checkpoint:
        raise ValueError("--repeat-rollout requires a private checkpoint")
    root = args.source.resolve()
    checkout(root, MC)
    checkout(root / "MotionChallenge-Core", CORE)
    data = args.data.resolve()
    dataset = args.benchmark.split("-", 1)[1]
    if dataset == "lafan":
        if args.prepared_source:
            raise ValueError("--prepared-source is specific to BONES-SEED")
        manifest = root / "MotionChallenge-Core/suites/lafan/dataset.json"
        for entry in json.loads(manifest.read_text())["files"]:
            verify_file(data / entry["path"], entry["sha256"])
    else:
        verify_file(
            data,
            "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a",
        )
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if args.prepared_source:
        from holomotion.scripts.evaluation.seed_prepared_cache import stage

        cache = args.cache.resolve() / "prepared"
        stage(args.prepared_source.resolve(), cache, root)
    if args.checkpoint:
        subprocess.run(
            [
                *(
                    [root / ".venv/bin/python"]
                    if (root / ".venv/bin/python").is_file()
                    else ["uv", "run", "--locked", "python"]
                ),
                "-m",
                "holomotion.scripts.evaluation.run_motionchallenge_pi",
                *slots,
                *(["--repeat-rollout"] if args.repeat_rollout else []),
                "--verify-jobs",
                str(args.verify_jobs),
                "--local-ordered-physics"
                if args.local_ordered_physics
                else "--official-physics",
                "--dataset",
                dataset,
                "--checkpoint",
                args.checkpoint.resolve(),
                "--data",
                data,
                "--output",
                output,
                "--cache",
                args.cache.resolve() / "prepared",
                "--device",
                args.device,
            ],
            cwd=root,
            env=dict(
                os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[3])
            ),
            check=True,
        )
        return
    subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "python",
            "evaluate.py",
            "--verify-jobs",
            str(args.verify_jobs),
            *slots,
            "--cache",
            args.cache.resolve(),
            "--dataset",
            dataset,
            "--data-format",
            "original",
            "--data",
            data,
            "--output",
            output,
            "--device",
            args.device,
        ],
        cwd=root,
        check=True,
    )


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    benchmarks = parser.add_subparsers(dest="benchmark", required=True)
    ht = benchmarks.add_parser("humantracker")
    ht.add_argument("--reward", type=Path, required=True)
    ht.add_argument(
        "--motion-view",
        type=Path,
        help="Writable hard-link view on dataset filesystem",
    )
    ht.add_argument("--trace-policy-step", action="store_true")
    ht.add_argument("--prepared-references", action="store_true")
    ht.add_argument("--workers", type=int, default=16)
    mc = benchmarks.add_parser(
        "motionchallenge-seed", aliases=["motionchallenge-lafan"]
    )
    mode = mc.add_mutually_exclusive_group()
    mode.add_argument(
        "--local-ordered-physics",
        default=None,
        action="store_true",
        help="Use the private ordered MJWarp launch profile",
    )
    mode.add_argument(
        "--official-physics",
        dest="local_ordered_physics",
        action="store_false",
        default=None,
        help="Use the upstream MotionChallenge evaluator and physics schedule",
    )
    mc.add_argument("--repeat-rollout", action="store_true", help="Repeat private policy replay and compare trajectories")
    mc.add_argument("--verify-jobs", type=int, default=8)
    mc.add_argument("--slots", type=int, help="Concurrent simulation worlds")
    mc.add_argument("--device", default="cuda:0")
    mc.add_argument(
        "--prepared-source",
        type=Path,
        help="Published cache directory on the mounted bucket",
    )
    mc.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache/MotionChallenge",
    )
    for sub in (ht, mc):
        sub.add_argument(
            "--checkpoint",
            type=Path,
            help="Native compact H8 or H32 SuperMimic policy.pt",
        )
        sub.add_argument(
            "--source",
            type=Path,
            required=True,
            help="Prepared official model/evaluator checkout",
        )
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.benchmark == "humantracker":
        humantracker(args)
    else:
        motionchallenge(args)
