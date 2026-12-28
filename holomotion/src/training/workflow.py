"""Platform-independent phase orchestration for the v2.1 training modules.

This module prepares data and starts local torchrun children. Resource allocation,
container setup and cluster submission belong to the caller.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from holomotion.src.utils.config_io import load_config

MODULES = {
    "collect": "holomotion.src.algo.distillation.mjlab_rollout",
    "index": "holomotion.src.data.rollout.episode_index",
    "pack": "holomotion.src.data.rollout.packed_data",
    "fit": "holomotion.src.training.train_distillation",
    "rl": "holomotion.src.training.train_mbrl",
}
DEFAULT_WORKFLOW = Path(__file__).resolve().parents[2] / "config/training/motion_tracking/v21_flow.yaml"


def read_json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json(path, value):
    """Publish a new input or result, without replacing an earlier run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def require_file(path, *, size=None, sha256=None):
    from holomotion.src.utils.runtime_inputs import verify_input_file
    try:
        result = verify_input_file("training input", path,
                                   expected_bytes=size, expected_sha256=sha256)
    except FileNotFoundError as error:
        raise ValueError(f"Missing or empty input: {path}") from error
    return Path(result["path"])


def load_workflow(path=DEFAULT_WORKFLOW):
    path = Path(path).resolve()
    value = load_config(path)
    if value.get("schema_version") != 1:
        raise ValueError("Unsupported workflow schema_version")
    result = deepcopy(value)
    for key in ("recipe", "rl_recipe", "bc", "dagger", "rl_common", "rl_base", "rl_finetune"):
        if key not in value:
            raise ValueError(f"Workflow lacks {key}")
        target = Path(value[key])
        if not target.is_absolute():
            target = path.parent / target
        result[key] = load_config(target)
        if key == "rl_recipe":
            from holomotion.src.env.mjlab.task_config import bind_preset_config_dir
            bind_preset_config_dir(result[key], target)
    positive_int(result.get("dagger_rounds"), "dagger_rounds")
    return result


def fit_for_stage(workflow, stage, phase="base"):
    if stage in ("bc", "dagger"):
        return deepcopy(workflow[stage])
    if stage in ("mbrl", "rl"):
        if phase not in ("base", "finetune"):
            raise ValueError("RL phase must be base or finetune")
        return deepcopy({**workflow["rl_common"], **workflow["rl_" + phase]})
    raise ValueError(f"Unknown training stage: {stage}")


def prepare_supervised_fit(fit, recipe):
    result = deepcopy(fit)
    result.setdefault("model", deepcopy(recipe["student"]["model"]))
    if "source_probabilities" not in result and recipe.get("dataset", {}).get("source_probabilities"):
        from holomotion.src.data.rollout.reference_selection import dataset_source_probabilities
        result["source_probabilities"] = dataset_source_probabilities(recipe["dataset"])
    return result


def scale_smoke_fit(stage, fit, gpus):
    """Preserve the existing short-test total batch budget across local ranks."""
    result = deepcopy(fit)
    positive_int(gpus, "gpus")
    result["expected_world_size"] = gpus
    for key in (("num_envs", "wm_batch_size", "actor_batch_size")
                if stage in ("mbrl", "rl") else ("batch_size",)):
        value = positive_int(result[key], key)
        if value % gpus:
            raise ValueError(f"{key} does not divide into {gpus} equal rank-local batches")
        result[key] = value // gpus
    return result


def _collection(plan):
    if plan.get("collection") is not None:
        return deepcopy(plan["collection"])
    if plan.get("profile") != "smoke":
        raise ValueError("An explicit collection budget is required")
    gpus = plan["gpus"]
    return dict(num_envs=32, cache_clips=128, max_reference_clips=0,
                max_seconds=3600, writer_workers=2,
                train_steps_per_rank=8192 // gpus,
                val_steps_per_rank=4096 // gpus,
                dagger_steps_per_rank=8192 // gpus)


class _StageExecution:
    """Paths and subprocess launching shared by the independent stages."""

    def __init__(self, plan, root, work, gpus, recipe_path, runner):
        self.plan, self.root, self.work = plan, root, work
        self.gpus, self.recipe_path, self.runner = gpus, recipe_path, runner
        self.prefix = [sys.executable, "-m"]
        self.ddp = [*self.prefix, "torch.distributed.run", "--standalone",
                    f"--nproc_per_node={gpus}", "--module"]

    def invoke(self, module, *arguments, distributed=False):
        argv = [*(self.ddp if distributed else self.prefix), module, *map(str, arguments)]
        print(json.dumps(dict(module=module, argv=argv)), flush=True)
        environment = dict(os.environ)
        for key, name in (("HOLOMOTION_RUN_ID", "run_id"), ("HOLOMOTION_PACKAGE_SOURCE_SHA256", "source_sha256")):
            if self.plan.get(name):
                environment[key] = str(self.plan[name])
        result = (self.runner(argv) if self.runner is not None else subprocess.run(argv, env=environment, check=True))
        if type(getattr(result, "returncode", None)) is int and result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, argv)


def _fit_supervised(execution, fit):
    root, gpus, invoke = execution.root, execution.gpus, execution.invoke
    output = root / "fit"
    fit.update(output=str(output), expected_world_size=gpus)
    fit_path = root / "fit.json"
    write_json(fit_path, fit)
    invoke(MODULES["fit"], "--config", fit_path, "--preflight")
    invoke(MODULES["fit"], "--config", fit_path, distributed=True)
    report = read_json(output / "COMPLETE.json")
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()
            if line.strip()]
    rows = [row for row in rows if row.get("kind") == "train"]
    if (report.get("status") != "completed" or report["last_step"] != fit["steps"]
            or not rows or any(not math.isfinite(row[key])
                               for row in rows for key in ("loss", "grad_norm"))):
        raise ValueError("Supervised stage did not complete finite optimizer updates")
    checkpoint = require_file(output / f"model_{report['last_step']}.pt")
    return dict(updates=report["last_step"], checkpoint=str(checkpoint))


def _run_teacher_stage(execution, fit):
    plan, root, gpus = execution.plan, execution.root, execution.gpus
    invoke = execution.invoke
    source = require_file(plan["teacher_config"], sha256=plan["teacher_config_sha256"])
    shutil.copyfile(source, root / "teacher.yaml")
    invoke("holomotion.src.training.train_ppo_mjlab",
           "--config-path", root, "--config-name", "teacher", distributed=True)
    output, step = root / "teacher", fit["final_iteration"]
    for rank in range(gpus):
        receipt = read_json(output / f"startup_rank_{rank:04d}.json")
        if receipt["rank"] != rank or receipt["setup_complete"] is not True:
            raise ValueError(f"Teacher rank {rank} did not finish setup")
    result = dict(teacher_iteration=step,
                  checkpoint=str(require_file(output / f"model_{step}.pt")))
    return result


def _run_mbrl_stage(execution, fit):
    root, gpus = execution.root, execution.gpus
    recipe_path, invoke = execution.recipe_path, execution.invoke
    if fit.get("expected_world_size", gpus) != gpus:
        raise ValueError("RL rank count differs from the execution request")
    fit.setdefault("expected_world_size", gpus)
    spec_path, output = root / "optimization.json", root / "optimization"
    write_json(spec_path, fit)
    args = ("--recipe", recipe_path, "--spec", spec_path, "--output", output)
    invoke(MODULES["rl"], *args, "--preflight")
    invoke(MODULES["rl"], *args, distributed=True)
    report = read_json(output / "COMPLETE.json")
    expected = fit.get("actor_updates", fit.get("cycles", 50000))
    cycles = report.get("cycles", [])
    if (report.get("status") != "completed" or report["actor_updates"] < expected
            or report["collected_transitions_per_rank"] <= 0 or not cycles
            or any(not math.isfinite(row["actor"]["actor_loss"]) for row in cycles)):
        raise ValueError("RL stage did not complete finite Actor updates")
    result = dict(actor_updates=report["actor_updates"],
                  checkpoint=str(require_file(report["final_checkpoint"])))
    return result


def _run_supervised_stage(execution, fit):
    plan, root, work = execution.plan, execution.root, execution.work
    stage, gpus = plan["stage"], execution.gpus
    recipe_path, invoke = execution.recipe_path, execution.invoke
    positive_int(fit["steps"], "supervised steps")
    if fit.get("expected_world_size", gpus) != gpus:
        raise ValueError("Supervised rank count differs from the execution request")
    parent, round_number = None, None
    if stage == "dagger":
        round_number = positive_int(plan.get("dagger_round", 1), "dagger_round")
        parent = plan.get("parent")
        if parent is None:
            raise ValueError("Independent DAgger requires an explicit parent checkpoint")
        require_file(parent["path"], size=parent.get("bytes"), sha256=parent.get("sha256"))
        positive_int(parent["step"], "parent step")
        fit.update(finetune_checkpoint=parent["path"],
                   required_initial_step=parent["step"], finetune_use_ema=True,
                   kl_step_offset=plan.get("kl_step_offset",
                       fit.get("kl_step_offset", parent["step"])),
                   dagger_round=round_number)
        for key in ("bytes", "sha256"):
            if parent.get(key) is not None:
                fit["finetune_checkpoint_" + key] = parent[key]
        fit.setdefault("new_data_fraction", .8)
    packed = plan.get("packed_root", fit.get("packed_root"))
    teacher = plan.get("teacher_replay")
    replays = list(plan.get("previous_replays", []))
    acceptance = {}
    if not packed:
        if stage == "dagger":
            if len(replays) != round_number - 1:
                raise ValueError("DAgger requires every earlier round's replay, in order")
            for previous in replays:
                if not Path(previous).is_dir():
                    raise ValueError(f"Earlier DAgger replay directory is missing: {previous}")
        collection = _collection(plan)
        teacher = Path(teacher) if teacher else root / "teacher-replay"
        common = ["--recipe", recipe_path]
        for option, key in (("--num-envs", "num_envs"), ("--cache-clips", "cache_clips"),
                            ("--max-reference-clips", "max_reference_clips"),
                            ("--episode-steps", "episode_steps"), ("--max-seconds", "max_seconds"),
                            ("--writer-workers", "writer_workers"), ("--writer-pending", "writer_pending")):
            if key in collection:
                common.extend((option, collection[key]))
        if "episode_steps" not in collection:
            common.extend(("--episode-steps", 128))
        if not plan.get("teacher_replay"):
            for split, key in (("train", "train_steps_per_rank"), ("val", "val_steps_per_rank")):
                invoke(MODULES["collect"], *common, "--output", teacher, "--split", split,
                       "--steps-per-rank", positive_int(collection[key], key), distributed=True)
        elif not teacher.is_dir():
            raise ValueError(f"Teacher replay directory is missing: {teacher}")
        if stage == "dagger":
            replay = root / "dagger-replay"
            invoke(MODULES["collect"], *common, "--output", replay, "--split", "train",
                   "--steps-per-rank", positive_int(collection["dagger_steps_per_rank"], "DAgger steps"),
                   "--stage", "dagger", "--dagger-round", round_number,
                   "--student-checkpoint", parent["path"], "--student-step", parent["step"],
                   "--learner-prefix-min", collection.get("learner_prefix_min", 10),
                   "--learner-prefix-max", collection.get("learner_prefix_max", 50),
                   "--batch-state-transfers", "--gpu-student-inputs", distributed=True)
            records = [read_json(replay / "train" / f"rank_{rank:04d}/COMPLETE.json")
                       for rank in range(gpus)]
            if any(row.get("status") != "completed" or row["rank"] != rank
                   or row["world_size"] != gpus
                   or min(row["accepted_steps"], row["student_executed_steps"]) <= 0
                   for rank, row in enumerate(records)):
                raise ValueError("DAgger did not execute the student and record labels on every rank")
            acceptance.update(dagger_steps=sum(row["accepted_steps"] for row in records),
                              student_steps=sum(row["student_executed_steps"] for row in records))
            replays.append(str(replay))
        index, packed = root / "episodes.json", work / "packed"
        args = ["--teacher-replay", teacher]
        for replay in replays:
            args.extend(("--dagger-replay", replay))
        invoke(MODULES["index"], *args, "--recipe", recipe_path, "--output", index)
        args = ["--manifest", index, "--output", packed,
                "--workers", plan.get("packing_workers", 4),
                "--sparse-localization-noise-m",
                plan["recipe"].get("collection", {}).get("localization_noise_m", .01)]
        if plan.get("previous_packed_root"):
            args.extend(("--reuse-packed-root", plan["previous_packed_root"]))
        invoke(MODULES["pack"], *args)
    fit.setdefault("model", deepcopy(plan["recipe"].get("student", {}).get("model", {})))
    fit["packed_root"] = str(packed)
    result = dict(**acceptance, **_fit_supervised(execution, fit),
                  packed_root=str(packed),
                  teacher_replay=None if teacher is None else str(teacher),
                  dagger_replays=replays)
    return result


def run_stage(plan, work, *, runner=None):
    """Execute one independent stage using already prepared local dependencies.

    The caller supplies an output identity, resolved recipe/spec and rank count.
    A custom runner is useful for workflow tests; it receives the exact argv.
    Existing training modules remain responsible for learning and data checks.
    """
    plan = deepcopy(plan)
    stage = plan["stage"]
    if stage not in ("teacher", "bc", "dagger", "mbrl", "rl"):
        raise ValueError(f"Unknown training stage: {stage}")
    gpus = positive_int(plan["gpus"], "gpus")
    root, work = Path(plan["output"]).resolve(), Path(work).resolve()
    root.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    write_json(root / "pipeline_plan.json", plan)
    recipe_path = root / "recipe.json"
    write_json(recipe_path, plan["recipe"])
    execution = _StageExecution(plan, root, work, gpus, recipe_path, runner)
    try:
        fit = deepcopy(plan["fit"])
        if stage == "teacher":
            result = _run_teacher_stage(execution, fit)
        elif stage in ("mbrl", "rl"):
            result = _run_mbrl_stage(execution, fit)
        else:
            result = _run_supervised_stage(execution, fit)
        write_json(root / "STAGE_COMPLETE.json", dict(stage=stage, **result))
        return result
    except BaseException as error:
        write_json(root / "STAGE_FAILED.json", dict(stage=stage, error_type=type(error).__name__,
                   error=str(error), traceback=traceback.format_exc()))
        raise


def run_all(workflow, output, gpus, *, work=None, recipe=None, rl_recipe=None, teacher_replay=None, packed_root=None, runner=None):
    """BC, all DAgger rounds, RL base training, then RL fine-tuning."""
    output = Path(output).resolve()
    recipe = deepcopy(recipe or workflow["recipe"])
    rl_recipe = deepcopy(rl_recipe or workflow["rl_recipe"])
    require_file(recipe["teacher"]["saved_config"])
    from holomotion.src.env.mjlab.task_config import environment_config_source
    environment_config_source(rl_recipe)
    for current in (recipe, rl_recipe):
        for split in ("train", "val"):
            require_file(current["dataset"][split + "_manifest"])
    require_file(Path(recipe["teacher"]["actor_directory"]) / "model.safetensors")
    for phase in ("base", "finetune"):
        settings = fit_for_stage(workflow, "rl", phase)
        if any(settings.get("source_checkpoint_" + key) is not None for key in ("bytes", "sha256")):
            raise ValueError("A chained RL config must not pin an unrelated parent checkpoint")
        if settings.get("critic_enabled", True) and settings.get("critic_backend", "native_ppo") == "native_ppo":
            require_file(settings["critic_source_checkpoint"])
    output.mkdir(parents=True, exist_ok=False)
    work = Path(work).resolve() if work else output / "work"
    collection = workflow["collection"]
    def execute(name, stage, fit, **inputs):
        fit = deepcopy(fit)
        fit["expected_world_size"] = gpus
        plan = dict(stage=stage, output=str(output / name), gpus=gpus,
                    recipe=recipe if stage in ("bc", "dagger") else rl_recipe,
                    fit=prepare_supervised_fit(fit, recipe) if stage in ("bc", "dagger") else deepcopy(fit), **inputs)
        return run_stage(plan, work / name, runner=runner)
    try:
        bc = execute("bc", "bc", workflow["bc"], collection=collection["bc"],
                     teacher_replay=teacher_replay, packed_root=packed_root)
        previous, packed, replays = bc, bc["packed_root"], []
        cumulative = bc["updates"]
        rounds = positive_int(workflow["dagger_rounds"], "dagger_rounds")
        for number in range(1, rounds + 1):
            current = execute(f"dagger_round_{number:02d}", "dagger", workflow["dagger"],
                collection=collection["dagger"], dagger_round=number,
                teacher_replay=bc["teacher_replay"], previous_replays=list(replays),
                previous_packed_root=packed,
                parent=dict(path=previous["checkpoint"], step=previous["updates"]),
                kl_step_offset=cumulative)
            cumulative += current["updates"]
            previous, packed, replays = current, current["packed_root"], current["dagger_replays"]
        base = fit_for_stage(workflow, "rl", "base")
        base.update(source_checkpoint=previous["checkpoint"], required_initial_step=previous["updates"])
        for key in ("source_checkpoint_bytes", "source_checkpoint_sha256"):
            if base.get(key) is not None:
                raise ValueError("A chained RL base config must not pin an unrelated parent checkpoint")
        base_result = execute("rl_base", "rl", base)
        final = fit_for_stage(workflow, "rl", "finetune")
        final.update(source_checkpoint=base_result["checkpoint"], required_initial_step=base_result["actor_updates"])
        for key in ("source_checkpoint_bytes", "source_checkpoint_sha256"):
            if final.get(key) is not None:
                raise ValueError("A chained RL fine-tuning config must not pin an unrelated parent checkpoint")
        result = execute("rl_finetune", "rl", final)
        write_json(output / "PIPELINE_COMPLETE.json", result)
        return result
    except BaseException as error:
        write_json(output / "PIPELINE_FAILED.json", dict(error=str(error), traceback=traceback.format_exc()))
        raise
