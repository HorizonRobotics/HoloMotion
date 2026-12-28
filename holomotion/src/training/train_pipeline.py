#!/usr/bin/env python3
"""Run BC, a selected DAgger round, RL, or the complete local v2.1 workflow."""
from __future__ import annotations

import argparse
from holomotion.src.utils.config_io import load_config
from copy import deepcopy
import json
from pathlib import Path

from holomotion.src.training.workflow import (
    DEFAULT_WORKFLOW, fit_for_stage, load_workflow, positive_int,
    run_all, run_stage, prepare_supervised_fit,
)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("stage", choices=("bc", "dagger", "rl", "all"))
    result.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    result.add_argument("--recipe", type=Path, help="Collection recipe, or RL recipe for the rl stage")
    result.add_argument("--rl-recipe", type=Path, help="Separate RL recipe for the complete workflow")
    result.add_argument("--config", type=Path, help="Fit or optimization YAML/JSON for this independent stage")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--work-dir", type=Path, help="Local cache storage; keep it alive during chained stages")
    result.add_argument("--gpus", type=int, default=8)
    result.add_argument("--phase", choices=("base", "finetune"), default="base")
    result.add_argument("--round", type=int, dest="round_number")
    result.add_argument("--parent-checkpoint", type=Path)
    result.add_argument("--parent-step", type=int)
    result.add_argument("--critic-checkpoint", type=Path)
    result.add_argument("--teacher-replay", type=Path)
    result.add_argument("--previous-replay", type=Path, action="append", default=[])
    result.add_argument("--previous-packed-root", type=Path)
    result.add_argument("--packed-root", type=Path, help="Fit only from a verified packed cache")
    result.add_argument("--kl-step-offset", type=int)
    result.add_argument("--dry-run", action="store_true", help="Print the resolved request without executing or writing")
    return result


def _replace_checkpoint(fit, path, step):
    if path is not None:
        value = str(path.resolve())
        if fit.get("source_checkpoint") not in (None, value) and any(
            fit.get("source_checkpoint_" + key) is not None for key in ("bytes", "sha256")
        ):
            raise ValueError("Update the source checkpoint pins before overriding its path")
        fit["source_checkpoint"] = value
    if step is not None:
        fit["required_initial_step"] = positive_int(step, "parent-step")


def build_request(args):
    positive_int(args.gpus, "gpus")
    workflow = load_workflow(args.workflow)
    output = str(args.output.resolve())
    if args.rl_recipe and args.stage != "all":
        raise ValueError("--rl-recipe is only valid for the complete workflow; use --recipe for RL")
    if args.round_number is not None and args.stage != "dagger":
        raise ValueError("--round is only valid for DAgger")
    if args.stage == "all":
        if args.config or args.parent_checkpoint or args.parent_step is not None or args.previous_replay or args.previous_packed_root or args.kl_step_offset is not None:
            raise ValueError("Configure the complete workflow with --workflow; parents come from its own stages")
        if args.packed_root and not args.teacher_replay:
            raise ValueError("A complete workflow using packed BC data also needs Teacher replay for DAgger")
        if args.recipe:
            workflow["recipe"] = load_config(args.recipe)
        if args.rl_recipe:
            from holomotion.src.env.mjlab.task_config import bind_preset_config_dir
            workflow["rl_recipe"] = bind_preset_config_dir(load_config(args.rl_recipe), args.rl_recipe)
        if args.critic_checkpoint:
            value = str(args.critic_checkpoint.resolve())
            common = workflow["rl_common"]
            if common.get("critic_source_checkpoint") != value and any(
                common.get("critic_source_checkpoint_" + key) is not None for key in ("bytes", "sha256")
            ):
                raise ValueError("Update Critic checkpoint pins before overriding its path")
            common["critic_source_checkpoint"] = value
        return dict(stage="all", workflow=workflow, output=output, gpus=args.gpus,
                    teacher_replay=None if args.teacher_replay is None else str(args.teacher_replay.resolve()),
                    packed_root=None if args.packed_root is None else str(args.packed_root.resolve()))
    if args.recipe:
        recipe = load_config(args.recipe)
        if args.stage == "rl":
            from holomotion.src.env.mjlab.task_config import bind_preset_config_dir
            bind_preset_config_dir(recipe, args.recipe)
    else:
        recipe = deepcopy(workflow["rl_recipe" if args.stage == "rl" else "recipe"])
    fit = load_config(args.config) if args.config else fit_for_stage(workflow, args.stage, args.phase)
    fit["expected_world_size"] = args.gpus
    plan = dict(stage=args.stage, output=output, gpus=args.gpus, recipe=recipe, fit=fit)
    if args.stage == "rl":
        if any((args.teacher_replay, args.packed_root, args.previous_packed_root, args.previous_replay)) or args.kl_step_offset is not None:
            raise ValueError("RL uses motion manifests and a parent Actor, not supervised replay")
        _replace_checkpoint(fit, args.parent_checkpoint, args.parent_step)
        if not fit.get("source_checkpoint"):
            raise ValueError("Independent RL requires a source checkpoint")
        if args.critic_checkpoint:
            if any(fit.get("critic_source_checkpoint_" + key) is not None for key in ("bytes", "sha256")):
                if str(args.critic_checkpoint.resolve()) != fit.get("critic_source_checkpoint"):
                    raise ValueError("Update Critic checkpoint pins before overriding its path")
            fit["critic_source_checkpoint"] = str(args.critic_checkpoint.resolve())
        return plan
    if args.rl_recipe or args.critic_checkpoint:
        raise ValueError("RL-only arguments cannot be used by a supervised stage")
    fit = prepare_supervised_fit(fit, recipe)
    plan["fit"] = fit
    plan.update(collection=deepcopy(workflow["collection"][args.stage]),
                teacher_replay=None if args.teacher_replay is None else str(args.teacher_replay.resolve()),
                packed_root=None if args.packed_root is None else str(args.packed_root.resolve()),
                previous_packed_root=None if args.previous_packed_root is None else str(args.previous_packed_root.resolve()))
    if args.stage == "bc":
        if args.parent_checkpoint or args.parent_step or args.previous_replay or args.kl_step_offset is not None:
            raise ValueError("BC does not consume a student parent or DAgger rounds")
        return plan
    number = positive_int(1 if args.round_number is None else args.round_number, "round")
    source = args.parent_checkpoint or fit.get("finetune_checkpoint")
    if source is None:
        raise ValueError("Independent DAgger requires --parent-checkpoint or finetune_checkpoint")
    step = args.parent_step if args.parent_step is not None else fit.get("required_initial_step")
    if step is None:
        step = workflow["bc"]["steps"] if number == 1 else workflow["dagger"]["steps"]
    if args.parent_checkpoint and fit.get("finetune_checkpoint") not in (None, str(args.parent_checkpoint.resolve())):
        if any(fit.get("finetune_checkpoint_" + key) is not None for key in ("bytes", "sha256")):
            raise ValueError("Update DAgger checkpoint pins before overriding its path")
    parent = dict(path=str(Path(source).resolve()), step=positive_int(step, "parent step"))
    for key in ("bytes", "sha256"):
        if fit.get("finetune_checkpoint_" + key) is not None:
            parent[key] = fit["finetune_checkpoint_" + key]
    if not plan["packed_root"] and not fit.get("packed_root"):
        if not plan["teacher_replay"]:
            raise ValueError("DAgger collection requires --teacher-replay from BC, or use --packed-root for fitting")
        if len(args.previous_replay) != number - 1:
            raise ValueError("Pass every earlier DAgger replay in order with --previous-replay")
    offset = args.kl_step_offset
    if offset is None:
        offset = fit.get("kl_step_offset", workflow["bc"]["steps"] + (number - 1) * workflow["dagger"]["steps"])
    if type(offset) is not int or offset < 0:
        raise ValueError("KL step offset must be a nonnegative integer")
    plan.update(parent=parent, dagger_round=number, kl_step_offset=offset,
                previous_replays=[str(p.resolve()) for p in args.previous_replay])
    return plan


def execute_request(request, work=None, *, runner=None):
    root = Path(request["output"])
    work = Path(work) if work else root / "work"
    if request["stage"] == "all":
        return run_all(request["workflow"], root, request["gpus"], work=work,
                       teacher_replay=request.get("teacher_replay"),
                       packed_root=request.get("packed_root"), runner=runner)
    if root.exists():
        raise FileExistsError(root)
    return run_stage(request, work, runner=runner)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        request = build_request(args)
        if args.dry_run:
            print(json.dumps(request, indent=2))
            return 0
        result = execute_request(request, args.work_dir)
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as error:
        parser().exit(2, f"train_v21: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
