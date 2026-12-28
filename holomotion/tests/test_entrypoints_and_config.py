"""Public CLI entrypoints, configuration composition, source layering, and v2.1 pipeline workflow tests."""
from __future__ import annotations


# ============================================================================
# Merged from test_config_composition.py
# ============================================================================

"""Configuration composition contracts: values, paths, stages, and entry points."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from holomotion.src.utils.config_io import load_config
from holomotion.src.training.workflow import (
    fit_for_stage,
    load_workflow,
    read_json,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "holomotion/config"


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_nested_includes_use_the_owning_file_not_cwd(tmp_path, monkeypatch):
    write(tmp_path / "shared/model.json", {"width": 32, "depth": 6})
    write(tmp_path / "shared/base.json", {"model": {"$include": "model.json"}})
    path = write(
        tmp_path / "run/spec.json",
        {"$include": "../shared/base.json", "seed": 0},
    )
    monkeypatch.chdir(tmp_path / "run")
    assert load_config(path) == {"model": {"width": 32, "depth": 6}, "seed": 0}


def test_ordered_overrides_preserve_false_zero_null_and_list_replacement(
    tmp_path,
):
    write(
        tmp_path / "a.json",
        {
            "obj": {"keep": 2, "replace": 1},
            "items": [1, 2],
            "flag": True,
            "count": 7,
        },
    )
    write(
        tmp_path / "b.json",
        {"obj": {"replace": None}, "items": [], "flag": False},
    )
    path = write(
        tmp_path / "run.json", {"$include": ["a.json", "b.json"], "count": 0}
    )
    assert load_config(path) == {
        "obj": {"keep": 2, "replace": None},
        "items": [],
        "flag": False,
        "count": 0,
    }


def test_reused_fragments_do_not_share_mutable_state(tmp_path):
    shared = write(tmp_path / "shared.json", {"values": [1], "obj": {"a": 2}})
    path = write(
        tmp_path / "run.json",
        {
            "left": {"$include": str(shared)},
            "right": {"$include": str(shared)},
        },
    )
    loaded = load_config(path)
    loaded["left"]["values"].append(3)
    loaded["left"]["obj"]["a"] = 7
    assert loaded["right"] == {"values": [1], "obj": {"a": 2}}
    assert load_config(shared) == {"values": [1], "obj": {"a": 2}}


def test_include_cycles_report_the_file_chain(tmp_path):
    a = write(tmp_path / "a.json", {"$include": "b.json"})
    write(tmp_path / "b.json", {"$include": "a.json"})
    with pytest.raises(ValueError, match="include cycle") as caught:
        load_config(a)
    assert "a.json" in str(caught.value) and "b.json" in str(caught.value)


@pytest.mark.parametrize("value", [None, 1, "", [], ["a.json", 2], {}])
def test_invalid_include_declarations_fail(tmp_path, value):
    path = write(tmp_path / "run.json", {"$include": value})
    with pytest.raises(ValueError, match="include"):
        load_config(path)


def test_missing_files_and_non_object_roots_fail(tmp_path):
    path = write(tmp_path / "missing.json", {"$include": "absent.json"})
    with pytest.raises(FileNotFoundError):
        load_config(path)
    path = write(tmp_path / "list.json", [1])
    with pytest.raises(ValueError, match="JSON object"):
        load_config(path)



@pytest.mark.parametrize("suffix", [".yaml", ".yml"])
def test_yaml_and_external_json_share_include_semantics(tmp_path, suffix):
    write(tmp_path / "base.json", {"nested": {"keep": 2}, "flag": True})
    shared = tmp_path / ("shared" + suffix)
    shared.write_text(
        "$include: base.json\n"
        "nested:\n  rate: 2.0e-05\n"
        "flag: false\n"
        "empty: null\n"
        "label: 'on'\n"
        "count: 0\n"
        "items: [1, 2]\n"
    )
    # An existing JSON client can include a YAML fragment too.
    request = write(
        tmp_path / "run.json",
        {"$include": shared.name, "nested": {"keep": 3}, "items": []},
    )
    loaded = load_config(request)
    assert loaded == {
        "nested": {"keep": 3, "rate": 0.00002},
        "flag": False, "empty": None, "label": "on", "count": 0,
        "items": [],
    }
    assert type(loaded["nested"]["rate"]) is float
    assert type(loaded["count"]) is int
    assert type(loaded["flag"]) is bool


def test_yaml_config_rejects_python_objects(tmp_path):
    path = tmp_path / "unsafe.yaml"
    path.write_text("!!python/object:builtins.object {}\n")
    import yaml
    with pytest.raises(yaml.constructor.ConstructorError):
        load_config(path)


def test_literal_metadata_reader_does_not_expand_config_directives(tmp_path):
    path = write(
        tmp_path / "receipt.json",
        {"$include": "not-a-config.json", "status": "done"},
    )
    assert read_json(path) == {
        "$include": "not-a-config.json",
        "status": "done",
    }


def test_real_workflow_preserves_phase_specific_randomization():
    workflow = load_workflow()
    base = fit_for_stage(workflow, "rl", "base")
    fine = fit_for_stage(workflow, "rl", "finetune")
    assert (
        "push_by_setting_velocity"
        in base["collection_randomization"]["events"]
    )
    assert (
        "push_by_setting_velocity"
        not in fine["collection_randomization"]["events"]
    )
    assert "reset_perturbation" not in base["collection_randomization"]
    assert (
        fine["collection_randomization"]["reset_perturbation"]["enabled"]
        is True
    )
    assert (
        base["collection_randomization"]["events"]
        is not fine["collection_randomization"]["events"]
    )
    assert workflow["recipe"]["student"]["model"]["encoder_num_layers"] == 6
    assert (
        workflow["bc"]["steps"] == 40000
        and workflow["dagger"]["steps"] == 10000
    )
    assert workflow["dagger"]["new_data_fraction"] == 0.8
    assert base["sparse_localization_noise_m"] == 0.01
    assert fine["sparse_localization_noise_m"] == 0.05


def test_standalone_supervised_entry_uses_the_shared_composer(
    tmp_path, monkeypatch
):
    from holomotion.src.training import train_distillation

    config = write(
        tmp_path / "fit.json",
        {
            "$include": str(CONFIG / "training/motion_tracking/flow_distillation/dagger.yaml"),
            "packed_root": "/SYNTHETIC_PACKED",
            "output": "/SYNTHETIC_OUTPUT",
        },
    )
    captured = {}

    def preflight(value):
        captured.update(value)
        return {"checked": True}

    monkeypatch.setitem(
        sys.modules,
        "holomotion.src.algo.distillation.trainer",
        SimpleNamespace(
            preflight_run=preflight,
            train=lambda _: pytest.fail("training started"),
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_distillation", "--config", str(config), "--preflight"],
    )
    train_distillation.main()
    assert "$include" not in captured
    assert captured["steps"] == 10000 and captured["batch_size"] == 2048
    assert captured["packed_root"] == "/SYNTHETIC_PACKED"


def test_standalone_rl_entry_composes_common_and_phase_without_starting(
    tmp_path, monkeypatch
):
    from holomotion.src.training import train_mbrl

    config = write(
        tmp_path / "spec.json",
        {
            "$include": [
                str(CONFIG / "training/motion_tracking/mbrl/run.yaml"),
                str(CONFIG / "training/motion_tracking/mbrl/reset_perturbation.yaml"),
            ]
        },
    )
    captured = {}

    def preflight(recipe, spec, output):
        captured.update(spec)
        return {"checked": True}

    monkeypatch.setitem(
        sys.modules,
        "holomotion.src.algo.mbrl.runner",
        SimpleNamespace(
            preflight_run=preflight,
            run=lambda *args: pytest.fail("training started"),
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_mbrl",
            "--recipe",
            str(CONFIG / "training/motion_tracking/mbrl/recipe.yaml"),
            "--spec",
            str(config),
            "--output",
            str(tmp_path / "out"),
            "--preflight",
        ],
    )
    train_mbrl.main()
    assert "$include" not in captured
    assert (
        captured["required_initial_step"] == 50000
        and captured["flow_steps"] == 5
    )
    assert captured["collection_randomization"]["reset_perturbation"][
        "enabled"
    ]
    assert (
        "push_by_setting_velocity"
        not in captured["collection_randomization"]["events"]
    )


def test_training_hook_has_the_expected_runtime_namespace():
    from hydra import initialize_config_dir, compose
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG)):
        cfg = compose(config_name="evaluation/training_hook/mujoco")
    assert "mujoco_eval" in cfg and "_group_" not in cfg
    assert cfg.mujoco_eval.enabled is False



def test_relocated_hydra_groups_keep_runtime_fields(tmp_path):
    from hydra import initialize_config_dir, compose
    (tmp_path / "request.yaml").write_text(
        "defaults:\n"
        "- /training/motion_tracking/ppo/mjlab_teacher\n"
        "- /data/augmentation: sagittal_mirror\n"
        "- _self_\n"
        "hydra:\n  searchpath:\n"
        f"  - file://{CONFIG}\n"
    )
    with initialize_config_dir(version_base="1.3", config_dir=str(tmp_path)):
        cfg = compose(config_name="request")
    assert "modules" in cfg and "models" not in cfg
    assert cfg.robot.motion.reference_mirror.enabled is True
    assert cfg.robot.motion.reference_mirror.probability == 0.5
    assert "data" not in cfg


def test_retargeting_cli_paths_reach_the_configuration_tree():
    import ast
    files = [
        "data/retargeting/pack_robot_hdf5.py",
        "data/retargeting/preprocess_robot_motion.py",
    ]
    for name in files:
        source = ROOT / "holomotion/src" / name
        tree = ast.parse(source.read_text())
        decorators = [
            item for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for item in node.decorator_list
            if isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and item.func.attr == "main"
        ]
        assert len(decorators) == 1
        values = {k.arg: ast.literal_eval(k.value) for k in decorators[0].keywords}
        directory = (source.parent / values["config_path"]).resolve()
        assert (directory / (values["config_name"] + ".yaml")).is_file()


def test_normal_rl_diagnostics_are_opt_in():
    workflow = load_workflow()
    assert fit_for_stage(workflow, "rl", "base")["profile_updates"] == 0
    assert fit_for_stage(workflow, "rl", "finetune")["profile_updates"] == 0

# ============================================================================
# Merged from test_training_entry_layout.py
# ============================================================================

"""Public training commands stay discoverable without a simulator installation."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("module", [
    "holomotion.src.training.train_pipeline",
    "holomotion.src.training.train_distillation",
    "holomotion.src.training.train_mbrl",
])
def test_help_does_not_import_training_dependencies(module):
    result = subprocess.run(
        [sys.executable, "-S", "-m", module, "--help"],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout or "--config" in result.stdout


def test_shell_entry_forwards_to_public_cli_from_another_directory(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "holomotion/scripts/training/train_pipeline_v21.sh"), "--help"],
        cwd=tmp_path, env=dict(os.environ, PYTHON=sys.executable, PYTHONPATH=str(ROOT)),
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "{bc,dagger,rl,all}" in result.stdout


@pytest.mark.parametrize("gpu_ids", ["2", "2,3"])
def test_ppo_launchers_select_existing_configs_and_topology(tmp_path, gpu_ids):
    import json

    root = tmp_path / "repo"
    scripts = root / "holomotion/scripts/training"
    scripts.mkdir(parents=True)
    (scripts / "train_ppo_isaaclab.sh").write_text(
        (ROOT / "holomotion/scripts/training/train_ppo_isaaclab.sh").read_text()
    )
    executable = root / "environment/bin/accelerate"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json,os,sys\n"
        "with open(os.environ['LAUNCH_TEST_TRACE'],'w') as f:\n"
        " json.dump({'args':sys.argv[1:],'gpu':os.environ['CUDA_VISIBLE_DEVICES']},f)\n"
        "sys.exit(int(os.environ.get('LAUNCH_TEST_EXIT','0')))\n"
    )
    executable.chmod(0o755)
    (root / "train.env").write_text("export Train_CONDA_PREFIX=" + repr(str(executable.parent.parent)) + "\n")
    trace = tmp_path / "trace.json"
    env = dict(os.environ, LAUNCH_TEST_TRACE=str(trace), CUDA_VISIBLE_DEVICES=gpu_ids, NUM_ENVS="7")
    for key in ("CONFIG_NAME", "HOLOMOTION_TRAIN_DRY_RUN"):
        env.pop(key, None)
    entry = scripts / "train_ppo_isaaclab.sh"
    cmd = ["bash", str(entry), "algo.config.save_interval=123"]
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    record = json.loads(trace.read_text())
    args = record["args"]
    assert record["gpu"] == gpu_ids
    assert ("--multi_gpu" in args) == ("," in gpu_ids)
    selector = next(a.split("=", 1)[1] for a in args if a.startswith("--config-name="))
    expected = "training/motion_tracking/ppo/isaaclab"
    assert selector == expected
    assert (ROOT / "holomotion/config" / (selector + ".yaml")).is_file()
    assert "num_envs=7" in args and "algo.config.save_interval=123" in args
    env["LAUNCH_TEST_EXIT"] = "9"
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 9

# ============================================================================
# Merged from test_source_layers.py
# ============================================================================

"""Keep runtime dependencies below training, evaluation and deployment entries."""
import ast
import importlib.util
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"
ALLOWED = {
    "core": {"core", "utils"},
    "data": {"core", "data", "utils"},
    "models": {"core", "models", "utils"},
    "env": {"core", "data", "env", "utils"},
    "algo": {"core", "data", "models", "env", "algo", "utils"},
}


def test_public_source_has_clear_top_level_owners():
    expected = {"core", "data", "env", "models", "algo", "training",
                "evaluation", "deploy", "utils"}
    actual = {p.name for p in SOURCE.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert actual == expected


def test_lower_layers_do_not_import_execution_entries():
    errors = []
    for path in sorted(SOURCE.rglob("*.py")):
        relative = path.relative_to(SOURCE)
        owner = relative.parts[0]
        if owner not in ALLOWED or "__pycache__" in relative.parts:
            continue
        package = "holomotion.src." + ".".join(relative.parts[:-1])
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                name = node.module or ""
                if node.level:
                    name = importlib.util.resolve_name("." * node.level + name, package)
                names = ([name + "." + item.name for item in node.names]
                         if name == "holomotion.src" else [name])
            for name in names:
                if name.startswith("holomotion.src."):
                    target = name.split(".")[2]
                    if target not in ALLOWED[owner]:
                        errors.append(f"{relative}:{node.lineno}: {owner} -> {target}")
    assert not errors, "\n".join(errors)

# ============================================================================
# Merged from test_mbrl_module_boundaries.py
# ============================================================================

"""Architecture contracts for model and training ownership."""

import ast
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def test_prediction_modules_do_not_import_training_algorithms():
    for folder in ("world_model", "critics"):
        for path in (ROOT / "holomotion/src/models" / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith(
                        "holomotion.src.algo"
                    ), path
                elif isinstance(node, ast.Import):
                    assert not any(
                        x.name.startswith("holomotion.src.algo")
                        for x in node.names
                    ), path
    script = (
        "import sys; from holomotion.src.models.world_model import DifferentiableWorldModel;"
        "from holomotion.src.models.critics import TrackingCritic, NativeCriticAdapter;"
        "assert not any(n.startswith('holomotion.src.algo') for n in sys.modules)"
    )
    subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, check=True)


def test_model_classes_own_prediction_and_not_training_operations():
    from holomotion.src.models.world_model import DifferentiableWorldModel
    from holomotion.src.models.critics import TrackingCritic
    from holomotion.src.models.critics import NativeCriticAdapter

    for cls, removed in (
        (
            DifferentiableWorldModel,
            ("sequence_loss", "fit_normalizers", "contact_metrics"),
        ),
        (TrackingCritic, ("fit_input_normalizer",)),
        (
            NativeCriticAdapter,
            ("update_real_normalizer", "load_native_checkpoint"),
        ),
    ):
        assert hasattr(cls, "forward")
        assert all(not hasattr(cls, name) for name in removed)




def test_six_layer_prior_checkpoint_uses_configuration_and_state_dict(tmp_path):
    import zipfile
    import torch
    from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
    from holomotion.src.models.policies.flow.moe_flow.sparse import SparseFlowConfig
    from holomotion.src.models.policies.flow.moe_flow.sparse import SparseMoEFlowTracker
    from holomotion.src.algo.distillation.trainer import save_checkpoint, load_student

    torch.set_num_threads(1)
    model = SparseMoEFlowTracker(
        TrajectoryContract(horizon=5),
        SparseFlowConfig(
            num_fine_experts=4, d_model=16, n_heads=4, n_kv_heads=2,
            obs_embed_mlp_hidden=32, router_embed_mlp_hidden=32, rope_max_seq_len=64,
            encoder_token_dim=16, encoder_hidden_widths=(32, 32, 32),
            encoder_head_widths=(32, 16, 8), encoder_num_heads=4,
            encoder_num_layers=6, encoder_ff_size=64, command_dropout=0.0,
        ),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    path = tmp_path / "model_1.pt"
    save_checkpoint(path, model, optimizer, model, 1, {"kl_step_offset": 0})
    restored, payload = load_student(path)
    assert restored.config.encoder_num_layers == 6
    assert restored.configuration() == model.configuration()
    assert payload["step"] == 1
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    with zipfile.ZipFile(path) as archive:
        metadata = archive.read(next(n for n in archive.namelist() if n.endswith("data.pkl")))
    assert b"holomotion.src.algo.mbrl.actor_critic" not in metadata
    assert b"holomotion.src.algo.mbrl.world_model.world_model" not in metadata

# ============================================================================
# Merged from test_v21_pipeline.py
# ============================================================================

"""Workflow tests use synthetic files and a recording local-process runner."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess

import pytest

from holomotion.src.training.train_pipeline import build_request, parser
from holomotion.src.training.workflow import (
    MODULES, load_workflow, run_all, run_stage, scale_smoke_fit,
)




class LocalProcesses:
    def __init__(self, fail=None, nonfinite=False):
        self.calls = []
        self.fail = fail
        self.nonfinite = nonfinite

    def __call__(self, argv):
        self.calls.append(argv)
        module = argv[argv.index("--module") + 1] if "--module" in argv else argv[2]
        get = lambda key: argv[argv.index(key) + 1]
        if self.fail == module and "--preflight" not in argv:
            raise subprocess.CalledProcessError(1, argv)
        if "--preflight" in argv:
            return
        if module == MODULES["collect"]:
            root = Path(get("--output")) / get("--split")
            world = int(next(x.split("=")[1] for x in argv if x.startswith("--nproc_per_node=")))
            for rank in range(world):
                write(root / f"rank_{rank:04d}/COMPLETE.json",
                      dict(status="completed", rank=rank, world_size=world,
                           accepted_steps=10, student_executed_steps=6))
        elif module == MODULES["index"]:
            write(get("--output"), {})
        elif module == MODULES["pack"]:
            Path(get("--output")).mkdir(parents=True)
        elif module == MODULES["fit"]:
            fit = json.loads(Path(get("--config")).read_text())
            root = Path(fit["output"])
            write(root / "COMPLETE.json", dict(status="completed", last_step=fit["steps"]))
            (root / f"model_{fit['steps']}.pt").write_bytes(b"student weights")
            (root / "metrics.jsonl").write_text(json.dumps(
                dict(kind="train", loss=float("nan") if self.nonfinite else .5, grad_norm=.1)) + "\n")
        elif module == MODULES["rl"]:
            fit = json.loads(Path(get("--spec")).read_text())
            root = Path(get("--output"))
            updates = fit["actor_updates"]
            checkpoint = root / f"model_{updates:06d}.pt"
            write(root / "COMPLETE.json", dict(status="completed", actor_updates=updates,
                collected_transitions_per_rank=10, cycles=[dict(actor=dict(actor_loss=.1))],
                final_checkpoint=str(checkpoint)))
            checkpoint.write_bytes(b"rl weights")
        else:
            raise AssertionError(module)


@pytest.fixture
def workflow(tmp_path):
    result = load_workflow()
    inputs = tmp_path / "inputs"
    teacher = inputs / "teacher.yaml"
    teacher.parent.mkdir()
    teacher.write_text("teacher")
    (inputs / "model.safetensors").write_bytes(b"teacher weights")
    train, val = write(inputs / "train.json", {}), write(inputs / "val.json", {})
    for recipe in (result["recipe"], result["rl_recipe"]):
        if "teacher" in recipe:
            recipe["teacher"]["saved_config"] = str(teacher)
        recipe["dataset"].update(train_manifest=str(train), val_manifest=str(val))
    result["recipe"]["teacher"]["actor_directory"] = str(inputs)
    result["bc"]["steps"] = 2
    result["dagger"]["steps"] = 1
    result["rl_common"].update(actor_updates=2, cycles=2,
        critic_source_checkpoint=str(inputs / "model.safetensors"))
    return result


def bc_plan(workflow, output):
    return dict(stage="bc", recipe=workflow["recipe"], fit=dict(workflow["bc"], expected_world_size=1),
                collection=workflow["collection"]["bc"], gpus=1, output=str(output))


def test_bc_fitting_from_packed_data_needs_no_teacher_execution(workflow, tmp_path):
    run = LocalProcesses()
    packed = tmp_path / "existing-packed"
    packed.mkdir()
    plan = bc_plan(workflow, tmp_path / "bc")
    plan["packed_root"] = str(packed)
    result = run_stage(plan, tmp_path / "cache", runner=run)
    assert result["updates"] == 2 and Path(result["checkpoint"]).is_file()
    assert all(MODULES["fit"] in command for command in run.calls)
    assert (tmp_path / "bc/STAGE_COMPLETE.json").exists()


def test_complete_workflow_preserves_rounds_and_uses_its_own_parents(workflow, tmp_path):
    run = LocalProcesses()
    root = tmp_path / "pipeline"
    result = run_all(workflow, root, 2, runner=run)
    assert Path(result["checkpoint"]).is_relative_to(root / "rl_finetune")
    assert (root / "PIPELINE_COMPLETE.json").is_file()
    previous = root / "bc/fit/model_2.pt"
    teacher = root / "bc/teacher-replay"
    for number in range(1, 5):
        stage = root / f"dagger_round_{number:02d}"
        fit = json.loads((stage / "fit.json").read_text())
        assert fit["finetune_checkpoint"] == str(previous)
        assert fit["required_initial_step"] == (2 if number == 1 else 1)
        assert fit["kl_step_offset"] == 2 + number - 1
        assert fit["finetune_use_ema"] is True and fit["new_data_fraction"] == .8
        assert fit["batch_size"] == 2048 and fit["expected_world_size"] == 2
        index_call = next(c for c in run.calls if MODULES["index"] in c and str(stage / "episodes.json") in c)
        assert index_call[index_call.index("--teacher-replay") + 1] == str(teacher)
        assert index_call.count("--dagger-replay") == number
        previous = stage / "fit/model_1.pt"
    base = json.loads((root / "rl_base/optimization.json").read_text())
    final = json.loads((root / "rl_finetune/optimization.json").read_text())
    assert base["source_checkpoint"] == str(previous) and base["required_initial_step"] == 1
    assert final["source_checkpoint"] == str(root / "rl_base/optimization/model_000002.pt")
    assert final["required_initial_step"] == 2
    assert base["expected_world_size"] == final["expected_world_size"] == 2
    assert final["sparse_localization_noise_m"] == .05 and base["sparse_localization_noise_m"] == .01
    collection = [c for c in run.calls if MODULES["collect"] in c]
    assert len(collection) == 6  # Teacher train/val once, then four student rounds.


def test_independent_dagger_round_rejects_missing_earlier_replay(workflow, tmp_path):
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    plan = dict(stage="dagger", recipe=workflow["recipe"], fit=dict(workflow["dagger"], expected_world_size=1),
                collection=workflow["collection"]["dagger"], gpus=1,
                output=str(tmp_path / "dagger"), parent=dict(path=str(parent), step=10000),
                dagger_round=3, teacher_replay=str(teacher), previous_replays=[])
    run = LocalProcesses()
    with pytest.raises(ValueError, match="earlier round"):
        run_stage(plan, tmp_path / "cache", runner=run)
    assert not run.calls and not (tmp_path / "dagger/STAGE_COMPLETE.json").exists()


def test_independent_rl_does_not_run_supervision(workflow, tmp_path):
    run = LocalProcesses()
    fit = {**workflow["rl_common"], **workflow["rl_base"]}
    plan = dict(stage="rl", recipe=workflow["rl_recipe"], fit=fit, gpus=8, output=str(tmp_path / "rl"))
    result = run_stage(plan, tmp_path / "cache", runner=run)
    assert result["actor_updates"] == 2
    assert all(MODULES["rl"] in c for c in run.calls)


@pytest.mark.parametrize("mode", ["child-error", "nonfinite"])
def test_failure_does_not_publish_stage_completion(workflow, tmp_path, mode):
    run = LocalProcesses(fail=MODULES["fit"] if mode == "child-error" else None,
                         nonfinite=mode == "nonfinite")
    packed = tmp_path / "packed"
    packed.mkdir()
    plan = bc_plan(workflow, tmp_path / "bc")
    plan["packed_root"] = str(packed)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        run_stage(plan, tmp_path / "cache", runner=run)
    assert (tmp_path / "bc/STAGE_FAILED.json").exists()
    assert not (tmp_path / "bc/STAGE_COMPLETE.json").exists()


def test_existing_run_is_not_overwritten(workflow, tmp_path):
    root = tmp_path / "bc"
    root.mkdir()
    write(root / "pipeline_plan.json", {"existing": True})
    with pytest.raises(FileExistsError):
        run_stage(bc_plan(workflow, root), tmp_path / "cache", runner=LocalProcesses())
    assert json.loads((root / "pipeline_plan.json").read_text()) == {"existing": True}
    assert not (root / "STAGE_FAILED.json").exists()


def test_full_run_checks_late_inputs_before_collecting(workflow, tmp_path):
    workflow["rl_common"]["critic_source_checkpoint"] = str(tmp_path / "missing.pt")
    run = LocalProcesses()
    with pytest.raises(ValueError, match="Missing"):
        run_all(workflow, tmp_path / "pipeline", 1, runner=run)
    assert not run.calls and not (tmp_path / "pipeline").exists()


def test_smoke_scaling_does_not_change_formal_per_rank_settings():
    source = dict(num_envs=128, wm_batch_size=128, actor_batch_size=32)
    assert scale_smoke_fit("mbrl", source, 4)["num_envs"] == 32
    assert source["num_envs"] == 128


def test_public_cli_resolves_independent_stages_without_writing(tmp_path):
    args = parser().parse_args(["bc", "--output", str(tmp_path / "bc"), "--gpus", "4", "--dry-run"])
    request = build_request(args)
    assert request["fit"]["batch_size"] == 2048
    assert request["fit"]["expected_world_size"] == 4
    assert request["fit"]["model"]["prior_encoder"]["encoder_num_layers"] == 6
    assert not (tmp_path / "bc").exists()


@pytest.mark.parametrize("option", ["--round", "--parent-step"])
def test_cli_rejects_zero_dagger_indices(option, tmp_path):
    args = parser().parse_args(["dagger", "--output", str(tmp_path / "dagger"),
        "--parent-checkpoint", str(tmp_path / "parent.pt"), "--teacher-replay", str(tmp_path / "teacher"),
        option, "0", "--dry-run"])
    with pytest.raises(ValueError, match="positive"):
        build_request(args)


def test_standard_config_preserves_base_and_finetune_physics():
    workflow = load_workflow()
    base, final = workflow["rl_base"], workflow["rl_finetune"]
    assert "push_by_setting_velocity" in base["collection_randomization"]["events"]
    assert "push_by_setting_velocity" not in final["collection_randomization"]["events"]
    assert base["spatial_mode_weights"] is None
    assert final["spatial_mode_weights"]["Pelvis-1"] == .05


@pytest.mark.parametrize("valid_receipts", [True, False])
def test_teacher_stage_validates_every_rank_receipt(tmp_path, valid_receipts):
    import hashlib
    from holomotion.src.training.workflow import run_stage

    source = tmp_path / "teacher-source.yaml"
    source.write_text("env: {}\n")
    root = tmp_path / "teacher-stage"
    plan = dict(stage="teacher", output=str(root), gpus=2, recipe={},
                fit={"final_iteration": 3}, teacher_config=str(source),
                teacher_config_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    calls = []
    def execute(argv):
        calls.append(argv)
        assert "holomotion.src.training.train_ppo_mjlab" in argv
        assert argv[-4:] == ["--config-path", str(root), "--config-name", "teacher"]
        output = root / "teacher"
        output.mkdir()
        for rank in range(2):
            write(output / f"startup_rank_{rank:04d}.json",
                  dict(rank=rank, setup_complete=valid_receipts or rank == 0))
        (output / "model_3.pt").write_bytes(b"fixture")
    if valid_receipts:
        result = run_stage(plan, tmp_path / "work", runner=execute)
        assert result["teacher_iteration"] == 3
        assert (root / "STAGE_COMPLETE.json").is_file()
        assert (root / "teacher.yaml").read_bytes() == source.read_bytes()
    else:
        with pytest.raises(ValueError, match="rank 1"):
            run_stage(plan, tmp_path / "work", runner=execute)
        assert (root / "STAGE_FAILED.json").is_file()
        assert not (root / "STAGE_COMPLETE.json").exists()
    assert len(calls) == 1


@pytest.mark.parametrize('toolkit_source', ['explicit', 'path', 'symlink', 'conda', 'absent'])
def test_train_environment_selects_only_installed_cuda_toolkit(tmp_path, toolkit_source):
    import os
    import shutil
    import subprocess

    conda_base = tmp_path / 'conda'
    prefix = conda_base / 'envs' / 'holomotion_train'
    prefix.mkdir(parents=True)
    command_dir = tmp_path / 'commands'
    command_dir.mkdir()
    for name in ('dirname', 'readlink'):
        executable = shutil.which(name)
        assert executable is not None
        (command_dir / name).symlink_to(executable)

    def compiler(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\nexit 0\n')
        path.chmod(0o755)

    environment = os.environ.copy()
    environment.pop('CUDA_HOME', None)
    environment['PATH'] = str(command_dir)
    environment['HOLOMOTION_TEST_CONDA_BASE'] = str(conda_base)
    if toolkit_source == 'explicit':
        expected = tmp_path / 'explicit-toolkit'
        environment['CUDA_HOME'] = str(expected)
    elif toolkit_source == 'conda':
        compiler(prefix / 'bin' / 'nvcc')
        expected = prefix
    elif toolkit_source == 'symlink':
        expected = tmp_path / 'real-toolkit'
        compiler(expected / 'bin' / 'nvcc')
        (command_dir / 'nvcc').symlink_to(expected / 'bin' / 'nvcc')
    elif toolkit_source == 'path':
        compiler(command_dir / 'nvcc')
        expected = command_dir.parent
    else:
        expected = '__UNSET__'
    shell = (
        'conda() { printf "%s\\n" "$HOLOMOTION_TEST_CONDA_BASE"; }; '
        'source "$1" >/dev/null; '
        'printf "%s" "${CUDA_HOME-__UNSET__}"'
    )
    result = subprocess.run(
        [shutil.which('bash'), '-c', shell, 'probe', str(ROOT / 'train.env')],
        env=environment, text=True, capture_output=True, check=True,
    )
    assert result.stdout == str(expected)

@pytest.mark.parametrize("phase", ["base", "finetune"])
def test_independent_rl_task_matches_world_position_contract_without_teacher(phase):
    from holomotion.src.env.mjlab.task_config import load_environment_config
    from holomotion.src.algo.mbrl.collection.training_task_overrides import apply_training_task_overrides
    workflow = load_workflow()
    recipe = workflow["rl_recipe"]
    assert "teacher" not in recipe
    task, source = load_environment_config(recipe)
    assert source["config_name"] == "training/motion_tracking/mbrl/task"
    fit = fit_for_stage(workflow, "rl", phase)
    apply_training_task_overrides(task, fit["training_task_overrides"])
    assert "global_keybodylink_pos_tracking_l2_exp" in task.rewards
    assert "root_rel_keybodylink_pos_tracking_l2_exp" not in task.rewards
    assert task.rewards.local_reward_point_body_pos_tracking_exp.weight == 1.0
    for terms in (task.terminations, task.env.config.terminations):
        assert set(terms) == {"time_out", "global_keybodylink_pos_far"}
        world = terms.global_keybodylink_pos_far.params
        assert world.threshold == 0.5
        assert len(world.keybody_names) == len(set(world.keybody_names)) == 14
        assert "left_ankle_roll_link" in world.keybody_names
        assert "left_ankle_pitch_link" not in world.keybody_names


def test_environment_preset_honors_copied_config_dir(tmp_path):
    import shutil
    from holomotion.src.env.mjlab.task_config import load_environment_config
    copied = tmp_path / "custom_config"
    shutil.copytree(CONFIG, copied)
    preset = copied / "training/motion_tracking/mbrl/task.yaml"
    preset.write_text(preset.read_text(encoding="utf-8") + "\nnum_envs: 256\n", encoding="utf-8")
    workflow = load_workflow(copied / "training/motion_tracking/v21_flow.yaml")
    task, source = load_environment_config(workflow["rl_recipe"])
    assert Path(source["config_dir"]) == copied.resolve()
    assert task.num_envs == 256


def test_environment_snapshot_loading_preserves_legacy_teacher_fallback(tmp_path):
    from omegaconf import OmegaConf
    from holomotion.src.env.mjlab.task_config import load_environment_config
    from holomotion.src.utils.runtime_inputs import verify_input_file
    path = tmp_path / "task.yaml"
    path.write_text("terminations: {time_out: {time_out: true}}\n", encoding="utf-8")
    pin = verify_input_file("task", path, attest=True)["verified_sha256"]
    explicit, _ = load_environment_config({"environment": {
        "saved_config": str(path), "expected_saved_config_sha256": pin}})
    legacy, _ = load_environment_config({"teacher": {
        "saved_config": str(path), "expected_saved_config_sha256": pin}})
    assert OmegaConf.to_container(explicit) == OmegaConf.to_container(legacy)
    path.write_text("changed: true\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_environment_config({"environment": {
            "saved_config": str(path), "expected_saved_config_sha256": pin}})

def test_mbrl_task_preset_is_decoupled_from_teacher_preset():
    task_text = (CONFIG / "training/motion_tracking/mbrl/task.yaml").read_text(encoding="utf-8")
    assert "mjlab_teacher" not in task_text
    assert "mjlab_task_base" in task_text
    assert "B5-4" not in task_text and "b5-4" not in task_text.lower()
