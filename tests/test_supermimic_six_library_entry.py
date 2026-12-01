"""Compose the native six-library parser and shared-only recipe."""

import json
from dataclasses import replace

import pytest

from holomotion.scripts.training import train_supermimic_six_library as entry


def catalog(tmp_path, *, names=None, probability=1 / 6):
    path = tmp_path / "manifest.json"
    names = entry.SIX_LIBRARY_NAMES if names is None else names
    path.write_text(
        json.dumps(
            dict(
                async_dataset_groups=[
                    dict(
                        name=name,
                        clip_prefix=name + "::",
                        reset_probability=probability,
                    )
                    for name in names
                ]
            )
        )
    )
    return path


def arguments(tmp_path):
    manifest = catalog(tmp_path)
    robot = tmp_path / "robot.urdf"
    robot.touch()
    return [
        "--manifest",
        str(manifest),
        "--robot-urdf",
        str(robot),
        "--output",
        str(tmp_path / "training"),
    ]


def test_recorded_six_library_native_configuration(tmp_path):
    config, metadata, print_config = entry.resolve(arguments(tmp_path))
    assert not print_config
    assert metadata["libraries"] == list(entry.SIX_LIBRARY_NAMES)
    assert "omnihumo" not in metadata["libraries"]
    assert (config.seed, config.hist, config.max_vector_steps) == (
        3,
        8,
        150000,
    )
    assert config.optimization_schedule == "blink_lr"
    assert (config.shared_stage_steps, config.routed_stage_steps) == (0, 0)
    assert (config.actor, config.actor_fine_experts, config.actor_top_k) == (
        "shared_transformer",
        0,
        0,
    )
    assert (config.actor_input, config.goal_frames, config.goal_stride) == (
        "heft_style",
        4,
        5,
    )
    assert config.jax_execution == "optimized"
    assert config.critic_k2_fma and config.reference_stationary_compact
    assert config.physics_sanity_v1 and config.training_physics_substeps == 4
    assert (config.reference_storage, config.reference_bank_frames) == (
        "async",
        262144,
    )
    assert (
        config.reference_publication,
        config.reference_page_preparation,
    ) == ("pages", "workers")
    assert (config.reference_ram_reuse, config.reference_read_ahead) == (
        "off",
        "region",
    )
    assert config.return_sampler == "official"
    assert config.return_sampler_mixture == "eligible-components"
    assert (config.checkpoint_steps, config.checkpoint_start_step) == (
        10000,
        10000,
    )
    assert config.checkpoint_evaluation_hook is None
    assert config.skip_evaluation and not config.policy_eval_ema
    assert config.resume is None and config.warmstart_models is None


def test_stage1_normalizes_relative_library_weights_and_uses_active_budget(tmp_path):
    argv = arguments(tmp_path)
    manifest = tmp_path / "manifest.json"
    data = json.loads(manifest.read_text())
    for group in data["async_dataset_groups"]:
        del group["reset_probability"]
        group["reset_weight"] = 2 if group["name"] == "v14-train_lafan1" else 1
    manifest.write_text(json.dumps(data))
    config, metadata, _ = entry.resolve([
        *argv, "--budget-mode", "wall", "--training-hours", "16",
        "--max-vector-steps", "250000",
    ])
    assert metadata["reset_probability"] == [1/7, 1/7, 2/7, 1/7, 1/7, 1/7]
    assert config.training_hours == 16 and config.budget_mode == "wall"
    assert config.max_vector_steps == 250000

    data["async_dataset_groups"][0]["reset_probability"] = 1 / 6
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="exclusively"):
        entry.validate_six_library_manifest(manifest)


def test_stage1_reproduction_matches_the_running_recipe(tmp_path):
    argv = arguments(tmp_path)
    manifest = tmp_path / "manifest.json"
    data = json.loads(manifest.read_text())
    for group in data["async_dataset_groups"]:
        del group["reset_probability"]
        group["reset_weight"] = 2 if group["name"] == "v14-train_lafan1" else 1
    manifest.write_text(json.dumps(data))
    plants = tmp_path / "c5.json"
    plants.touch()
    argv += ["--benchmark-plants", str(plants)]
    live, live_catalog, _ = entry.resolve([
        *argv, "--hist", "8", "--num-envs", "4096", "--seed", "3",
        "--tracking-recipe", "holomotion_v2", "--budget-mode", "wall",
        "--training-hours", "16", "--optimization-schedule", "blink_lr",
        "--max-vector-steps", "250000", "--checkpoint-steps", "10000",
        "--skip-evaluation",
    ])
    preset = [*argv, "--stage1-reproduction"]
    reproduced, reproduced_catalog, _ = entry.resolve(preset)
    assert reproduced == replace(live, tracking_recipe=entry.WHOLE_BODY_TRACKING)
    assert entry.resolve([*preset, "--tracking-recipe", live.tracking_recipe])[0] == reproduced
    assert reproduced_catalog == live_catalog

    short, _, _ = entry.resolve([*preset, "--training-hours", "0.25"])
    assert short == replace(reproduced, training_hours=0.25)

    double = [*preset, "--training-hours", "8", "--stage1-data-parallel"]
    fixed, _, _ = entry.resolve([*double, "fixed-batch"])
    large, _, _ = entry.resolve([*double, "large-batch"])
    assert (fixed.num_envs, fixed.pi_batch, fixed.wm_batch, fixed.utd, fixed.lr) == (
        4096, 2048, 1024, "0.8", live.lr,
    )
    assert (large.num_envs, large.pi_batch, large.wm_batch, large.utd, large.lr) == (
        4096, 4096, 2048, "0.4", pytest.approx(live.lr * 2**0.5),
    )
    assert fixed.training_hours == large.training_hours == 8
    assert fixed.warmup_steps == large.warmup_steps == 32
    assert fixed.horizon == large.horizon == live.horizon == 24

    from holomotion.src.algo.supermimic.schedule import ScheduleConfig, UpdateSchedule

    for config in (live, fixed, large):
        ratios = UpdateSchedule(ScheduleConfig(
            physical_envs=config.num_envs, actor_batch_size=config.pi_batch,
            imagination_horizon=config.horizon, world_batch_size=config.wm_batch,
            world_window_length=config.wm_window, world_batches_per_update=config.wm_batches,
            actor_updates_per_vector_step=config.utd, world_updates_per_vector_step=config.utd,
        )).ratios()
        assert ratios["steady_imagined_steps_per_real_transition"] == "48/5"
        assert ratios["steady_fitted_steps_per_real_transition"] == "16"

    for incorrect in (["--horizon", "8"], ["--no-critic"], ["--wm-normalization", "frozen"]):
        with pytest.raises(SystemExit):
            entry.resolve([*preset, *incorrect])

    for group in data["async_dataset_groups"]:
        group["reset_weight"] = 1
    manifest.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        entry.resolve(preset)


@pytest.mark.parametrize("library", (*entry.SIX_LIBRARY_NAMES, "omnihumo"))
def test_single_library_specialization_budget(tmp_path, library):
    argv = arguments(tmp_path)
    catalog(tmp_path, names=[library], probability=1)
    parent = tmp_path / "shared.policy.pt"
    parent.touch()
    argv.extend([
        "--specialization-library", library, "--frozen-parent-policy", str(parent),
        "--actor-fine-experts", "2", "--actor-top-k", "2",
    ])
    config, metadata, _ = entry.resolve(argv)
    assert metadata["libraries"] == [library]
    assert config.max_vector_steps == 100_000
    assert config.optimization_schedule == "blink_lr"
    overridden, _, _ = entry.resolve([*argv, "--max-vector-steps=120000"])
    assert overridden.max_vector_steps == 120_000


@pytest.mark.parametrize(
    "extra",
    [
        ["--actor-fine-experts", "2", "--actor-top-k", "2"],
        ["--routed-stage-steps", "5000"],
        ["--shared-stage-steps", "10000"],
        ["--actor", "mlp"],
    ],
)
def test_accidental_stage_or_architecture_change_is_rejected(tmp_path, extra):
    with pytest.raises(SystemExit) as error:
        entry.resolve([*arguments(tmp_path), *extra])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "names,probability",
    [
        ((*entry.SIX_LIBRARY_NAMES, "omnihumo"), 1 / 7),
        (entry.SIX_LIBRARY_NAMES[:-1], 1 / 5),
        (tuple(reversed(entry.SIX_LIBRARY_NAMES)), 1 / 6),
        (entry.SIX_LIBRARY_NAMES, 1 / 7),
    ],
)
def test_wrong_catalog_population_order_or_mass_rejected(
    tmp_path, names, probability
):
    with pytest.raises(ValueError):
        entry.validate_six_library_manifest(
            catalog(tmp_path, names=names, probability=probability)
        )


def test_print_config_and_real_execution_use_same_native_config(
    tmp_path, monkeypatch, capsys
):
    from holomotion.src.algo.supermimic import training

    captured = []
    for name, value in entry.JAX_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(training, "execute", captured.append)
    argv = arguments(tmp_path)
    entry.main([*argv, "--print-config"])
    printed = json.loads(capsys.readouterr().out)
    assert not captured
    entry.main(argv)
    config = captured[0]
    assert printed["configuration"]["seed"] == config.seed
    assert printed["configuration"]["manifest"] == str(config.manifest)
    assert (
        printed["configuration"]["routed_stage_steps"]
        == config.routed_stage_steps
        == 0
    )


def test_real_parser_retains_async_defaults_and_rejects_invalid_choices(
    tmp_path,
):
    from holomotion.scripts.training.train_supermimic import build_parser

    parser = build_parser()
    required = arguments(tmp_path)
    args = parser.parse_args(required)
    assert args.reference_storage == "eager"
    assert args.reference_publication == "banks"
    assert args.return_sampler_mixture == "global"
    for flag, value in [
        ("--reference-read-ahead", "unbounded"),
        ("--return-sampler-mixture", "unknown"),
        ("--training-physics-substeps", "3"),
    ]:
        with pytest.raises(SystemExit):
            parser.parse_args([*required, flag, value])


def test_normal_entry_selects_native_jax_before_execute(tmp_path, monkeypatch):
    import os
    import runpy

    from holomotion.src.algo.supermimic import training

    seen = []
    for name in entry.JAX_ENVIRONMENT:
        monkeypatch.setenv(name, "fixture-before-default")
        monkeypatch.delenv(name)
    monkeypatch.setattr(
        training,
        "execute",
        lambda config: seen.append(
            (
                config,
                {name: os.environ.get(name) for name in entry.JAX_ENVIRONMENT},
            )
        ),
    )
    entry.main(arguments(tmp_path))
    assert seen[0][1] == entry.JAX_ENVIRONMENT
    assert seen[0][0].reference_workers == 4
    assert seen[0][0].reference_page_preparation == "workers"
    runpy.run_path(entry.__file__, run_name="__mp_main__")
    assert len(seen) == 1


def test_torch_fallback_cannot_silently_replace_recorded_jax_recipe(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOLOMOTION_XMIMIC_JAX", "0")
    with pytest.raises(ValueError, match="native JAX learner"):
        entry.main(arguments(tmp_path))


def test_explicit_compatible_recipe_options_override_preset(tmp_path):
    config, _, _ = entry.resolve(
        [
            *arguments(tmp_path),
            "--hist",
            "32",
            "--max-vector-steps",
            "20000",
            "--checkpoint-steps",
            "1000",
            "--return-sampler-mixture",
            "global",
            "--reference-read-ahead",
            "memory",
        ]
    )
    assert (config.hist, config.max_vector_steps, config.checkpoint_steps) == (
        32,
        20000,
        1000,
    )
    assert config.return_sampler_mixture == "global"
    assert config.reference_read_ahead == "memory"


def test_short_budget_keeps_the_training_recipe(tmp_path):
    argv = arguments(tmp_path)
    full, _, _ = entry.resolve(argv)
    short, _, _ = entry.resolve([*argv, "--max-vector-steps", "4000"])
    timed, _, _ = entry.resolve(
        [*argv, "--training-hours", "0.5", "--budget-mode", "wall"]
    )
    assert short == replace(full, max_vector_steps=4000)
    assert timed == replace(full, training_hours=0.5, budget_mode="wall")
    assert timed.horizon == 24 and timed.wm_window == 8
    assert timed.wm_normalization == "online" and not timed.no_critic


def test_specialization_time_budget_keeps_the_training_recipe(tmp_path):
    argv = arguments(tmp_path)
    library = "bones"
    catalog(tmp_path, names=[library], probability=1)
    parent = tmp_path / "shared.policy.pt"
    parent.touch()
    argv += [
        "--specialization-library", library, "--frozen-parent-policy", str(parent),
        "--actor-fine-experts", "32", "--actor-top-k", "32",
        "--stage2-entmax-active-ramp", "--budget-mode", "wall",
    ]
    full, _, _ = entry.resolve([*argv, "--training-hours", "2"])
    short, _, _ = entry.resolve([*argv, "--training-hours", "0.5"])
    assert short == replace(full, training_hours=0.5)
    assert short.horizon == 24 and short.wm_window == 8
    assert short.wm_normalization == "online" and not short.no_critic
