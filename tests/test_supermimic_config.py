"""Configuration boundaries shared by the native parser and training code."""

import json
from dataclasses import asdict

import pytest

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.config import SuperMimicConfig


@pytest.fixture
def paths(tmp_path):
    manifest, robot = tmp_path / "manifest.json", tmp_path / "robot.urdf"
    manifest.write_text("{}")
    robot.write_text("<robot/>")
    return dict(
        manifest=manifest, robot_urdf=robot, output=tmp_path / "output"
    )


def test_cli_and_programmatic_recipe_have_identical_defaults(paths):
    parser = build_parser()
    namespace = parser.parse_args(
        [
            item
            for key, value in paths.items()
            for item in ("--" + key.replace("_", "-"), str(value))
        ]
    )
    actual = SuperMimicConfig.from_mapping(vars(namespace))
    wanted = SuperMimicConfig.from_mapping(paths)
    assert actual == wanted


def test_collision_workspace_reuse_requires_qualified_physics(paths):
    with pytest.raises(ValueError, match="pinned deterministic"):
        SuperMimicConfig.from_mapping(dict(paths, reuse_collision_workspace=True))
    configured = SuperMimicConfig.from_mapping(
        dict(paths, reuse_collision_workspace=True, deterministic=True,
             budget_mode="steps")
    )
    assert configured.reuse_collision_workspace
    with pytest.raises(ValueError, match="pinned deterministic"):
        SuperMimicConfig.from_mapping(
            dict(paths, reuse_collision_workspace=True, deterministic=True,
                 physics_backend="isaac_physx")
        )


def test_dense_world_model_cli_and_config_agree(paths):
    argv = [
        item
        for key, value in paths.items()
        for item in ("--" + key.replace("_", "-"), str(value))
    ]
    parsed = build_parser().parse_args(
        argv + ["--world-model", "dense_transformer"]
    )
    assert (
        SuperMimicConfig.from_mapping(vars(parsed)).world_model
        == "dense_transformer"
    )
    with pytest.raises(ValueError, match="world model"):
        SuperMimicConfig.from_mapping(dict(paths, world_model="unknown"))


@pytest.mark.parametrize(
    "experts,top_k", [(0, 0), (1, 1), (2, 2), (4, 2), (8, 2)]
)
def test_routed_actor_cli_matches_validated_recipe(paths, experts, top_k):
    arguments = [
        item
        for key, value in paths.items()
        for item in ("--" + key.replace("_", "-"), str(value))
    ] + [
        "--actor",
        "shared_transformer",
        "--actor-fine-experts",
        str(experts),
        "--actor-top-k",
        str(top_k),
    ]
    configured = SuperMimicConfig.from_mapping(
        vars(build_parser().parse_args(arguments))
    )
    assert (configured.actor_fine_experts, configured.actor_top_k) == (
        experts,
        top_k,
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(actor_fine_experts=-1),
        dict(actor_top_k=-1),
        dict(actor_fine_experts=1, actor_top_k=0),
        dict(actor_fine_experts=0, actor_top_k=1),
        dict(actor_fine_experts=2, actor_top_k=3),
        dict(actor_fine_experts=True, actor_top_k=1),
        dict(actor_fine_experts=2, actor_top_k=True),
        dict(actor_fine_experts=2, actor_top_k=2, actor="mlp"),
    ],
)
def test_invalid_routed_actor_recipe_fails_before_training(paths, changes):
    values = dict(paths, actor="shared_transformer")
    values.update(changes)
    with pytest.raises(ValueError):
        SuperMimicConfig.from_mapping(values)


def test_cli_goal_spacing_preserves_goal_feature_width(paths):
    namespace = build_parser().parse_args(
        [
            item
            for key, value in paths.items()
            for item in ("--" + key.replace("_", "-"), str(value))
        ]
        + ["--goal-stride", "2"]
    )
    configured = SuperMimicConfig.from_mapping(vars(namespace))
    assert configured.goal_stride == 2 and configured.goal_frames == 10


@pytest.mark.parametrize("hist", [16, 20, 24, 28, 32])
def test_original_input_spaced_recipe_cli_and_serialization(paths, hist):
    arguments = [
        item
        for key, value in paths.items()
        for item in ("--" + key.replace("_", "-"), str(value))
    ] + [
        "--actor",
        "shared_transformer",
        "--actor-input",
        "original_moe",
        "--kv-reuse",
        "--goal-stride",
        "2",
        "--goal-frames",
        "10",
        "--hist",
        str(hist),
        "--horizon",
        "24",
        "--seed",
        "0",
        "--lr",
        "0.0004",
        "--utd",
        "0.4",
        "--pi-batch",
        "4096",
        "--pi-microbatch",
        "2048",
        "--world-only-updates",
        "500",
        "--action-noise",
        "0.1",
        "--max-hours",
        "0.5",
    ]
    recipe = SuperMimicConfig.from_mapping(
        vars(build_parser().parse_args(arguments))
    )
    restored = SuperMimicConfig.from_mapping(
        json.loads(json.dumps(asdict(recipe), default=str))
    )
    assert restored == recipe
    assert recipe.actor_input == "original_moe" and recipe.goal_stride == 2
    assert (
        recipe.goal_frames == 10 and recipe.hist == hist and recipe.seed == 0
    )
    assert recipe.resume is None and recipe.max_hours == 0.5


@pytest.mark.parametrize(
    "overrides",
    [
        dict(buffer_steps=2),
        dict(warmup_steps=0),
        dict(pi_microbatch=0),
        dict(goal_stride=0),
        dict(goal_stride=True),
        dict(utd="nan"),
        dict(gamma=1),
        dict(action_noise=float("inf")),
        dict(compile="false"),
        dict(max_hours=float("nan")),
        dict(num_envs=True),
        dict(training_reward="unknown"),
        dict(training_reward="native_v1"),
        dict(typo_batch=8),
    ],
)
def test_reject_invalid_recipe_before_starting_physics(paths, overrides):
    with pytest.raises(ValueError):
        SuperMimicConfig.from_mapping(dict(paths, **overrides))


def test_existing_nonempty_output_is_never_overwritten(paths):
    paths["output"].mkdir()
    (paths["output"] / "checkpoint.pt").write_bytes(b"previous experiment")
    with pytest.raises(ValueError, match="empty"):
        SuperMimicConfig.from_mapping(paths)


def test_short_physics_preflight_does_not_require_training_replay_warmup(
    paths,
):
    config = SuperMimicConfig.from_mapping(
        dict(paths, preflight_only=True, warmup_steps=1)
    )
    assert config.warmup_steps == 1
