"""Protection opt-in and checkpoint boundaries preserve the existing C8 recipe."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch
from torch import nn

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.baseline_config import BASELINE_ARGS
from holomotion.src.algo.supermimic.checkpoint import (
    FORMAT,
    compatible_protected_sources,
    validate_checkpoint,
)
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.algo.supermimic.networks import RunningNorm
from holomotion.src.algo.supermimic.sample_protection import (
    audit_norms,
    enable_norm_protection,
)


@pytest.fixture
def paths(tmp_path):
    manifest, robot = tmp_path / "manifest.json", tmp_path / "robot.urdf"
    manifest.write_text("{}")
    robot.write_text("<robot/>")
    return dict(manifest=manifest, robot_urdf=robot, output=tmp_path / "out")


def test_c8_default_remains_unprotected_and_opt_in_keeps_other_options(paths):
    prefix = [
        value
        for key, path in paths.items()
        for value in ("--" + key.replace("_", "-"), str(path))
    ]
    parser = build_parser()
    baseline = parser.parse_args(prefix + list(BASELINE_ARGS))
    protected = parser.parse_args(
        prefix + list(BASELINE_ARGS) + ["--physics-sanity-v1"]
    )
    assert not baseline.physics_sanity_v1
    assert SuperMimicConfig.from_mapping(vars(protected)).physics_sanity_v1
    left, right = vars(baseline).copy(), vars(protected).copy()
    left.pop("physics_sanity_v1")
    right.pop("physics_sanity_v1")
    assert left == right


@pytest.mark.parametrize(
    "changes", [dict(deterministic=False), dict(preflight_only=True)]
)
def test_protection_rejects_nonlearning_backends(paths, changes):
    values = dict(
        paths, physics_sanity_v1=True, deterministic=True, budget_mode="steps"
    )
    values.update(changes)
    with pytest.raises(ValueError, match="requires deterministic"):
        SuperMimicConfig.from_mapping(values)


def test_protected_resume_passes_config_without_relaxing_unprotected_resume(
    paths,
):
    checkpoint = paths["manifest"].with_name("parent.pt")
    checkpoint.write_bytes(b"configuration-only fixture")
    values = dict(
        paths, deterministic=True, budget_mode="steps", resume=checkpoint
    )
    with pytest.raises(ValueError, match="fresh run"):
        SuperMimicConfig.from_mapping(values)
    configured = SuperMimicConfig.from_mapping(
        dict(values, physics_sanity_v1=True)
    )
    assert configured.physics_sanity_v1 and configured.resume == checkpoint


def source_pair():
    root = Path(__file__).resolve().parents[1]
    contract = json.loads(
        (
            root
            / "holomotion/src/algo/supermimic/physical_sanity_resume_v1.json"
        ).read_text()
    )
    before = {
        name: digests[0]
        for name, digests in contract[
            "allowed_parent_changed_file_sha256"
        ].items()
    }
    before["unchanged_jax_learner"] = "pinned-c8"
    after = dict.fromkeys(before, "reviewed-protection-release")
    after["unchanged_jax_learner"] = before["unchanged_jax_learner"]
    after.update(dict.fromkeys(contract["added_files"], "new-protection-file"))
    return before, after


def specification(sources, protected=False):
    return dict(
        arguments=dict(
            physics_sanity_v1=protected, actor_fine_experts=0, actor_top_k=0
        ),
        source_sha256=sources,
        input_sha256={"immutable_input": "a"},
        generated_model_sha256="model",
        schedule={"rate": ".4"},
        parameters={"actor": 2},
        actor_observation_dim=93,
        goal_dim=292,
        physics={"dt": 0.005, "control_substeps": 4},
        runtime=dict.fromkeys(
            ("torch", "mujoco", "warp", "mujoco_warp", "torch_cuda"), "pinned"
        ),
    )


def test_resume_accepts_only_pinned_guard_transition_and_same_data():
    before, after = source_pair()
    assert compatible_protected_sources(before, after)
    bundle = dict(format=FORMAT, specification=specification(before))
    current = specification(after, protected=True)
    assert validate_checkpoint(bundle, current) is False
    assert (
        current["protected_recipe_resume"]["repair_class"]
        == "physics_sample_guard_v1"
    )
    bad = deepcopy(current)
    bad["input_sha256"]["immutable_input"] = "different"
    with pytest.raises(ValueError, match="input_sha256"):
        validate_checkpoint(bundle, bad)
    bad = deepcopy(current)
    bad["physics"]["dt"] = 0.0025
    with pytest.raises(ValueError, match="physics"):
        validate_checkpoint(bundle, bad)
    bad = deepcopy(after)
    bad["unchanged_jax_learner"] = "rolled-back-c8"
    assert not compatible_protected_sources(before, bad)
    bad = deepcopy(before)
    bad[next(iter(before))] = "unreviewed-parent"
    assert not compatible_protected_sources(bad, after)
    with pytest.raises(ValueError, match="cannot revert"):
        validate_checkpoint(
            dict(format=FORMAT, specification=current), specification(before)
        )


def test_every_normalizer_filters_nonfinite_rows_and_resume_rejects_bad_stats():
    learner = SimpleNamespace(
        wm=nn.Module(), pi=nn.Module(), critic=nn.Module()
    )
    for module, names in (
        (learner.wm, ("in_norm", "out_norm")),
        (learner.pi, ("obs_norm", "goal_norm")),
        (learner.critic, ("norm",)),
    ):
        for name in names:
            module.add_module(name, RunningNorm(2))
    enable_norm_protection(learner)
    expected = RunningNorm(2)
    expected.update(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    for module in (learner.wm, learner.pi, learner.critic):
        for normalizer in module.children():
            normalizer.update(
                torch.tensor([[1.0, 2.0], [float("nan"), 9.0], [3.0, 4.0]])
            )
            for name in ("mean", "var", "count"):
                assert torch.equal(
                    getattr(normalizer, name), getattr(expected, name)
                )
    assert audit_norms(learner)["changed"] is False
    learner.critic.norm.var.fill_(float("inf"))
    with pytest.raises(ValueError, match="Nonfinite retained normalization"):
        audit_norms(learner)
