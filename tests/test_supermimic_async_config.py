"""Explicit opt-in protects ordinary C8 and fixed evaluation domains."""

from pathlib import Path

import pytest

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.config import SuperMimicConfig


@pytest.fixture
def options(tmp_path):
    manifest, robot = tmp_path / "manifest.json", tmp_path / "robot.urdf"
    manifest.write_text("{}")
    robot.write_text("<robot/>")
    return dict(
        manifest=manifest, robot_urdf=robot, output=tmp_path / "out",
        reference_storage="async", reference_bank_frames=4096,
        deterministic=True, budget_mode="steps", return_sampler="official",
        evaluation_manifest=manifest,
    )


@pytest.mark.parametrize("publication,read_ahead", [
    ("banks", "memory"), ("pages", "memory"), ("pages", "region"),
])
def test_cli_and_config_share_async_contract(options, publication, read_ahead):
    options = dict(options, reference_publication=publication,
                   reference_read_ahead=read_ahead)
    argv = []
    for key, value in options.items():
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    actual = SuperMimicConfig.from_mapping(
        vars(build_parser().parse_args(argv))
    )
    assert actual == SuperMimicConfig.from_mapping(options)
    assert isinstance(actual.evaluation_manifest, Path)


@pytest.mark.parametrize("change,reason", [
    ({"reference_bank_frames": 50}, "bank budget"),
    ({"reference_cache_clips": 0}, "clip capacity"),
    ({"reference_workers": -1}, "worker count"),
    ({"reference_publication": "unknown"}, "publication mode"),
    ({"reference_ram_reuse": "unknown"}, "RAM reuse mode"),
    ({"reference_ram_reuse": "auto"}, "RAM reuse requires page publication"),
    ({"reference_read_ahead": "unknown"}, "read-ahead mode"),
    ({"reference_read_ahead": "region"}, "requires page publication"),
    ({"reference_publication": "pages", "reference_read_ahead": "region",
      "reference_ram_reuse": "auto"}, "requires RAM reuse off"),
    ({"reference_publication": "pages", "reference_storage": "eager"},
     "Page publication requires async"),
    ({"deterministic": False}, "deterministic physics"),
    ({"return_sampler": "legacy"}, "official ReturnSampler"),
    ({"evaluation_manifest": None}, "evaluation manifest"),
    ({"resume": Path("absent.pt")}, "resume requires pages"),
    ({"reference_storage": "eager"}, "capacities require async"),
])
def test_invalid_async_contract_fails_before_data_or_gpu(
    options, change, reason
):
    with pytest.raises(ValueError, match=reason):
        SuperMimicConfig.from_mapping(dict(options, **change))


def test_no_evaluation_diagnostic_does_not_need_fixed_eval_data(options):
    configured = SuperMimicConfig.from_mapping(dict(
        options, evaluation_manifest=None, skip_evaluation=True,
    ))
    assert configured.skip_evaluation


def test_ram_reuse_is_opt_in_with_page_publication(options):
    options = dict(options, reference_publication="pages",
                   reference_ram_reuse="auto")
    actual = SuperMimicConfig.from_mapping(options)
    assert actual.reference_ram_reuse == "auto"
    assert SuperMimicConfig.from_mapping({
        key: value for key, value in options.items()
        if key != "reference_ram_reuse"
    }).reference_ram_reuse == "off"


def test_omitted_bank_budget_uses_adaptive_planning(options):
    configured = SuperMimicConfig.from_mapping(dict(
        options, reference_bank_frames=None,
    ))
    assert configured.reference_bank_frames is None


def test_data_reset_guards_are_explicit_and_do_not_change_timestep(options):
    from holomotion.src.algo.supermimic.backends import _reset_options

    configured = SuperMimicConfig.from_mapping(dict(
        options, reset_ground_guard=True, reset_velocity_guard=True,
    ))
    assert _reset_options(configured) == dict(
        reset_ground_guard=True, reset_velocity_guard=True,
        reset_ground_max_penetration=0.02,
    )
    assert _reset_options(SuperMimicConfig(**options)) == {}
    with pytest.raises(ValueError, match="ground/finite-state rejection"):
        SuperMimicConfig.from_mapping(dict(options, reset_velocity_guard=True))
