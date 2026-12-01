"""Verify the native parser and typed configuration agree."""

from dataclasses import fields

import pytest
from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.config import SuperMimicConfig

def test_every_parser_destination_is_registered_in_typed_configuration():
    destinations = {
        a.dest for a in build_parser()._actions if a.dest != "help"
    }
    registered = {f.name for f in fields(SuperMimicConfig)}
    assert not destinations - registered


@pytest.mark.parametrize(
    "mixture,sampler",
    [("typo", "official"), ("eligible-components", "legacy")],
)
def test_mixture_validation_rejects_invalid_programmatic_options(
    tmp_path, mixture, sampler
):
    m, r = tmp_path / "m", tmp_path / "r"
    m.touch()
    r.touch()
    with pytest.raises(ValueError, match="mixture|official"):
        SuperMimicConfig.from_mapping(
            dict(
                manifest=m,
                robot_urdf=r,
                output=tmp_path / "o",
                return_sampler=sampler,
                return_sampler_mixture=mixture,
            )
        )
