"""CPU regression checks for shared contact DR and native control readback."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]


def domain_class():
    tree = ast.parse(
        (
            ROOT
            / "holomotion/src/env/mjlab/components/domain_randomization.py"
        ).read_text()
    )

    # Stub only the external event-manager API; retain actual source imports.
    def requires_model_fields(*fields, **kwargs):
        def decorate(function):
            function.model_fields = fields
            return function

        return decorate

    nodes = [n for n in tree.body if not isinstance(n, ast.ImportFrom)]
    ns = {
        "requires_model_fields": requires_model_fields,
        "RecomputeLevel": SimpleNamespace(set_const="set_const"),
    }
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]), "native_dr_source", "exec"
        ),
        ns,
    )
    return ns["DomainRandomization"]


def friction_runtime(n=256):
    bodies = [0, 1, 2, 2, 2, 3, 3, 3, 4]
    return SimpleNamespace(
        device=torch.device("cpu"),
        num_envs=n,
        robot=SimpleNamespace(
            body_names=[
                "pelvis",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
                "arm",
                "torso",
            ],
            indexing=SimpleNamespace(body_ids=torch.arange(1, 6)),
        ),
        sim=SimpleNamespace(
            model=SimpleNamespace(
                geom_friction=torch.tensor([1.0, 0.005, 0.0001]).repeat(
                    n, 9, 1
                )
            ),
            mj_model=SimpleNamespace(geom_bodyid=bodies),
            expand_model_fields=lambda fields: None,
            recompute_constants=lambda level: None,
            forward=lambda: None,
        ),
    )


def material(shared=()):
    return {
        "rigid_body_material": {
            "mode": "startup",
            "params": {
                "body_names": ".*",
                "num_buckets": 64,
                "dynamic_friction_range": [0.3, 1.2],
                "shared_friction_body_names": list(shared),
            },
        }
    }


def test_shared_feet_preserve_other_geoms_rng_and_other_friction_components():
    cls = domain_class()
    base, shared = friction_runtime(), friction_runtime()
    torch.manual_seed(17)
    cls(base, material())
    before_rng = torch.get_rng_state().clone()
    torch.manual_seed(17)
    dr = cls(
        shared, material(["left_ankle_roll_link", "right_ankle_roll_link"])
    )
    assert torch.equal(before_rng, torch.get_rng_state())
    a, b = base.sim.model.geom_friction, shared.sim.model.geom_friction
    assert torch.equal(a[:, [0, 1, 8]], b[:, [0, 1, 8]])
    assert torch.equal(a[..., 1:], b[..., 1:])
    feet = b[:, 2:8, 0]
    assert torch.equal(feet, feet[:, :1].expand_as(feet))
    assert feet.min() >= 0.3 and feet.max() <= 1.2
    assert feet[:, 0].unique().numel() > 16
    assert (a[:, 2:8, 0].amax(-1) > a[:, 2:8, 0].amin(-1)).any()
    assert dr.shared_friction_receipt["max_within_environment_spread"] == 0
    assert dr.shared_friction_receipt["geom_count"] == 6


def test_shared_selector_rejects_body_without_collision_geoms():
    with pytest.raises(ValueError, match="every selected body"):
        domain_class()(
            friction_runtime(), material(["left_ankle_roll_link", "torso"])
        )
