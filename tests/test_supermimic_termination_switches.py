"""Training failure ablations retain a common complete-clip benchmark."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.env.reference_tracking.mdp import MDP, RewardCfg
from holomotion.src.env.reference_tracking.task import standard_evaluation_mdp


def fixture(height=True, tilt=True):
    p = torch.zeros(4, 3, dtype=torch.float64)
    rotation = torch.eye(3, dtype=torch.float64).expand(4, 3, 3).clone()
    kin = SimpleNamespace(
        q_lo=torch.full((29,), -2.0), q_hi=torch.full((29,), 2.0)
    )
    motion = SimpleNamespace(root_p=p.clone(), root_R=rotation.clone())
    mdp = MDP(
        kin,
        motion,
        torch.zeros(29),
        RewardCfg(terminate_height=height, terminate_tilt=tilt),
    )
    p[1, 2] = 0.3
    p[3, 2] = 0.3
    rotation[2:] = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        dtype=rotation.dtype,
    )
    return mdp, (p, rotation), torch.arange(4)


@pytest.mark.parametrize(
    "height,tilt", [(True, True), (True, False), (False, True), (False, False)]
)
def test_independent_physical_rules_and_fixed_evaluator(height, tilt):
    mdp, state, frames = fixture(height, tilt)
    assert mdp.termination(state, frames).tolist() == [
        False,
        height,
        tilt,
        height or tilt,
    ]
    evaluation = standard_evaluation_mdp(mdp)
    assert evaluation.cfg.terminate_height and evaluation.cfg.terminate_tilt
    assert evaluation.termination(state, frames).tolist() == [
        False,
        True,
        True,
        True,
    ]
    assert (
        evaluation is not mdp
        and evaluation.kin is mdp.kin
        and evaluation.motion is mdp.motion
    )


@pytest.mark.parametrize(
    "height,tilt", [(True, True), (True, False), (False, True), (False, False)]
)
def test_soft_survival_removes_disabled_rule_and_its_gradient(height, tilt):
    mdp, state, frames = fixture(height, tilt)
    p, rotation = [x.clone().requires_grad_() for x in state]
    value = mdp.soft_termination((p, rotation), frames)
    if not height and not tilt:
        assert torch.equal(value, torch.zeros_like(value))
        assert not value.requires_grad
        return
    value.sum().backward()
    if not height:
        assert p.grad is None or torch.count_nonzero(p.grad) == 0
    else:
        assert p.grad[:, 2].abs().max() > 0
    if not tilt:
        assert rotation.grad is None or torch.count_nonzero(rotation.grad) == 0
    else:
        assert rotation.grad[:, 2, 2].abs().max() > 0


def test_default_hard_and_soft_outputs_and_gradients_match_original_formula():
    mdp, state, frames = fixture()
    p, rotation = [x.clone().requires_grad_() for x in state]
    ez = (mdp.motion.root_p[frames, 2] - p[:, 2]).abs()
    et = (mdp.motion.root_R[frames, 2, 2] - rotation[:, 2, 2]).abs()
    hard = (ez > 0.25) | (et > 0.8)
    soft = 1 - (1 - torch.sigmoid((ez - 0.25) / 0.02)) * (
        1 - torch.sigmoid((et - 0.8) / 0.04)
    )
    actual = mdp.soft_termination((p, rotation), frames)
    assert torch.equal(mdp.termination((p, rotation), frames), hard)
    assert torch.equal(actual, soft)
    expected_grad = torch.autograd.grad(
        soft.sum(), (p, rotation), retain_graph=True
    )
    actual_grad = torch.autograd.grad(actual.sum(), (p, rotation))
    assert all(
        torch.equal(a, b)
        for a, b in zip(actual_grad, expected_grad, strict=True)
    )


@pytest.mark.parametrize(
    "height,tilt", [(True, True), (True, False), (False, True), (False, False)]
)
def test_cli_and_config_preserve_each_boolean_switch(tmp_path, height, tilt):
    manifest = tmp_path / "input.json"
    robot = tmp_path / "robot.urdf"
    manifest.write_text("{}")
    robot.write_text("<robot/>")
    namespace = build_parser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--robot-urdf",
            str(robot),
            "--output",
            str(tmp_path / "out"),
            "--terminate-height" if height else "--no-terminate-height",
            "--terminate-tilt" if tilt else "--no-terminate-tilt",
        ]
    )
    config = SuperMimicConfig.from_mapping(vars(namespace))
    assert config.terminate_height is height and config.terminate_tilt is tilt


@pytest.mark.parametrize("key", ["terminate_height", "terminate_tilt"])
def test_non_boolean_switch_is_rejected(tmp_path, key):
    with pytest.raises(ValueError, match="must be a boolean"):
        SuperMimicConfig(
            manifest=tmp_path, robot_urdf=tmp_path, output=tmp_path, **{key: 1}
        ).validate()
