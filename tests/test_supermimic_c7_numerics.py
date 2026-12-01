"""Qualify opt-in C7 treatments without changing the incumbent recipe."""

import ast
from pathlib import Path
import pytest
import torch
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.scripts.training.holomotion_1_5_runner import build_parser


@pytest.mark.parametrize(
    "head,timing,activation",
    [
        (0.01, "before_action", "silu"),
        (1.0, "before_action", "silu"),
        (0.01, "after_collection", "silu"),
        (0.01, "before_action", "gelu"),
        (1.0, "after_collection", "gelu"),
    ],
)
def test_combination_config(head, timing, activation, tmp_path):
    (tmp_path / "m").write_text("{}")
    (tmp_path / "r").write_text("<robot/>")
    args = build_parser().parse_args(
        [
            "--manifest",
            str(tmp_path / "m"),
            "--robot-urdf",
            str(tmp_path / "r"),
            "--output",
            str(tmp_path / "o"),
            "--actor",
            "shared_transformer",
            "--actor-head-scale",
            str(head),
            "--normalization-timing",
            timing,
            "--wm-activation",
            activation,
        ]
    )
    cfg = SuperMimicConfig.from_mapping(vars(args))
    cfg.validate()
    assert (
        cfg.actor_head_scale,
        cfg.normalization_timing,
        cfg.wm_activation,
    ) == (head, timing, activation)


def test_collection_order_and_stage_freeze():
    from holomotion.src.algo.supermimic import training

    tree = ast.parse(Path(training.__file__).read_text())
    selected = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "update_actor_norm"
            for t in n.targets
        )
    ]
    assert len(selected) == 1
    expr = compile(ast.Expression(selected[0].value), "<freeze>", "eval")
    from types import SimpleNamespace

    for routed in (False, True):
        args = SimpleNamespace(
            frozen_moe=False,
            continue_shared=False,
            warmstart_models=None,
            shared_stage_steps=15000,
        )
        schedule = SimpleNamespace(vector_steps=15000 if routed else 100)
        assert eval(expr, {"args": args, "schedule": schedule}) == (not routed)
    source = Path(training.__file__).read_text()
    before = source.index(
        'if update_actor_norm and args.normalization_timing == "before_action"'
    )
    action = source.index("            action = (", before)
    step = source.index("transition = env.step(executed)", action)
    after = source.index(
        'if update_actor_norm and args.normalization_timing == "after_collection"',
        step,
    )
    assert before < action < step < after


def test_head_init_only_changes_output_scale():
    from holomotion.src.algo.supermimic.transformer import (
        SharedTransformerPolicy,
    )

    kwargs = dict(
        obs_dim=383,
        goal_dim=292,
        hist=2,
        input_representation="heft_style",
        options=dict(
            d_model=32, n_heads=4, n_kv_heads=2, obs_embed_mlp_hidden=64
        ),
    )
    torch.manual_seed(42)
    small = SharedTransformerPolicy(**kwargs)
    rng = torch.get_rng_state().clone()
    torch.manual_seed(42)
    large = SharedTransformerPolicy(**kwargs, action_head_scale=1.0)
    assert torch.equal(rng, torch.get_rng_state())
    key = [
        n
        for n, _ in small.named_parameters()
        if n.startswith("net.action_mu_head") and n.endswith("weight")
    ][-1]
    for name, value in small.state_dict().items():
        other = large.state_dict()[name]
        torch.testing.assert_close(
            value, other * 0.01 if name == key else other, atol=0, rtol=0
        )
