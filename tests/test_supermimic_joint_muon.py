"""CPU coverage for actor and world-model Muon and packed routed experts."""

from dataclasses import asdict
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.baseline_config import BASELINE_ARGS
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.algo.supermimic.learner import ReferenceLearner
from holomotion.src.algo.supermimic.reproducibility import numerical_digest

ACTOR_FFN_MATRICES = (
    "mlp.gate_up_proj.weight",
    "mlp.down_proj.weight",
)
PACKED_NAMES = ("net.layers.0.gate_up_proj", "net.layers.0.down_proj")


def test_joint_muon_changes_only_its_cli_flag(tmp_path):
    manifest, urdf = tmp_path / "manifest.json", tmp_path / "robot.urdf"
    manifest.touch()
    urdf.touch()
    args = [
        "--manifest",
        str(manifest),
        "--robot-urdf",
        str(urdf),
        "--output",
        str(tmp_path / "training"),
        *BASELINE_ARGS,
        "--muon-scope",
        "none",
        "--actuator-model",
        "mixed",
        "--hist",
        "8",
    ]
    parser = build_parser()
    base = SuperMimicConfig.from_mapping(vars(parser.parse_args(args)))
    joint = SuperMimicConfig.from_mapping(
        vars(parser.parse_args([*args, "--muon-scope", "public"]))
    )
    assert base.muon_scope == "none"
    assert asdict(joint) == dict(asdict(base), muon_scope="public")
    for changes in (
        dict(
            actor="mlp",
            actor_head_scale=0.01,
            shared_stage_steps=0,
            routed_stage_steps=0,
            actor_input="supermimic",
            kv_reuse=False,
        ),
        dict(
            world_model="dense_transformer",
            actuator_model="unitree",
            training_cuda_graph=False,
            wm_prediction="state_delta",
        ),
    ):
        with pytest.raises(ValueError, match="Muon requires"):
            SuperMimicConfig.from_mapping(dict(asdict(joint), **changes))


def learner(scope):
    args = SimpleNamespace(
        device="cpu",
        goal_frames=4,
        hist=8,
        horizon=24,
        lr=0.0004,
        compile=False,
        actor="shared_transformer",
        critic_model="dense_transformer",
        actuator_model="mixed",
        actor_input="heft_style",
        kv_reuse=True,
        muon_scope=scope,
        shared_actor_lr_multiplier=0.5,
    )
    return ReferenceLearner(args, None, SimpleNamespace(obs_dim=383), None)


def test_joint_muon_scope_initialization_and_learning_rates():
    torch.manual_seed(4)
    base = learner("none")
    base_rng = torch.random.get_rng_state()
    torch.manual_seed(4)
    joint = learner("public")
    assert torch.equal(torch.random.get_rng_state(), base_rng)
    base.set_learning_rate(0.0002)
    joint.set_learning_rate(0.0002)
    assert type(joint.opt_v) is torch.optim.Adam
    assert numerical_digest(base.opt_v.state_dict()) == numerical_digest(
        joint.opt_v.state_dict()
    )
    for run in (base, joint):
        for parameter in run.critic.parameters():
            parameter.grad = torch.ones_like(parameter)
        run.opt_v.step()
    assert numerical_digest(base.critic.state_dict()) == numerical_digest(
        joint.critic.state_dict()
    )
    assert numerical_digest(base.opt_v.state_dict()) == numerical_digest(
        joint.opt_v.state_dict()
    )
    for model, opt, muon_names, betas, rate in (
        (
            "wm",
            "opt_wm",
            ["net.3.weight", "net.6.weight"],
            (0.9, 0.999),
            0.0002,
        ),
        (
            "pi",
            "opt_pi",
            [f"net.layers.0.{name}" for name in ACTOR_FFN_MATRICES],
            (0.9, 0.95),
            0.0001,
        ),
    ):
        model_base, model_joint = getattr(base, model), getattr(joint, model)
        assert numerical_digest(model_base.state_dict()) == numerical_digest(
            model_joint.state_dict()
        )
        base_optimizer = getattr(base, opt)
        assert type(base_optimizer) is torch.optim.Adam
        assert set(base_optimizer.state_dict()) == {"state", "param_groups"}
        adam, muon = getattr(joint, opt).param_groups
        assert muon["param_names"] == muon_names
        assert adam["param_names"] == [
            name
            for name, _ in model_joint.named_parameters()
            if name not in muon_names
        ]
        assert adam["betas"] == betas
        assert adam["lr"] == muon["lr"] == rate
        assert muon["weight_decay"] == 0
        assert muon["adjust_lr_fn"] == "match_rms_adamw"


def test_routed_muon_updates_original_storage_once_after_clipping():
    joint = learner("public")
    shared = {
        key: value.clone() for key, value in joint.pi.state_dict().items()
    }
    joint.enter_routed_stage()
    joint.set_learning_rate(0.002)
    actor = joint.pi
    optimizer = joint.opt_pi
    adam, muon = optimizer.param_groups
    assert adam["lr"] == muon["lr"] == 0.002
    assert adam["param_names"] == ["net.layers.0.router.weight"]
    assert muon["param_names"] == [
        f"{name}[{index}]" for name in PACKED_NAMES for index in range(2)
    ]
    original = dict(actor.named_parameters())
    assert set(
        name for name, parameter in original.items() if parameter.requires_grad
    ) == {
        *PACKED_NAMES,
        *adam["param_names"],
    }
    assert all(
        view.is_leaf and not view.requires_grad for view in muon["params"]
    )
    for name, packed in original.items():
        if name in PACKED_NAMES:
            assert packed.ndim == 3
            for index, weight in enumerate(packed):
                view = muon["params"][
                    muon["param_names"].index(f"{name}[{index}]")
                ]
                assert view.data_ptr() == weight.data_ptr()

    packed_weights = [original[name] for name in PACKED_NAMES]
    pattern = torch.linspace(0.1, 0.3, packed_weights[0].shape[-1])
    # Give both banks true autograd gradients before the standard global clip.
    loss = sum(
        (
            (parameter.square() + parameter * pattern[: parameter.shape[-1]])
            * 1e4
        ).sum()
        for parameter in packed_weights
    )
    loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    nn.utils.clip_grad_value_(actor.parameters(), 0.1)
    clipped = [parameter.grad.clone() for parameter in packed_weights]
    reference_weights = [weight.detach().clone() for weight in muon["params"]]
    reference = torch.optim.Muon(
        reference_weights,
        lr=0.002,
        weight_decay=0,
        adjust_lr_fn="match_rms_adamw",
    )
    for weight, gradient in zip(
        reference_weights,
        [gradient for bank in clipped for gradient in bank],
        strict=True,
    ):
        weight.grad = gradient
    reference.step()
    optimizer.step()

    for actual, expected in zip(
        muon["params"], reference_weights, strict=True
    ):
        assert torch.equal(actual, expected)
        assert actual.grad is None
    for actual, expected in zip(packed_weights, clipped, strict=True):
        assert torch.equal(actual.grad, expected)
    for name, value in actor.state_dict().items():
        before = name.replace(".shared_experts.", ".mlp.")
        if before in shared:
            assert torch.equal(value, shared[before])
    optimizer.zero_grad(set_to_none=False)
    assert all(
        torch.count_nonzero(parameter.grad) == 0
        for parameter in packed_weights
    )
    optimizer.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in packed_weights)


def test_routed_optimizer_roundtrip_preserves_next_step():
    def step(run):
        run.opt_pi.zero_grad()
        for param in run.pi.parameters():
            if param.requires_grad:
                param.grad = param.detach() + 0.1
        run.opt_pi.step()

    original = learner("public")
    original.enter_routed_stage()
    original.set_learning_rate(0.0003)
    step(original)
    payload = BytesIO()
    torch.save(
        (original.pi.state_dict(), original.opt_pi.state_dict()), payload
    )
    payload.seek(0)
    actor_state, optimizer_state = torch.load(
        payload, map_location="cpu", weights_only=True
    )

    restored = learner("public")
    restored.enter_routed_stage()
    restored.pi.load_state_dict(actor_state)
    restored.opt_pi.load_state_dict(optimizer_state)
    step(original)
    step(restored)
    assert numerical_digest(restored.pi.state_dict()) == numerical_digest(
        original.pi.state_dict()
    )
    assert numerical_digest(restored.opt_pi.state_dict()) == numerical_digest(
        original.opt_pi.state_dict()
    )
    with pytest.raises(ValueError, match="optimizer checkpoint"):
        restored.opt_pi.load_state_dict(
            torch.optim.Adam(restored.pi.parameters()).state_dict()
        )


@pytest.mark.parametrize(
    "scope, optimizer_name, matrices",
    (
        (
            "actor",
            "opt_pi",
            [f"net.layers.0.{name}" for name in ACTOR_FFN_MATRICES],
        ),
        ("world", "opt_wm", ["net.3.weight", "net.6.weight"]),
        (
            "critic",
            "opt_v",
            ["block.mlp.gate_up_proj.weight", "block.mlp.down_proj.weight"],
        ),
    ),
)
def test_singleton_scope_selects_only_one_optimizer(
    scope, optimizer_name, matrices
):
    run = learner(scope)
    for name in ("opt_pi", "opt_wm", "opt_v"):
        optimizer = getattr(run, name)
        if name == optimizer_name:
            assert optimizer.param_groups[1]["param_names"] == matrices
        else:
            assert type(optimizer) is torch.optim.Adam
    run.enter_routed_stage()
    if scope == "actor":
        adam, muon = run.opt_pi.param_groups
        assert adam["param_names"] == ["net.layers.0.router.weight"]
        assert muon["param_names"] == [
            f"{name}[{index}]" for name in PACKED_NAMES for index in range(2)
        ]
    else:
        assert type(run.opt_pi) is torch.optim.Adam


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Batched packed Muon is a CUDA path"
)
def test_batched_packed_muon_matches_reference_and_restores_momentum():
    from holomotion.src.algo.supermimic.joint_optimizer import _AdamWithMuon

    generator = torch.Generator(device="cuda").manual_seed(61)
    templates = [
        torch.randn(s, device="cuda", generator=generator)
        for s in ((1024, 16, 16), (1024, 8, 16), (1024, 4))
    ]

    def make():
        values = [nn.Parameter(x.clone()) for x in templates]
        opt = _AdamWithMuon(
            [(f"parameter_{i}", p) for i, p in enumerate(values)],
            set(),
            {id(p) for p in values[:2]},
            lr=3e-5,
            betas=(0.9, 0.95),
        )
        return values, opt

    old, reference = make()
    new, batched = make()
    assert batched._batched_muon
    reference._batched_muon = False
    post_steps = []
    batched.register_step_post_hook(lambda *_: post_steps.append(True))

    for step in range(3):
        for p, q in zip(old, new, strict=True):
            grad = (
                torch.randn(p.shape, device=p.device, generator=generator)
                * 0.003
            )
            if grad.ndim == 3:
                grad[step % 2 :: 2].zero_()
            p.grad = q.grad = grad
        reference.step()
        batched.step()
        for p, q in zip(old, new, strict=True):
            torch.testing.assert_close(p, q, atol=5e-6, rtol=1e-5)
        for (_, old_experts), (_, new_experts) in zip(
            reference.packed, batched.packed, strict=True
        ):
            expected = torch.stack(
                [
                    reference.muon.state[x]["momentum_buffer"]
                    for x in old_experts
                ]
            )
            actual = torch.stack(
                [batched.muon.state[x]["momentum_buffer"] for x in new_experts]
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if step == 0:
            with BytesIO() as checkpoint:
                torch.save(reference.state_dict(), checkpoint)
                checkpoint.seek(0)
                batched.load_state_dict(
                    torch.load(checkpoint, weights_only=True)
                )
    assert len(post_steps) == 3
