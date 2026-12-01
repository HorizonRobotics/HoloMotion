"""Checks for exact shared-to-two-expert migration and trainable scope."""
import torch
import pytest

from holomotion.src.algo.supermimic.frozen_moe import (
    configure_frozen_actor,
    migrate_shared_actor,
)
from holomotion.src.algo.supermimic.transformer import SharedTransformerPolicy


@pytest.mark.parametrize("experts", [2, 4, 8])
def test_migration_zero_residual_and_learning(experts):
    torch.set_num_threads(2)
    kw = dict(obs_dim=604, goal_dim=730, hist=32, kv_reuse=True,
              input_representation="original_moe")
    original = SharedTransformerPolicy(**kw).eval()
    migrated = SharedTransformerPolicy(**kw, options=dict(num_fine_experts=experts, top_k=2)).eval()
    migrate_shared_actor(migrated, original.state_dict())
    configure_frozen_actor(migrated)
    optim = torch.optim.Adam((p for p in migrated.parameters() if p.requires_grad), lr=4e-4)
    before = {n: p.detach().clone() for n, p in migrated.named_parameters() if not p.requires_grad}
    original.begin_rollout()
    migrated.begin_rollout()
    for step in range(4):
        obs, goal = torch.randn(2, 604), torch.randn(2, 730)
        fresh = torch.tensor([step == 0, step in (0, 2)])
        with torch.no_grad():
            expected = original.rollout_action(obs, goal, fresh)
            actual = migrated.rollout_action(obs, goal, fresh)
        assert torch.equal(expected, actual)
        assert torch.equal(original._rollout[0], migrated._rollout[0])
    token = torch.randn(2, 604, requires_grad=True)
    state = migrated.prefill_training(torch.randn(2, 3, 604))
    action, _ = migrated.training_step(token, state)
    action.square().mean().backward()
    layer = migrated.net.layers[0]
    assert layer.down_proj.grad.abs().max() > 0
    assert token.grad.abs().max() > 0
    optim.step()
    optim.zero_grad(set_to_none=True)
    action, _ = migrated.training_step(torch.randn(2,604), state)
    action.square().mean().backward()
    assert layer.gate_up_proj.grad.abs().max() > 0
    assert layer.router.weight.grad.abs().max() > 0
    for name, parameter in migrated.named_parameters():
        if name in before:
            assert torch.equal(parameter, before[name]) and parameter.grad is None


@pytest.mark.parametrize("experts", [4, 8])
def test_sparse_routing_uses_only_selected_experts(experts):
    torch.manual_seed(13)
    model = SharedTransformerPolicy(
        obs_dim=604, goal_dim=730, hist=32, kv_reuse=True,
        input_representation="original_moe",
        options=dict(num_fine_experts=experts, top_k=2),
    ).eval()
    layer = model.net.layers[0]
    x = torch.randn(1, 1, 512)
    ref = model.net._compute_router_hidden(torch.randn(1, 1, 604))
    with torch.no_grad():
        with pytest.raises(ValueError, match="requires the reference motion"):
            layer.compute_moe_ffn(x)
        y, chosen, _ = layer.compute_moe_ffn(x, router_x=ref, return_routing_debug=True)
        ids = chosen.flatten().tolist()
        assert len(ids) == len(set(ids)) == 2
        unused = next(i for i in range(experts) if i not in ids)
        layer.down_proj[unused].add_(100)
        unchanged, _, _ = layer.compute_moe_ffn(x, router_x=ref, return_routing_debug=True)
        assert torch.equal(y, unchanged)
        layer.down_proj[ids[0]].add_(1)
        changed, _, _ = layer.compute_moe_ffn(x, router_x=ref, return_routing_debug=True)
        assert not torch.equal(y, changed)


def test_fresh_two_expert_actor_trains_backbone_and_experts():
    model = SharedTransformerPolicy(
        obs_dim=604, goal_dim=730, hist=32, kv_reuse=True,
        input_representation="original_moe",
        options=dict(num_fine_experts=2, top_k=2),
    ).train()
    assert all(p.requires_grad for p in model.parameters())
    prefix = model.prefill_training(torch.randn(8, 4, 604))
    action, _ = model.training_step(torch.randn(8, 604), prefix)
    action.square().mean().backward()
    layer = model.net.layers[0]
    assert layer.shared_experts.down_proj.weight.grad.abs().max() > 0
    assert layer.down_proj.grad.abs().max() > 0
    assert layer.gate_up_proj.grad.abs().max() > 0
    assert layer.router.weight.grad.abs().max() > 0


def test_in_process_stage_transition_preserves_action_and_optimizer_scope():
    from types import SimpleNamespace
    from holomotion.src.algo.supermimic.learner import ReferenceLearner

    torch.set_num_threads(2)
    learner = ReferenceLearner.__new__(ReferenceLearner)
    learner.dev, learner.K, learner.Hh = 'cpu', 4, 32
    learner.mdp = SimpleNamespace(obs_dim=383)
    learner.args = SimpleNamespace(kv_reuse=True, actor_input='heft_style', lr=0.0004)
    learner.pi = SharedTransformerPolicy(383, 292, hist=32, kv_reuse=True, input_representation='heft_style').eval()
    learner.opt_pi = torch.optim.Adam(learner.pi.parameters())
    policy = learner.pi
    token = torch.randn(2, 383)
    before, _ = policy.training_step(token, policy.prefill_training(torch.randn(2, 1, 383)))
    # Use an identical empty cache to compare output without intervening randomness.
    prefix = torch.randn(2, 2, 383)
    before, _ = policy.training_step(token, policy.prefill_training(prefix))
    rng = torch.get_rng_state().clone()
    learner.enter_routed_stage()
    after, _ = policy.training_step(token, policy.prefill_training(prefix))
    assert learner.pi is policy
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(before, after)
    trainable = {n for n, p in policy.named_parameters() if p.requires_grad}
    assert trainable and all(any(x in n for x in ('gate_up_proj', 'down_proj', 'router')) for n in trainable)
    assert {id(p) for g in learner.opt_pi.param_groups for p in g['params']} == {id(p) for p in policy.parameters() if p.requires_grad}
    assert not learner.opt_pi.state


def test_router_ignores_robot_state_and_history():
    model = SharedTransformerPolicy(
        383, 292, hist=8, kv_reuse=True, input_representation="heft_style",
        options=dict(num_fine_experts=4, top_k=2),
    ).eval()
    layer = model.net.layers[0]
    layer.capture_router_logits = True
    obs = torch.randn(2, 383)
    changed = torch.randn_like(obs)
    # Reference-frame root displacement, target angles, height and gravity.
    for start in range(99, 383, 71):
        for lo, hi in ((0, 3), (9, 38), (67, 71)):
            changed[:, start + lo:start + hi] = obs[:, start + lo:start + hi]
    assert layer.router.in_features == 144
    prior = torch.randn_like(obs)
    with torch.no_grad():
        model.begin_rollout()
        model.rollout_action(prior, None)
        action = model.rollout_action(obs, None)
        logits = layer.last_router_logits.clone()
        model.begin_rollout()
        model.rollout_action(-prior, None)
        changed_action = model.rollout_action(changed, None)
        assert torch.equal(logits, layer.last_router_logits)
        assert not torch.equal(action, changed_action)
        changed[:, 99] += 1
        model.rollout_action(changed, None)
        assert not torch.equal(logits, layer.last_router_logits)
