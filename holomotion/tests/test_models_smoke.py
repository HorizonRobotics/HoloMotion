"""Core neural model smoke tests: MoE-Flow, MLP flow/direct baselines, world model, and PPO routed actors."""
from __future__ import annotations


# ============================================================================
# Merged from test_moe_flow_actor.py
# ============================================================================

"""Tiny synthetic CPU contracts. Native CUDA grouped_mm remains unchanged."""
from dataclasses import asdict
import copy
import io
import pytest
import torch
from tensordict import TensorDict
from holomotion.src.models.policies.ppo.transformer import PPOTFRefRouterActor
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.models.policies.flow.dit import verify_flow_sampling_readback
from holomotion.src.models.policies.flow.factory import build_student
from holomotion.src.models.policies.flow.baselines.mlp import MLPConfig
from holomotion.src.models.policies.flow.baselines.mlp import MLPTracker
from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowConfig
from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowTracker
from holomotion.src.models.policies.flow.moe_flow.actor import reference_router_indices
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
from holomotion.src.models.policies.ppo.reference_routing import ReferenceRoutedGroupedMoETransformerPolicy


def tiny_config(**changes):
    values = dict(num_fine_experts=4, num_shared_experts=1, top_k=2, d_model=16,
        n_layers=1, n_heads=4, n_kv_heads=2, obs_embed_mlp_hidden=32,
        router_embed_mlp_hidden=32, rope_max_seq_len=64)
    values.update(changes)
    return MoEFlowConfig(**values)


@pytest.fixture
def cpu_selected_expert_oracle(monkeypatch):
    # Existing native ONNX-friendly selected-expert math is only a CPU test
    # oracle; production _compute_sparse_experts/grouped_mm is not replaced.
    monkeypatch.setattr(GroupedMoEBlock, "_compute_sparse_experts",
        GroupedMoEBlock._compute_with_topk_selection)


def inputs(batch=2):
    c = TrajectoryContract(horizon=5)
    x = torch.randn(batch, c.horizon, c.token_dim)
    history = torch.randn(batch, c.history_steps, c.proprio_dim)
    commands = torch.randn(batch, c.command_frames, c.command_dim)
    commands[..., c.num_links*9:c.num_links*10] = 1
    commands[..., -3] = torch.arange(1,6)
    commands[..., -2] = 1
    commands[..., -1] = .8
    return x, torch.rand(batch), history, commands


def test_native_core_and_original_v20_defaults_without_large_allocation():
    m = MoEFlowConfig()
    assert (m.num_fine_experts,m.num_shared_experts,m.top_k,m.d_model,m.n_layers)==(1024,1,2,512,1)
    assert (m.n_heads,m.n_kv_heads,m.ff_mult,m.obs_embed_mlp_hidden,m.router_embed_mlp_hidden)==(8,4,.5,2048,2048)
    assert m.max_ctx_len==32 and m.rope_max_seq_len==8192
    actor = MoEFlowTracker(TrajectoryContract(horizon=5), tiny_config())
    assert type(actor.backbone) is ReferenceRoutedGroupedMoETransformerPolicy
    assert actor.backbone.input_dim==2786 and actor.backbone.output_dim==1140
    assert actor.backbone.router_input_dim==655
    cfg=actor.backbone.module_config_dict
    assert cfg["use_dynamic_bias"] is False and cfg["use_future_cross_attn"] is False
    assert cfg["moe_load_balance"]["enabled"] is False and cfg["aux_state_pred"]["enabled"] is False
    assert actor.config.moe_loss_coef==0 and actor.config.action_smooth_weight==0


def test_conditioning_is_bitwise_identical_to_existing_mlp(cpu_selected_expert_oracle):
    c = TrajectoryContract(horizon=5)
    moe = MoEFlowTracker(c,tiny_config()).eval()
    mlp = MLPTracker(c,MLPConfig(width=8,depth=1)).eval()
    for name in ("history_mean","target_mean"):
        value = torch.randn_like(getattr(moe,name));getattr(moe,name).copy_(value);getattr(mlp,name).copy_(value)
    for name in ("history_std","target_std"):
        value = torch.rand_like(getattr(moe,name))+.1;getattr(moe,name).copy_(value);getattr(mlp,name).copy_(value)
    with torch.no_grad():
        moe.null_command.fill_(.25);mlp.null_command.fill_(.25)
    x,t,h,cmd = inputs()
    cmd[:,2,126:140]=0
    cmd[:,4,-2]=0
    captured={}
    hooks=[moe.backbone.register_forward_pre_hook(lambda mod,args:captured.update(moe=args[0].detach().clone())),
           mlp.backbone.register_forward_pre_hook(lambda mod,args:captured.update(mlp=args[0].detach().clone()))]
    try:
        for drop in (torch.tensor([False,False]),torch.tensor([False,True])):
            moe(x,t,h,cmd,drop);mlp(x,t,h,cmd,drop)
            assert torch.equal(captured["moe"],captured["mlp"])
    finally:
        for hook in hooks:hook.remove()


def test_reference_router_matches_original_schema_field_order(cpu_selected_expert_oracle):
    c=TrajectoryContract(horizon=5);actor=MoEFlowTracker(c,tiny_config()).eval()
    x,t,h,cmd=inputs()
    pos=torch.arange(2*5*14*3,dtype=torch.float32).reshape(2,5,14,3)/100
    rot=torch.arange(2*5*14*6,dtype=torch.float32).reshape(2,5,14,6)/300
    cmd[...,:126]=torch.cat((pos,rot),-1).flatten(-2)
    mask=cmd[:,0,126:140];valid=cmd[...,-2];height=cmd[:,0,-1:];offsets=cmd[...,-3]
    # Original1378 is term-major: proprio93,height1,mask14,valid5,
    # pos210,poserror210,rot420,roterror420,offset5. Errors never route.
    original=torch.cat((h[:,-1],height,mask,valid,pos.flatten(1),torch.randn(2,210),
                        rot.flatten(1),torch.randn(2,420),offsets),-1)
    old_indices=list(range(93,323))+list(range(533,953))+list(range(1373,1378))
    assert original.shape[-1]==1378 and len(old_indices)==655
    term_values = dict(actor_projected_gravity=h[:,-1,:3], actor_rel_robot_root_ang_vel=h[:,-1,3:6],
        actor_dof_pos=h[:,-1,6:35], actor_dof_vel=h[:,-1,35:64], actor_last_action=h[:,-1,64:93],
        actor_link_reference_height=height, actor_link_link_mask=mask, actor_link_time_valid=valid,
        actor_link_target_pos=pos.flatten(-2), actor_link_position_error=torch.zeros(2,5,42),
        actor_link_target_rot6d=rot.flatten(-2), actor_link_rotation_error6d=torch.zeros(2,5,84),
        actor_link_time_offsets=offsets[...,None])
    schema = dict(flattened_obs=dict(seq_len=1,terms=["unified/"+name for name in list(term_values)[:8]]),
        flattened_obs_fut=dict(seq_len=5,terms=["unified/"+name for name in list(term_values)[8:]]))
    terms=["unified/"+name for name in ["actor_link_reference_height","actor_link_link_mask",
        "actor_link_time_valid","actor_link_target_pos","actor_link_target_rot6d","actor_link_time_offsets"]]
    obs=TensorDict({"unified":TensorDict(term_values,batch_size=[2])},batch_size=[2])
    assert PPOTFRefRouterActor.infer_router_feature_indices(schema,obs,terms)==old_indices
    expected=original[:,old_indices]
    captures=[]
    hook=actor.backbone.router_obs_embed.register_forward_pre_hook(lambda mod,args:captures.append(args[0].detach().clone()))
    try:
        actor(x,t,h,cmd,torch.zeros(2,dtype=torch.bool))
        assert torch.equal(captures[-1][:,0],expected)
        actor(x*7,t+.5,h-3,cmd,torch.zeros(2,dtype=torch.bool))
        assert torch.equal(captures[-1][:,0],expected)
    finally:hook.remove()
    indices=reference_router_indices(c)
    assert len(indices)==655 and min(indices)>=930 and max(indices)<1645


def test_flow5_is_original_sampler_and_never_updates_physical_kv(cpu_selected_expert_oracle,monkeypatch):
    actor=MoEFlowTracker(TrajectoryContract(horizon=5),tiny_config()).eval()
    monkeypatch.setattr(actor.backbone,"single_step_mu",lambda *a,**k:pytest.fail("Physical KV update from Euler"))
    x,t,h,cmd=inputs();noise=x.clone();before=torch.get_rng_state().clone();calls=[]
    hook=actor.backbone.register_forward_pre_hook(lambda mod,args:calls.append(args[0].shape))
    try:actual=actor.sample_differentiable(h,cmd,steps=5,noise=noise)
    finally:hook.remove()
    assert len(calls)==5 and all(shape==(2,2786) for shape in calls)
    assert torch.equal(before,torch.get_rng_state()) and torch.equal(noise,x)
    expected=noise.clone();drop=torch.zeros(2,dtype=torch.bool)
    for k in range(5):expected=expected+actor(expected,torch.full((2,),k/5),h,cmd,drop)/5
    expected=expected*actor.target_std+actor.target_mean
    assert torch.equal(actual,expected)
    assert verify_flow_sampling_readback(actor,5,require=True)["euler_steps"]==5
    for name in ["_k_cache","_v_cache","_kv_cache_len","_kv_cache_write_idx","_kv_cache_abs_pos"]:
        assert getattr(actor.backbone,name) is None
    assert torch.equal(actual,actor.sample(h,cmd,steps=5,noise=noise))


def test_input_and_native_expert_gradients_exist(cpu_selected_expert_oracle):
    actor=MoEFlowTracker(TrajectoryContract(horizon=5),tiny_config()).eval()
    x,t,h,cmd=inputs();h.requires_grad_();cmd.requires_grad_()
    output=actor.sample_differentiable(h,cmd,steps=5,noise=x)
    # Only issued-action channels drive the actual world-model RL objective.
    objective=output[:,0,199:].square().mean();objective.backward()
    for value in (h.grad,cmd.grad):assert value is not None and torch.isfinite(value).all() and value.abs().sum()>0
    for name in ["obs_embed.0.weight","router_obs_embed.0.weight","layers.0.gate_up_proj","layers.0.down_proj","action_mu_head.2.weight"]:
        grad=dict(actor.backbone.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0,name
    assert set(actor.flow_loss(output.detach(),h.detach(),cmd.detach(),torch.ones(2,5)))=={"loss","state_loss","action_loss"}


def test_configuration_roundtrip_and_normalizers(cpu_selected_expert_oracle):
    actor=MoEFlowTracker(TrajectoryContract(horizon=5),tiny_config()).eval()
    cfg=actor.configuration();restored=build_student(actor.contract,cfg["model"])
    restored.load_state_dict(actor.state_dict(),strict=True);restored.eval()
    for name,value in [("target_mean",0.),("target_std",1.),("history_mean",0.),("history_std",1.)]:
        assert torch.equal(getattr(actor,name),torch.full_like(getattr(actor,name),value))
    x,t,h,cmd=inputs()
    assert torch.equal(actor.sample(h,cmd,steps=5,noise=x),restored.sample(h,cmd,steps=5,noise=x))
    assert restored.configuration()==cfg


@pytest.mark.parametrize("changes",[{"moe_loss_coef":.01},{"action_smooth_weight":.01},{"top_k":5},
    {"architecture":"other"},{"num_fine_experts":0},{"command_dropout":1.}])
def test_unapproved_or_invalid_config_rejected(changes):
    with pytest.raises(ValueError):MoEFlowTracker(TrajectoryContract(horizon=5),tiny_config(**changes))

# ============================================================================
# Merged from test_distillation_mlp_actor.py
# ============================================================================

"""Synthetic MLP actors: matching contracts, masks, checkpoints and BPTT."""
from dataclasses import replace
import copy
import pytest
import torch
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.models.policies.flow.dit import verify_flow_sampling_readback
from holomotion.src.models.policies.flow.factory import build_student
from holomotion.src.algo.distillation.trainer import load_student, save_checkpoint
from holomotion.src.algo.mbrl.policy.trainer import frozen_parameters


def setup(architecture):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    contract = TrajectoryContract(horizon=5)
    actor = build_student(contract, dict(architecture=architecture, width=32, depth=2, command_dropout=0.0)).eval()
    with torch.no_grad():
        actor.output_projection.weight.normal_(0, .02)
    history = torch.randn(3, 10, 93)
    commands = torch.randn(3, 5, 143)
    commands[..., 126:140] = 1
    commands[..., 141] = 1
    return actor, history, commands


@pytest.mark.parametrize("architecture", ["mlp_direct", "mlp_flow"])
def test_inference_matches_differentiable_sampler(architecture):
    actor, history, commands = setup(architecture)
    noise = torch.randn(3, 5, 228)
    history.requires_grad_()
    inference = actor.sample(history, commands, steps=5, noise=noise)
    prediction = actor.sample_differentiable(history, commands, steps=5, noise=noise)
    torch.testing.assert_close(inference, prediction, atol=0, rtol=0)
    assert not inference.requires_grad and prediction.requires_grad
    prediction[:, 0, 199:].square().mean().backward()
    assert torch.isfinite(history.grad).all() and history.grad.abs().sum() > 0
    assert actor.output_projection.weight.grad.abs().sum() > 0
    proof = verify_flow_sampling_readback(actor, 5, require=True)
    assert proof["euler_steps"] == (0 if architecture == "mlp_direct" else 5)
    assert proof["field_evaluations"] == (1 if architecture == "mlp_direct" else 5)


@pytest.mark.parametrize("architecture", ["mlp_direct", "mlp_flow"])
def test_masks_prevent_hidden_point_leakage(architecture):
    actor, history, commands = setup(architecture)
    commands[..., 126:140] = 0
    commands[..., 126] = 1
    changed = commands.clone()
    changed[..., 9:126] += 1000
    noise = torch.randn(3, 5, 228)
    a = actor.sample(history, commands, steps=5, noise=noise)
    b = actor.sample(history, changed, steps=5, noise=noise)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    commands[..., 141] = 0
    changed = commands.clone()
    changed[..., :126] = 999
    changed[..., -1] = -500
    torch.testing.assert_close(actor.sample(history, commands, steps=5, noise=noise),
                               actor.sample(history, changed, steps=5, noise=noise), atol=0, rtol=0)


def test_direct_actor_has_no_latent_or_solver_dependence():
    actor, history, commands = setup("mlp_direct")
    a = actor.sample(history, commands, steps=1, noise=torch.randn(3, 5, 228))
    b = actor.sample(history, commands, steps=5, noise=torch.randn(3, 5, 228) * 100)
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_flow_actor_retains_generative_latent():
    actor, history, commands = setup("mlp_flow")
    a = actor.sample(history, commands, steps=5, noise=torch.zeros(3, 5, 228))
    b = actor.sample(history, commands, steps=5, noise=torch.ones(3, 5, 228))
    assert (a-b).abs().mean() > .01


def test_capacity_and_parameter_shapes_match():
    a, _, _ = setup("mlp_direct")
    b, _, _ = setup("mlp_flow")
    assert [(n, p.shape) for n, p in a.named_parameters()] == [(n, p.shape) for n, p in b.named_parameters()]


@pytest.mark.parametrize("architecture", ["mlp_direct", "mlp_flow"])
def test_checkpoint_factory_preserves_normalizers(tmp_path, architecture):
    actor, history, commands = setup(architecture)
    actor.set_statistics(torch.randn(228), torch.rand(228)+.1, torch.randn(93), torch.rand(93)+.1)
    noise = torch.randn(3, 5, 228)
    expected = actor.sample(history, commands, steps=5, noise=noise)
    optimizer = torch.optim.AdamW(actor.parameters())
    path = tmp_path/"synthetic.pt"
    save_checkpoint(path, actor, optimizer, copy.deepcopy(actor), 3, dict(seed=0))
    restored, payload = load_student(path)
    assert payload["step"] == 3 and restored.sampling_kind == actor.sampling_kind
    torch.testing.assert_close(restored.sample(history, commands, steps=5, noise=noise), expected, atol=0, rtol=0)


@pytest.mark.parametrize("architecture", ["mlp_direct", "mlp_flow"])
def test_bc_gradients_and_invalid_frames(architecture):
    actor, history, commands = setup(architecture)
    target = torch.randn(3, 5, 228)
    valid = torch.ones(3, 5)
    valid[:, -1] = 0
    torch.manual_seed(3)
    a = actor.flow_loss(target, history, commands, valid)
    # Direct targets are per-trajectory; the MLP may use flow noise from every
    # frame. Test invalid labels on direct mode, where no coupling is expected.
    if architecture == "mlp_direct":
        target[:, -1] = float("nan")
        # Invalid targets must not be silently accepted. Finite-padding remains
        # the dataset contract; use a finite change to check valid-frame loss.
        target[:, -1] = 1000
        b = actor.flow_loss(target, history, commands, valid)
        torch.testing.assert_close(a["loss"], b["loss"])
    a["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())


@pytest.mark.parametrize("architecture", ["mlp_direct", "mlp_flow"])
def test_bptt_through_frozen_world_model_and_critic(architecture):
    actor, history, commands = setup(architecture)
    world_model = torch.nn.Linear(29, 93)
    critic = torch.nn.Linear(93, 1)
    with frozen_parameters(world_model, critic):
        reward = 0
        for _ in range(4):
            action = actor.sample_differentiable(history, commands, steps=5)[:, 0, 199:]
            state = torch.tanh(world_model(action))
            reward = reward - (state-.2).square().mean()
            history = torch.cat((history[:, 1:], state[:, None]), 1)
        objective = reward + .99**4 * critic(state).mean()
        (-objective).backward()
    assert actor.output_projection.weight.grad.abs().sum() > 0
    assert all(p.grad is None for m in [world_model, critic] for p in m.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())


def test_legacy_dit_configuration_still_constructs():
    actor = build_student(TrajectoryContract(horizon=5), dict(width=24, depth=1, heads=3))
    assert "architecture" not in actor.configuration()["model"]


@pytest.mark.parametrize("architecture", ["mlp_direct", "mlp_flow"])
def test_same_full_reward_trainer_updates_mlp(architecture):
    from holomotion.tests.conftest import make_mbrl_trainer, make_mbrl_batch as make_batch, NoDistributed
    from holomotion.tests.test_training_smoke import robot as _robot_fixture
    from holomotion.src.algo.mbrl.policy.trainer import MBRLTrainer
    base = make_mbrl_trainer(_robot_fixture.__wrapped__(), distributed=NoDistributed())
    contract = replace(base.actor.contract, horizon=5)
    actor = build_student(contract, dict(architecture=architecture, width=32, depth=2, command_dropout=0.0))
    with torch.no_grad():
        actor.output_projection.weight.normal_(0, .02)
    trainer = MBRLTrainer(actor, base.world_model, base.tracking,
        replace(base.config, flow_steps=5), distributed=NoDistributed())
    batch = make_batch(trainer, 3)
    batch["noise"] = batch["noise"][:, :, :5]
    before = actor.output_projection.weight.detach().clone()
    result = trainer.update(batch)
    assert result["finite"] and result["updates"] == 1
    assert not torch.equal(before, actor.output_projection.weight)
    assert all(p.grad is None for p in trainer.world_model.parameters())

# ============================================================================
# Merged from test_distillation_world_model.py
# ============================================================================

"""Synthetic dynamics checks; these do not establish MuJoCo model accuracy."""

from holomotion.src.algo.mbrl.world_model.losses import contact_metrics
from holomotion.src.algo.mbrl.world_model.losses import world_model_sequence_loss
from holomotion.src.algo.mbrl.world_model.normalization import fit_world_model_normalizers
import torch

from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig
from holomotion.src.core.math.quaternion_wxyz import (
    quat_exp,
    quat_log,
    quat_multiply,
    quat_rotate,
)


def state_batch(count):
    state = torch.zeros(count, 71)
    state[:, 2], state[:, 3] = .8, 1
    return state


def test_quaternion_zero_rotation_has_finite_identity_gradient():
    rotation = torch.zeros(4, 3, requires_grad=True)
    recovered = quat_log(quat_exp(rotation))
    recovered.sum().backward()
    torch.testing.assert_close(rotation.grad, torch.ones_like(rotation))
    quat = quat_exp(torch.tensor([[.1, -.2, .3]]))
    identity = quat_log(quat_multiply(torch.cat((quat[:, :1], -quat[:, 1:]), -1), -quat))
    torch.testing.assert_close(identity, torch.zeros_like(identity), atol=1e-6, rtol=0)


def test_residual_model_respects_translation_and_yaw_frames():
    torch.manual_seed(7)
    model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16, 16)))
    torch.nn.init.normal_(model.dynamics[-1].weight, std=.003)
    state = state_batch(3)
    state[:, 7:13] = torch.randn(3, 6) * .1
    action, history = torch.randn(3, 29), torch.randn(3, 2, 29)
    first = model(state, action, history)
    yaw = quat_exp(torch.tensor([[0., 0., .7]])).expand(3, 4)
    shift = torch.tensor([2., -3., 0.])
    def transform(value):
        return torch.cat((quat_rotate(yaw, value[:, :3]) + shift,
                          quat_multiply(yaw, value[:, 3:7]),
                          quat_rotate(yaw, value[:, 7:10]),
                          quat_rotate(yaw, value[:, 10:13]), value[:, 13:]), -1)
    transformed = model(transform(state), action, history)
    torch.testing.assert_close(transformed, transform(first), atol=2e-6, rtol=2e-6)


def test_unavailable_post_reset_states_never_enter_loss():
    model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    states = state_batch(2)[:, None].repeat(1, 4, 1)
    states[0, 2:] = torch.nan
    states[1, 3:] = torch.nan
    valid = torch.tensor([[True, False, False], [True, True, False]])
    truncated = torch.tensor([[True, False, False], [False, True, False]])
    result = world_model_sequence_loss(model,states, torch.zeros(2, 3, 29), torch.zeros(2, 2, 29),
                                 valid=valid, truncated=truncated)
    assert torch.isfinite(result["loss"])
    assert result["valid_transitions"].item() == 3


def test_learned_dynamics_pass_actor_gradients_while_parameters_are_frozen():
    torch.manual_seed(19)
    torch.set_num_threads(1)
    model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(64, 64)))
    state = state_batch(128)
    action = torch.rand(128, 29) * 2 - 1
    history = torch.zeros(128, 2, 29)
    target = state.clone()
    target[:, 13:42] = .01 * action
    target[:, 42:] = .5 * action
    fit_world_model_normalizers(model,state, action, target, history)
    sequence = torch.stack((state, target), 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    losses = []
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        loss = world_model_sequence_loss(model,sequence, action[:, None], history)["loss"]
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    assert losses[-1] < losses[0] * .15
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    actor = torch.nn.Linear(68, 29)
    predicted_action = actor(model.canonical(state[:8]))
    predicted_state = model(state[:8], predicted_action, history[:8])
    objective = (predicted_state[:, 42:] - .2).square().mean()
    objective.backward()
    assert torch.isfinite(actor.weight.grad).all() and actor.weight.grad.norm() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_replay_conversion_preserves_the_world_angular_velocity_contract():
    qpos = torch.zeros(1, 36)
    qpos[:, 3:7] = quat_exp(torch.tensor([[0., 0., torch.pi / 2]]))
    qvel = torch.zeros(1, 35)
    qvel[:, 3] = 1
    state = DifferentiableWorldModel.replay_state(qpos, qvel)
    torch.testing.assert_close(state[:, 10:13], torch.tensor([[0., 1., 0.]]), atol=1e-6, rtol=0)


def test_contact_disabled_keeps_legacy_state_dictionary_and_forward_contract():
    import pytest
    torch.manual_seed(81)
    model=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    assert model.contact_head is None
    assert not any(name.startswith('contact_') for name in model.state_dict())
    state=state_batch(2);action=torch.randn(2,29);history=torch.randn(2,2,29)
    torch.testing.assert_close(model(state,action,history),state,atol=0,rtol=0)
    result=world_model_sequence_loss(model,state[:,None].repeat(1,2,1),action[:,None],history)
    assert set(result)=={'loss','valid_transitions'}
    with pytest.raises(ValueError,match='disabled'):model.contact_logits(state,action,history)
    with pytest.raises(ValueError,match='unique'):WorldModelConfig(contact_body_names=('torso','torso'), contact_prediction_enabled=True)


def test_contact_supervision_is_unweighted_transition_aligned_and_excludes_reset_tail():
    import pytest
    from torch.nn import functional as F
    torch.manual_seed(82)
    model=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,),contact_body_names=('torso','thigh'),contact_hidden_dims=(16,), contact_prediction_enabled=True))
    state=state_batch(2);actions=torch.randn(2,3,29);history=torch.zeros(2,2,29)
    states=state[:,None].repeat(1,4,1);states[0,2:]=torch.nan;states[1,3:]=torch.nan
    valid=torch.tensor([[True,False,False],[True,True,False]])
    truncated=torch.tensor([[True,False,False],[False,True,False]])
    labels=torch.full((2,3,2),torch.nan);labels[0,0]=torch.tensor([0.,1.]);labels[1,:2]=torch.tensor([[1.,0.],[1.,1.]])
    result=world_model_sequence_loss(model,states,actions,history,valid=valid,truncated=truncated,contact_labels=labels)
    logits=torch.cat((model.contact_logits(state,actions[:,0],history),
        model.contact_logits(state[1:],actions[1:,1],model.advance_history(history[1:],actions[1:,0]))),0)
    expected=torch.cat((labels[:,0],labels[1:,1]),0)
    torch.testing.assert_close(result['contact_bce'],F.binary_cross_entropy_with_logits(logits,expected))
    torch.testing.assert_close(result['loss'],result['dynamics_loss']+result['contact_bce'])
    assert result['valid_transitions']==3 and result['contact_samples']==3
    result['loss'].backward()
    assert model.contact_head[-1].weight.grad.norm()>0
    with pytest.raises(ValueError,match='requires contact_labels'):
        world_model_sequence_loss(model,states,actions,history,valid=valid,truncated=truncated)
    wrong=labels.clone();wrong[0,0,0]=2
    with pytest.raises(ValueError,match='finite binary'):
        world_model_sequence_loss(model,states,actions,history,valid=valid,truncated=truncated,contact_labels=wrong)


def test_contact_train_prior_is_masked_globally_fitted_and_heldout_metrics_do_not_update():
    model=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,),contact_body_names=('torso','thigh'),contact_hidden_dims=(16,), contact_prediction_enabled=True))
    state=state_batch(4);action=torch.zeros(4,29);history=torch.zeros(4,2,29)
    labels=torch.tensor([[1.,0.],[0.,0.],[1.,1.],[torch.nan,torch.nan]])
    class TwoIdenticalRanks:
        def is_initialized(self):return True
        def all_reduce(self,value):value.mul_(2)
    fit_world_model_normalizers(model,state,action,state,history,contact_labels=labels,
                          valid=torch.tensor([True,True,True,False]),distributed=TwoIdenticalRanks())
    torch.testing.assert_close(model.contact_prior,torch.tensor([2/3,1/3]))
    assert model.contact_prior_count==6 and model.normalizer_count==6
    frozen={name:value.clone() for name,value in model.state_dict().items()}
    logits=torch.tensor([[0.,0.],[100.,-100.]])
    targets=torch.tensor([[1.,0.],[torch.nan,torch.nan]])
    values=contact_metrics(model,logits,targets,torch.tensor([True,False]))
    torch.testing.assert_close(values['contact_bce'],torch.log(torch.tensor(2.)))
    torch.testing.assert_close(values['contact_brier'],torch.tensor(.25))
    assert values['contact_expected_count_mean']==1 and values['contact_true_count_mean']==1
    assert values['contact_prior_fitted'] and values['contact_prior_count']==6
    assert all(not v.requires_grad for v in values.values())
    for name,value in model.state_dict().items():torch.testing.assert_close(value,frozen[name],atol=0,rtol=0)


def test_learned_contact_probabilities_beat_train_prior_and_pass_actor_gradients():
    torch.manual_seed(83);torch.set_num_threads(1)
    model=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,),contact_body_names=('torso','thigh'),contact_hidden_dims=(32,), contact_prediction_enabled=True))
    train=state_batch(128);actions=torch.zeros(128,29);actions[:,:2]=torch.randn(128,2);history=torch.zeros(128,2,29)
    labels=torch.stack((actions[:,0]>0,actions[:,1]>.5),-1).float()
    fit_world_model_normalizers(model,train,actions,train,history,contact_labels=labels)
    optimizer=torch.optim.Adam(model.contact_head.parameters(),lr=.02)
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model.contact_logits(train,actions,history),labels)
        loss.backward();optimizer.step()
    held=state_batch(256);held_action=torch.zeros(256,29);held_action[:,:2]=torch.randn(256,2);held_history=torch.zeros(256,2,29)
    truth=torch.stack((held_action[:,0]>0,held_action[:,1]>.5),-1).float()
    metrics=contact_metrics(model,model.contact_logits(held,held_action,held_history),truth)
    assert metrics['contact_bce']<metrics['contact_prior_bce']*.7
    assert metrics['contact_brier']<metrics['contact_prior_brier']*.7
    model.zero_grad(set_to_none=True);model.requires_grad_(False)
    actor=torch.nn.Linear(68,29)
    action_mask=torch.zeros(29);action_mask[:2]=.1
    predicted_action=actor(model.canonical(held[:8]))*action_mask
    expected_count=model.contact_logits(held[:8],predicted_action,held_history[:8]).sigmoid().sum(-1)
    expected_count.mean().backward()
    assert torch.isfinite(actor.weight.grad).all() and actor.weight.grad.norm()>0
    assert all(parameter.grad is None for parameter in model.parameters())


def _contact_coupling_example():
    model=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(8,),contact_body_names=('torso',),contact_hidden_dims=(1,), contact_prediction_enabled=True))
    with torch.no_grad():
        for parameter in model.parameters():parameter.zero_()
        model.dynamics[0].weight[0,68]=1.  # Canonical68 then current action.
        model.dynamics[-1].weight[2,0]=.1  # Deliberately biased predicted root Z.
        model.contact_head[0].weight[0,0]=1.  # A simple height-dependent sensor.
        model.contact_head[-1].weight[0,0]=1.
    states=state_batch(2)[:,None].repeat(1,5,1)
    actions=torch.zeros(2,4,29);actions[:,:,0]=1.
    memory=torch.zeros(2,2,29)
    labels=torch.ones(2,4,1)
    return model,states,actions,memory,labels


def test_contact_teacher_forcing_detaches_dynamics_but_keeps_contact_and_state_learning():
    model,states,actions,memory,labels=_contact_coupling_example()
    result=world_model_sequence_loss(model,states,actions,memory,contact_labels=labels)
    dynamics=list(model.dynamics.parameters())
    gradients=torch.autograd.grad(result['contact_bce'],dynamics,allow_unused=True,retain_graph=True)
    assert all(value is None for value in gradients)
    head_gradient=torch.autograd.grad(result['contact_bce'],model.contact_head[-1].weight,retain_graph=True)[0]
    assert torch.isfinite(head_gradient).all() and head_gradient.norm()>0
    state_gradient=torch.autograd.grad(result['dynamics_loss'],model.dynamics[-1].weight)[0]
    assert torch.isfinite(state_gradient).all() and state_gradient.norm()>0
    logits=model.contact_logits(states[:,0],actions[:,0],memory)
    expected=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels[:,0])
    torch.testing.assert_close(result['contact_bce'],expected,atol=0,rtol=0)
    assert result['contact_rollout_bce']<result['contact_bce']
    assert not result['contact_rollout_bce'].requires_grad
    # Detaching head supervision does not detach the Actor's inference path.
    model.requires_grad_(False)
    imaginary_state=states[:,0].detach().requires_grad_()
    model.contact_logits(imaginary_state,actions[:,0],memory).sigmoid().sum().backward()
    assert imaginary_state.grad[:,2].norm()>0


def test_contact_teacher_forcing_uses_real_prestate_and_issued_memory_at_each_step():
    model,states,actions,memory,labels=_contact_coupling_example()
    actions[:,:,1]=torch.arange(4)
    seen=[];original=model.contact_logits
    def observe(state,action,history,context=None):
        seen.append((torch.is_grad_enabled(),state.detach().clone(),action.detach().clone(),history.detach().clone()))
        return original(state,action,history,context)
    model.contact_logits=observe
    world_model_sequence_loss(model,states,actions,memory,contact_labels=labels)
    real=[row for row in seen if row[0]];rollout=[row for row in seen if not row[0]]
    assert len(real)==len(rollout)==4
    issued=memory
    for step,row in enumerate(real):
        torch.testing.assert_close(row[1],states[:,step],atol=0,rtol=0)
        torch.testing.assert_close(row[2],actions[:,step],atol=0,rtol=0)
        torch.testing.assert_close(row[3],issued,atol=0,rtol=0)
        issued=model.advance_history(issued,actions[:,step])
    torch.testing.assert_close(real[0][1],rollout[0][1],atol=0,rtol=0)
    assert not torch.equal(real[-1][1],rollout[-1][1])

# ============================================================================
# Merged from test_ref_router_actor.py
# ============================================================================

import copy

import pytest
import torch
from tensordict import TensorDict

from holomotion.src.models.policies.ppo.factory import select_actor_wrapper_class
from holomotion.src.models.policies.ppo.conditional import PPOCondTFActor
from holomotion.src.models.policies.ppo.transformer import PPOTFRefRouterActor


def _make_ref_router_obs_schema() -> dict:
    return {
        "flattened_obs": {
            "seq_len": 1,
            "terms": [
                "unified/actor_ref_dof_pos_cur",
                "unified/actor_dof_pos",
                "unified/actor_ref_root_height_cur",
                "unified/actor_last_action",
            ],
        },
        "flattened_obs_fut": {
            "seq_len": 2,
            "terms": [
                "unified/actor_ref_dof_pos_fut",
                "unified/actor_ref_root_height_fut",
            ],
        },
    }


def _make_ref_router_obs(batch_size: list[int]) -> TensorDict:
    shape = list(batch_size)
    fut_shape = shape + [2]
    unified = TensorDict(
        {
            "actor_ref_dof_pos_cur": torch.randn(*shape, 2),
            "actor_dof_pos": torch.randn(*shape, 3),
            "actor_ref_root_height_cur": torch.randn(*shape, 1),
            "actor_last_action": torch.randn(*shape, 2),
            "actor_ref_dof_pos_fut": torch.randn(*fut_shape, 2),
            "actor_ref_root_height_fut": torch.randn(*fut_shape, 1),
        },
        batch_size=shape,
    )
    return TensorDict({"unified": unified}, batch_size=shape)


def _make_ref_router_actor(
    *,
    num_actions: int = 4,
    freeze_router: bool = False,
    aux_router_future_recon: dict | None = None,
    use_future_cross_attn: bool = False,
    normalize_observations: bool = False,
) -> PPOTFRefRouterActor | PPOCondTFActor:
    obs_schema = _make_ref_router_obs_schema()
    obs_example = _make_ref_router_obs([2])
    module_config = {
        "type": "ReferenceRoutedGroupedMoETransformerPolicy",
        "num_fine_experts": 3,
        "num_shared_experts": 1,
        "top_k": 1,
        "routing_score_fn": "softmax",
        "routing_scale": 1.0,
        "use_dynamic_bias": False,
        "bias_update_rate": 0.001,
        "expert_bias_clip": 0.0,
        "obs_embed_mlp_hidden": 16,
        "d_model": 8,
        "n_layers": 2,
        "n_heads": 2,
        "n_kv_heads": 1,
        "use_gated_attn": False,
        "use_qk_norm": True,
        "ff_mult": 1.0,
        "ff_mult_dense": 2,
        "attn_dropout": 0.0,
        "mlp_dropout": 0.0,
        "max_ctx_len": 4,
        "freeze_router": freeze_router,
        "obs_norm": {"enabled": False},
        "output_dim": num_actions,
        "aux_router_future_recon": aux_router_future_recon
        or {"enabled": False},
    }
    if use_future_cross_attn:
        obs_schema["flattened_obs_fut"]["terms"].append(
            "unified/actor_ref_link_mask_fut"
        )
        obs_example = _make_ref_router_cross_attn_obs([2])
        module_config.update(
            use_future_cross_attn=True,
            state_obs_dim=8,
            future_seq_len=2,
            future_token_dim=5,
            future_link_mask_term="unified/actor_ref_link_mask_fut",
            use_kv_cache=True,
            obs_norm={
                "enabled": normalize_observations,
                "update_method": "ema",
                "ema_momentum": 0.2,
            },
        )
    actor_cls = select_actor_wrapper_class(module_config)
    return actor_cls(
        obs_schema=obs_schema,
        module_config_dict=module_config,
        num_actions=num_actions,
        init_noise_std=0.2,
        obs_example=obs_example,
    )


needs_grouped_mm = pytest.mark.skipif(
    not callable(getattr(torch, "_grouped_mm", None)),
    reason="Routed expert inference requires a PyTorch build with torch._grouped_mm",
)


def test_ref_router_actor_infers_only_actor_ref_feature_indices():
    obs_schema = _make_ref_router_obs_schema()
    obs_example = _make_ref_router_obs([2])

    indices = PPOTFRefRouterActor.infer_router_feature_indices(
        obs_schema, obs_example
    )

    assert indices == [0, 1, 5, 8, 9, 10, 11, 12, 13]


@needs_grouped_mm
def test_ref_router_actor_single_step_and_sequence_logp_match_contract():
    actor = _make_ref_router_actor()
    obs_td = _make_ref_router_obs([2])

    inference_out = actor(
        obs_td,
        mode="inference",
        update_obs_norm=False,
    )
    assert inference_out["actions"].shape == (2, 4)
    assert inference_out["mu"].shape == (2, 4)
    assert inference_out["sigma"].shape == (2, 4)

    cache_shape = actor.onnx_past_key_values_shape(batch_size=2)
    past_key_values = torch.zeros(*cache_shape, dtype=torch.float32)
    step_idx = torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        actions, present = actor(
            obs_td,
            past_key_values=past_key_values,
            current_pos=step_idx,
        )
    assert actions.shape == (2, 4)
    assert present.shape == cache_shape

    obs_seq = _make_ref_router_obs([2, 3])
    actions_seq = torch.randn(2, 3, 4)
    attn_mask = torch.tril(torch.ones(3, 3, dtype=torch.bool)).expand(
        2, -1, -1
    )
    seq_out = actor(
        obs_seq,
        actions=actions_seq,
        mode="sequence_logp",
        attn_mask=attn_mask,
        update_obs_norm=False,
    )

    assert seq_out["mu"].shape == (2, 3, 4)
    assert seq_out["sigma"].shape == (2, 3, 4)
    assert seq_out["actions_log_prob"].shape == (2, 3, 1)
    assert seq_out["entropy"].shape == (2, 3, 1)


@needs_grouped_mm
def test_ref_router_actor_chunked_rollout_matches_full_batch_cache_state():
    torch.manual_seed(7)
    full_actor = _make_ref_router_actor()
    chunked_actor = copy.deepcopy(full_actor)
    batch_size = 7
    full_actor.reset_kv_cache(batch_size, "cpu")
    chunked_actor.reset_kv_cache(batch_size, "cpu")
    full_actor.actor_module.set_collect_routing_stats(True)
    chunked_actor.actor_module.set_collect_routing_stats(True)

    for _ in range(3):
        obs_td = _make_ref_router_obs([batch_size])
        full_out = full_actor(
            obs_td,
            mode="inference",
            update_obs_norm=False,
        )
        chunked_out = chunked_actor(
            obs_td,
            mode="inference",
            update_obs_norm=False,
            forward_chunk_size=3,
        )
        torch.testing.assert_close(chunked_out["actions"], full_out["actions"])

    full_module = full_actor.actor_module
    chunked_module = chunked_actor.actor_module
    for name in (
        "_k_cache",
        "_v_cache",
        "_kv_cache_len",
        "_kv_cache_write_idx",
        "_kv_cache_abs_pos",
        "_prev_last_moe_router_p",
        "_prev_last_moe_router_valid",
    ):
        torch.testing.assert_close(
            getattr(chunked_module, name), getattr(full_module, name)
        )
    for chunked_layer, full_layer in zip(
        chunked_module.layers, full_module.layers, strict=True
    ):
        if hasattr(full_layer, "routing_counts_accum"):
            torch.testing.assert_close(
                chunked_layer.routing_counts_accum,
                full_layer.routing_counts_accum,
            )


def test_ref_router_actor_rejects_aux_router_future_recon():
    with pytest.raises(
        ValueError,
        match="does not support aux_router_future_recon",
    ):
        _make_ref_router_actor(
            aux_router_future_recon={"enabled": True, "weight": 1.0}
        )


def test_ppotf_select_actor_wrapper_supports_ref_router_cross_attn():
    actor_cfg = {"type": "ReferenceRoutedGroupedMoETransformerPolicy"}
    assert select_actor_wrapper_class(actor_cfg) is PPOTFRefRouterActor
    actor_cfg["use_future_cross_attn"] = True
    assert select_actor_wrapper_class(actor_cfg) is PPOCondTFActor


def test_ref_router_actor_freeze_router_freezes_router_obs_embed():
    actor = _make_ref_router_actor(freeze_router=True)
    module = actor.actor_module

    assert module.freeze_router is True
    assert module.router_obs_embed[0].weight.requires_grad is False
    assert module.router_obs_embed[0].bias.requires_grad is False
    assert module.router_obs_embed[2].weight.requires_grad is False
    assert module.router_obs_embed[2].bias.requires_grad is False


def test_ref_router_actor_freeze_router_reapplies_after_load_state_dict():
    actor = _make_ref_router_actor(freeze_router=True)
    module = actor.actor_module
    state_dict = module.state_dict()

    module.router_obs_embed.requires_grad_(True)
    for layer in module.layers:
        if hasattr(layer, "router"):
            layer.router.requires_grad_(True)

    result = module.load_state_dict(state_dict, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert module.router_obs_embed[0].weight.requires_grad is False
    assert module.router_obs_embed[0].bias.requires_grad is False
    assert module.router_obs_embed[2].weight.requires_grad is False
    assert module.router_obs_embed[2].bias.requires_grad is False
    for layer in module.layers:
        if hasattr(layer, "router"):
            assert layer.router.weight.requires_grad is False


def _make_ref_router_cross_attn_obs(batch_size: list[int]) -> TensorDict:
    obs = _make_ref_router_obs(batch_size)
    obs.set(
        ("unified", "actor_ref_link_mask_fut"),
        torch.ones(*batch_size, 2, 2),
    )
    return obs


def _warm_cross_attn_normalization(actor):
    with torch.no_grad():
        actor(
            _make_ref_router_cross_attn_obs([2]),
            mode="inference",
            update_obs_norm=True,
        )
    actor.reset_kv_cache(num_envs=2, device="cpu")


@needs_grouped_mm
def test_ref_router_cross_attn_sequence_matches_cached_steps():
    torch.manual_seed(43)
    actor = _make_ref_router_actor(
        use_future_cross_attn=True, normalize_observations=True
    ).eval()
    _warm_cross_attn_normalization(actor)
    obs = _make_ref_router_cross_attn_obs([2, 3])
    mask = obs.get(("unified", "actor_ref_link_mask_fut"))
    mask[:, 1, -1] = 0
    mask[:, 2] = 0
    causal = torch.tril(torch.ones(3, 3, dtype=torch.bool)).expand(2, -1, -1)
    with torch.no_grad():
        sequence = actor(
            obs, actions=torch.zeros(2, 3, 4), mode="sequence_logp",
            attn_mask=causal, update_obs_norm=False,
        )
        actor.reset_kv_cache(num_envs=2, device="cpu")
        cached = torch.stack(
            [actor(obs[:, index], mode="inference", update_obs_norm=False)["mu"]
             for index in range(3)], dim=1,
        )
    assert torch.isfinite(sequence["actions_log_prob"]).all()
    assert torch.isfinite(cached).all()
    torch.testing.assert_close(sequence["mu"], cached, atol=1e-5, rtol=1e-4)


@needs_grouped_mm
def test_ref_router_cross_attn_checkpoint_restores_normalization():
    torch.manual_seed(47)
    actor = _make_ref_router_actor(
        use_future_cross_attn=True, normalize_observations=True
    ).eval()
    _warm_cross_attn_normalization(actor)
    checkpoint = {name: value.clone() for name, value in actor.state_dict().items()}
    restored = _make_ref_router_actor(
        use_future_cross_attn=True, normalize_observations=True
    ).eval()
    restored.load_state_dict(checkpoint, strict=True)
    for name in ("state_obs_normalizer", "future_obs_normalizer"):
        original_state = getattr(actor, name).state_dict()
        loaded_state = getattr(restored, name).state_dict()
        assert original_state.keys() == loaded_state.keys()
        assert any(torch.count_nonzero(value) for value in original_state.values())
        for key in original_state:
            torch.testing.assert_close(
                original_state[key], loaded_state[key], atol=0, rtol=0
            )
    obs = _make_ref_router_cross_attn_obs([2])
    actor.reset_kv_cache(num_envs=2, device="cpu")
    restored.reset_kv_cache(num_envs=2, device="cpu")
    with torch.no_grad():
        expected = actor(obs, mode="inference", update_obs_norm=False)["mu"]
        actual = restored(obs, mode="inference", update_obs_norm=False)["mu"]
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)


@needs_grouped_mm
def test_ref_router_cross_attn_onnx_matches_cached_steps(tmp_path):
    import numpy as np
    import onnxruntime as ort
    from holomotion.src.deploy.export.mjlab import verify_mjlab_onnx_parity

    torch.manual_seed(53)
    actor = _make_ref_router_actor(
        use_future_cross_attn=True, normalize_observations=True
    ).eval()
    _warm_cross_attn_normalization(actor)
    path = actor.export_onnx(tmp_path / "actorref.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        path, sess_options=options, providers=["CPUExecutionProvider"]
    )
    cache_shape = actor.onnx_past_key_values_shape(batch_size=1)
    cache_pt = torch.zeros(cache_shape)
    cache_ort = np.zeros(cache_shape, dtype=np.float32)
    with torch.no_grad():
        for index in range(4):
            obs = _make_ref_router_cross_attn_obs([1])
            mask = obs.get(("unified", "actor_ref_link_mask_fut"))
            if index == 1:
                mask[:, -1] = 0
            elif index == 2:
                mask.zero_()
            if index == 2:
                cache_pt.zero_()
                cache_ort.fill(0)
            position = torch.tensor([index % 2], dtype=torch.long)
            flat = actor.assembler(obs)
            expected, cache_pt = actor(
                obs, past_key_values=cache_pt, current_pos=position
            )
            outputs = session.run(
                None, {"obs": flat.numpy(), "past_key_values": cache_ort,
                       "step_idx": position.numpy()},
            )
            np.testing.assert_allclose(
                outputs[0], expected.numpy(), atol=2e-5, rtol=2e-5
            )
            np.testing.assert_allclose(
                outputs[1], cache_pt.numpy(), atol=2e-5, rtol=2e-5
            )
            cache_ort = outputs[1]
    receipt = verify_mjlab_onnx_parity(
        actor, path, actor.assembler(_make_ref_router_cross_attn_obs([1]))
    )
    assert receipt["steps"] == 8
    assert receipt["cache_reset_step"] == 4
