"""End-to-end CPU training smoke tests for differentiable MBRL, native tracking, and optional MJLab learner."""
from __future__ import annotations


# ============================================================================
# Merged from test_distillation_mbrl.py
# ============================================================================

"""Synthetic weights only: FK parity, Actor gradients and short BPTT contracts."""
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.models.policies.flow.dit import DiTConfig
from holomotion.src.models.policies.flow.dit import JointStateActionDiT
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig
from holomotion.src.core.math.quaternion_wxyz import quat_exp
from holomotion.src.algo.mbrl.motion_tracking.tracking_task import DifferentiableTracking, TrackingReference, TorchMujocoFK
from holomotion.src.algo.mbrl.policy.trainer import MBRLConfig, MBRLTrainer, detached_gae


@pytest.fixture(scope='module')
def robot():
    mujoco = pytest.importorskip('mujoco')
    source = Path(__file__).resolve().parents[2] / 'assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0_simple_collision.xml'
    tree = ET.fromstring(source.read_text())
    # Body inertias/joint transforms are committed metadata. No mesh or policy
    # weights are needed to test exact FK and its derivatives.
    for parent in tree.iter():
        for child in list(parent):
            if child.tag in ('asset', 'geom'):
                parent.remove(child)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    # Deliberately reversed to check teacher order is mapped by names, not IDs.
    names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in reversed(joints))
    return mujoco, model, names


def state_batch(count=2):
    state = torch.zeros(count, 71)
    state[:, 2] = .8; state[:, 3] = 1
    return state


def tracking_and_reference(robot, count=2, frames=10):
    _, model, names = robot
    contract = TrajectoryContract(joint_names=names)
    tracking = DifferentiableTracking(model, contract, torch.zeros(29))
    state = state_batch(count)
    positions, orientations = tracking.fk(state)
    reference = TrackingReference(
        root_pos=state[:, None, :3].repeat(1, frames, 1),
        link_pos=positions[:, None, tracking.link_ids].repeat(1, frames, 1, 1),
        link_quat_wxyz=orientations[:, None, tracking.link_ids].repeat(1, frames, 1, 1),
        valid=torch.ones(count, frames, dtype=torch.bool), mask=torch.ones(count, 14))
    return contract, tracking, state, reference


def history_critic_features(tracking, state, reference, step=0):
    memory = state.new_zeros((state.shape[0], 2, 29))
    proprio, _ = tracking.actor_inputs(state, memory[:, -1], reference, step)
    history = proprio[:, None].repeat(1, 10, 1)
    return tracking.critic_features(state, reference, step,
        action_memory=memory, proprio_history=history)


def test_fk_matches_mujoco_and_finite_difference(robot):
    mujoco, model, names = robot
    fk = TorchMujocoFK(model, names).double()
    state = state_batch(1).double()
    state[:, :3] = torch.tensor([[.12, -.31, .83]])
    state[:, 3:7] = quat_exp(torch.tensor([[.13, -.09, .37]], dtype=torch.float64))
    state[:, 13:42] = torch.linspace(-.22, .24, 29, dtype=torch.float64)
    data = mujoco.MjData(model)
    data.qpos[:7] = state[0, :7].numpy()
    for index, name in enumerate(names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = state[0, 13 + index].item()
    mujoco.mj_forward(model, data)
    position, quat = fk(state)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in fk.body_names]
    np.testing.assert_allclose(position[0].detach(), data.xpos[ids], atol=3e-7, rtol=0)
    dots = (quat[0].detach().numpy() * data.xquat[ids]).sum(-1)
    np.testing.assert_allclose(np.abs(dots), 1., atol=3e-7, rtol=0)
    state.requires_grad_(True)
    weights = torch.linspace(.1, .9, len(ids) * 3, dtype=torch.float64).reshape(1, len(ids), 3)
    objective = (fk(state)[0] * weights).sum()
    gradient = torch.autograd.grad(objective, state)[0]
    index = 13 + names.index('left_knee_joint')
    plus, minus = state.detach().clone(), state.detach().clone()
    plus[0, index] += 1e-5; minus[0, index] -= 1e-5
    difference = ((fk(plus)[0] - fk(minus)[0]) * weights).sum() / 2e-5
    torch.testing.assert_close(gradient[0, index], difference, atol=2e-7, rtol=1e-5)
    assert gradient[0, index].abs() > 1e-4 and torch.isfinite(gradient).all()


@pytest.mark.parametrize('layout', ['joint', 'interleaved_asymmetric'])
def test_sampler_equivalence_and_actor_gradient(layout):
    torch.manual_seed(2); torch.set_num_threads(1)
    contract = TrajectoryContract()
    actor = JointStateActionDiT(contract, DiTConfig(width=24, depth=1, heads=3, token_layout=layout)).eval()
    # Zero-initialized output/gates hide gradients to upstream parameters.
    with torch.no_grad():
        for name, parameter in actor.named_parameters():
            if 'output_projection' in name or 'modulation' in name:
                parameter.normal_(0, .02)
    history = torch.randn(2, 10, 93, requires_grad=True)
    commands = torch.randn(2, 5, 143); commands[..., 126:140] = 1; commands[..., 141] = 1
    noise = torch.randn(2, 20, 228)
    inference = actor.sample(history, commands, noise=noise)
    sampled = actor.sample_differentiable(history, commands, noise=noise)
    torch.testing.assert_close(inference, sampled, atol=0, rtol=0)
    assert not inference.requires_grad and sampled.requires_grad
    sampled[:, 0, contract.state_dim:].square().mean().backward()
    assert history.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in actor.parameters())


def test_actor_has_no_world_xy_privilege_and_declares_coverage(robot):
    _, tracking, state, reference = tracking_and_reference(robot)
    initial = tracking.actor_inputs(state, torch.zeros(2, 29), reference)
    shifted = state.clone(); shifted[:, :2] += torch.tensor([3., -8.])
    translated = tracking.actor_inputs(shifted, torch.zeros(2, 29), reference)
    assert initial[0].shape == (2, 93) and initial[1].shape == (2, 5, 143)
    for left, right in zip(initial, translated):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    torch.testing.assert_close(initial[1][..., -3], torch.arange(1, 6).float().expand(2, 5))
    reward, survival, metrics = tracking.reward_and_survival(state, reference)
    assert (reward > 0).all() and (survival > .99).all()
    assert 'global_keybodylink_pos_tracking_l2_exp' in tracking.reward_coverage()['included']
    assert tracking.reward_coverage()['native_equivalence'] is False
    assert metrics['termination_features'].shape == (2, 3)
    pelvis = torch.nn.functional.one_hot(torch.full((2,), tracking.root_index), 14)
    _, commands = tracking.actor_inputs(state, torch.zeros(2, 29), replace(reference, mask=pelvis))
    assert torch.equal(commands[..., 126:140], pelvis[:, None].expand(-1, 5, -1))
    wrist = tracking.contract.link_names.index('left_wrist_yaw_link')
    wrist_only = torch.nn.functional.one_hot(torch.full((2,), wrist), 14)
    with pytest.raises(ValueError, match='Only pelvis-only and 3/5/14-link modes'):
        tracking.actor_inputs(state, torch.zeros(2, 29), replace(reference, mask=wrist_only))


@pytest.mark.parametrize('critic_enabled', [False, True])
def test_bptt_changes_actor_and_freezes_world_model(robot, critic_enabled):
    torch.manual_seed(6); torch.set_num_threads(1)
    contract, tracking, state, reference = tracking_and_reference(robot)
    reference = replace(reference, root_pos=reference.root_pos + .02, link_pos=reference.link_pos + .02)
    actor = JointStateActionDiT(contract, DiTConfig(width=24, depth=1, heads=3))
    with torch.no_grad():
        actor.output_projection.weight.normal_(0, .02)
    world_model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(32,)))
    torch.nn.init.normal_(world_model.dynamics[-1].weight, std=.003)
    trainer = MBRLTrainer(actor, world_model, tracking, MBRLConfig(
        critic_enabled=critic_enabled, critic_hidden_dims=(16,), bc_coef=0., anchor_coef=0.))
    before = {name: value.detach().clone() for name, value in actor.named_parameters()}
    wm_before = {name: value.detach().clone() for name, value in world_model.named_parameters()}
    batch = dict(initial_state=state, initial_history=torch.zeros(2, 2, 29),
                 proprio_history=torch.zeros(2, 10, 93), reference=reference,
                 noise=torch.randn(2, 4, 20, 228))
    result = trainer.update(batch)
    assert result['finite'] and result['actor_grad_norm'] > 0
    assert any(not torch.equal(before[name], value) for name, value in actor.named_parameters())
    assert all(torch.equal(wm_before[name], value) and value.grad is None for name, value in world_model.named_parameters())
    assert all(p.requires_grad for p in world_model.parameters())
    assert trainer.anchor_actor is None
    clone = MBRLTrainer(actor, world_model, tracking, trainer.config)
    clone.load_state_dict(trainer.state_dict())
    assert clone.updates == 1
    assert (clone.critic is not None) == critic_enabled


def test_gae_targets_detached_and_terminal_bootstrap():
    reward = torch.tensor([[1., 2.]], requires_grad=True)
    value = torch.tensor([[.5, .7, 3.]], requires_grad=True)
    target = detached_gae(reward, value, torch.tensor([[.9, .9]]), gae_lambda=1.)
    torch.testing.assert_close(target, torch.tensor([[5.23, 4.7]]))
    assert not target.requires_grad


def _distributed_sync_worker(rank, rendezvous):
    import torch.distributed as dist
    from holomotion.src.algo.mbrl.policy.trainer import synchronize_gradients
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=2)
    try:
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))
        for index, parameter in enumerate(model.parameters()):
            parameter.grad = None if rank == 0 and index == 1 else torch.full_like(parameter, float(rank + 1))
        class CountedDist:
            calls = 0
            is_available = staticmethod(dist.is_available)
            is_initialized = staticmethod(dist.is_initialized)
            get_world_size = staticmethod(dist.get_world_size)
            def all_reduce(self, value):
                self.calls += 1
                return dist.all_reduce(value)
        counted = CountedDist()
        synchronize_gradients(model, counted)
        assert counted.calls == 1
        for index, parameter in enumerate(model.parameters()):
            torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 1. if index == 1 else 1.5))
    finally:
        dist.destroy_process_group()


def test_two_process_gradient_average_includes_missing_rank_gradients(tmp_path):
    import torch.multiprocessing as mp
    if not torch.distributed.is_available():
        pytest.skip('torch.distributed unavailable')
    mp.spawn(_distributed_sync_worker, args=(str(tmp_path / 'gloo_init'),), nprocs=2, join=True)


def test_surrogate_covered_terms_match_native_reward_math(robot):
    from types import SimpleNamespace
    from holomotion.src.env.mjlab.components.rewards import tracking_reward_terms, weighted_reward
    contract, tracking, state, reference = tracking_and_reference(robot)
    state[:, 13:42] = torch.linspace(-.1, .1, 29)
    target_state = state.clone(); target_state[:, :3] += torch.tensor([.04, -.02, .01])
    target_state[:, 13:42] += .03
    target_state[:, 3:7] = quat_exp(torch.tensor([[.03, -.04, .06]])).expand(2, 4)
    actual_pos, actual_quat = tracking.fk(state)
    target_pos, target_quat = tracking.fk(target_state)
    extra = ('left_ankle_roll_link', 'right_ankle_roll_link')
    ids = tracking.fk.indices(extra)
    reference = replace(reference,
        root_pos=target_state[:, None, :3].repeat(1, 10, 1),
        link_pos=target_pos[:, None, tracking.link_ids].repeat(1, 10, 1, 1),
        link_quat_wxyz=target_quat[:, None, tracking.link_ids].repeat(1, 10, 1, 1),
        reward_link_names=extra,
        reward_link_pos=target_pos[:, None, ids].repeat(1, 10, 1, 1),
        reward_link_quat_wxyz=target_quat[:, None, ids].repeat(1, 10, 1, 1))
    reference = replace(reference, mask=None)  # Native parity has no control mask.
    specs = {name: {'weight': 1., 'params': {'std': .3, 'keybody_names': contract.link_names}}
             for name in ('global_keybodylink_pos_tracking_l2_exp', 'root_rel_keybodylink_pos_tracking_l2_exp',
                          'global_body_rotation_tracking_exp', 'root_rel_keybodylink_rot_tracking_l2_exp')}
    specs.update({name: {'weight': .7, 'params': {'std': .2}} for name in
                  ('root_pos_xy_tracking_exp', 'root_pos_rel_z_tracking_exp', 'anchor_height_tracking_exp')})
    specs['local_reward_point_body_pos_tracking_exp'] = {'weight': 1., 'params': dict(
        std=.1, reward_point_body=['torso_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link', *extra],
        reward_point_body_offset=[[0., 0., .5], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]],
        point_weights=[1., 1., 1., 1., 1.])}
    specs['action_rate_l2'] = {'weight': -.1, 'params': {}}
    tracking.reward_specs = specs
    def native(value, pos, quat):
        return SimpleNamespace(root_pos_w=value[:, :3], root_quat_wxyz=value[:, 3:7],
            root_lin_vel_w=value[:, 7:10], root_ang_vel_w=value[:, 10:13],
            joint_pos=value[:, 13:42], body_pos_w=pos, body_quat_wxyz=quat)
    action = torch.ones(2, 29) * .02; previous = torch.zeros_like(action)
    terms = tracking_reward_terms(native(state, actual_pos, actual_quat), native(target_state, target_pos, target_quat),
        body_names=tracking.fk.body_names, specs=specs, actions=action, previous_actions=previous,
        joint_limits=torch.zeros(29, 2), contact_force_history=torch.zeros(2, 1, 1, 3),
        undesired_contact_ids=torch.zeros(0, dtype=torch.long), terminated=torch.zeros(2, dtype=torch.bool))
    reward, _, metrics = tracking.reward_and_survival(state, reference, action=action, previous_action=previous)
    for name, value in terms.items():
        torch.testing.assert_close(metrics['reward/' + name], value, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(reward, weighted_reward(terms, specs, .02), atol=2e-6, rtol=2e-6)
    assert not tracking.reward_coverage(reference)['omitted']


def test_recorded_r2_g1_roll_actor_keeps_exact_pitch_reward_and_termination_names(robot):
    """Independent MuJoCo ground truth on real recorded R2 poses, no weights."""
    import json
    from types import SimpleNamespace
    from holomotion.src.env.mjlab.components.rewards import tracking_reward_terms, weighted_reward, gravity_projection_termination
    import os
    fixture_directory = os.environ.get('HOLOMOTION_SUPERMIMIC_NATIVE_TRACE_DIR')
    if not fixture_directory:
        pytest.skip('Set HOLOMOTION_SUPERMIMIC_NATIVE_TRACE_DIR for the recorded native G1 fixture')
    base = Path(fixture_directory).expanduser()
    receipt_path = base / 'rank_0000.json'
    trace_path = base / 'rank_0000_teacher_WholeBody-14_trace.npz'
    profile_path = base / 'rank_0000_physics.json'
    if not all(p.exists() for p in (receipt_path, trace_path, profile_path)):
        pytest.skip('Real R2 recorded pose-only fixture not present')
    receipt = json.loads(receipt_path.read_text())
    profile = json.loads(profile_path.read_text())['effective']
    mujoco, model, names = robot
    contract = TrajectoryContract(joint_names=names, link_names=receipt['contract']['link_names'])
    assert 'left_ankle_roll_link' in contract.link_names and 'left_ankle_pitch_link' not in contract.link_names
    # This legacy fixture stores poses only, not native velocity/contact targets.
    specs = {name: value for name, value in profile['rewards'].items() if name in DifferentiableTracking.native_core_rewards}
    specs['anchor_height_tracking_exp'] = {'weight': .5, 'params': {'std': .3, 'anchor_body_name': 'pelvis'}}
    specs['global_body_rotation_tracking_exp'] = {'weight': 1., 'params': {'std': .4, 'body_names': contract.link_names}}
    tracking = DifferentiableTracking(model, contract, torch.zeros(29), specs,
                                      termination_specs=profile['terminations'])
    extra = tracking.required_reference_link_names()
    assert set(extra) == {'left_ankle_pitch_link', 'right_ankle_pitch_link'}
    with np.load(trace_path, allow_pickle=False) as trace:
        start = int(receipt['warmup_steps']) + 2
        indices = [start, start + 1]
        states = state_batch(2)
        states[:, :3] = torch.from_numpy(trace['root_xyz'][indices, 0].copy())
        states[:, 3:7] = torch.from_numpy(trace['root_wxyz'][indices, 0].copy())
        reorder = [receipt['contract']['joint_names'].index(name) for name in names]
        states[:, 13:42] = torch.from_numpy(trace['joint_pos'][indices, 0][:, reorder].copy())
    data = mujoco.MjData(model)
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in tracking.fk.body_names]
    positions, quaternions = [], []
    for row in states:
        data.qpos[:7] = row[:7].numpy()
        for index, name in enumerate(names):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[jid]] = float(row[13+index])
        mujoco.mj_forward(model, data)
        positions.append(torch.from_numpy(data.xpos[body_ids].copy()).float())
        quaternions.append(torch.from_numpy(data.xquat[body_ids].copy()).float())
    actual_pos, target_pos = positions[0][None], positions[1][None]
    actual_quat, target_quat = quaternions[0][None], quaternions[1][None]
    state, target_state = states[:1], states[1:]
    ids = tracking.fk.indices(extra)
    reference = TrackingReference(target_state[:, None, :3].repeat(1, 10, 1),
        target_pos[:, None, tracking.link_ids].repeat(1, 10, 1, 1),
        target_quat[:, None, tracking.link_ids].repeat(1, 10, 1, 1))
    actor_before = tracking.actor_inputs(state, torch.zeros(1, 29), reference)
    with pytest.raises(ValueError, match='Incomplete differentiable core coverage'):
        tracking.assert_core_coverage(reference)
    reference = replace(reference, reward_link_names=extra,
        reward_link_pos=target_pos[:, None, ids].repeat(1, 10, 1, 1),
        reward_link_quat_wxyz=target_quat[:, None, ids].repeat(1, 10, 1, 1))
    coverage = tracking.assert_core_coverage(reference)
    assert coverage['coverage_verified'] and set(coverage['included']) == tracking.native_core_rewards
    assert 'left_ankle_pitch_link' in coverage['world_position_link_names']
    for before, after in zip(actor_before, tracking.actor_inputs(state, torch.zeros(1, 29), reference)):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    def native(value, pos, quat):
        return SimpleNamespace(root_pos_w=value[:, :3], root_quat_wxyz=value[:, 3:7],
            root_lin_vel_w=value[:, 7:10], root_ang_vel_w=value[:, 10:13], joint_pos=value[:, 13:42],
            body_pos_w=pos, body_quat_wxyz=quat)
    covered = {name: specs[name] for name in coverage['included'] if name != 'is_alive'}
    action = torch.zeros(1, 29)
    expected = tracking_reward_terms(native(state, actual_pos, actual_quat), native(target_state, target_pos, target_quat),
        body_names=tracking.fk.body_names, specs=covered, actions=action, previous_actions=action,
        joint_limits=torch.zeros(29, 2), contact_force_history=torch.zeros(1, 1, 1, 3),
        undesired_contact_ids=torch.zeros(0, dtype=torch.long), terminated=torch.zeros(1, dtype=torch.bool))
    reward, survival, metrics = tracking.reward_and_survival(state.requires_grad_(), reference, action=action, previous_action=action)
    for name, value in expected.items():
        torch.testing.assert_close(metrics['reward/'+name], value, atol=3e-6, rtol=3e-6)
    expected['is_alive'] = (metrics['termination_features'] <= 1).all(-1).to(state)
    torch.testing.assert_close(reward, weighted_reward(expected, specs, .02), atol=3e-6, rtol=3e-6)
    world_ids = tracking.fk.indices(tracking.world_position_link_names)
    torso = tracking.fk.indices(['torso_link'])[0]
    world_error = (target_pos[:, world_ids]-actual_pos[:, world_ids]).norm(dim=-1).amax(-1)
    expected_tilt = (tracking._tilt(actual_quat[:, torso])-tracking._tilt(target_quat[:, torso])).abs()/.8
    features = metrics['termination_features']
    torch.testing.assert_close(features[:,0], world_error/.5, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(features[:,1], expected_tilt, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(features[:,2], (actual_pos[:,torso,2]-target_pos[:,torso,2]).abs()/.25, atol=3e-6, rtol=3e-6)
    assert features.shape == (1, 4)
    reward.sum().backward()
    assert torch.isfinite(state.grad).all() and state.grad[:,13:42].norm() > 0
    tracking.reward_specs = {name: spec for name,spec in specs.items() if name != 'global_keybodylink_pos_tracking_l2_exp'}
    with pytest.raises(ValueError, match='inactive_required_core_terms'):
        tracking.assert_core_coverage(reference)


@pytest.mark.parametrize('change', [dict(critic_epochs=0), dict(critic_minibatches=0),
                                    dict(critic_epochs=1.5), dict(critic_minibatches=True)])
def test_critic_fit_schedule_rejects_invalid_configuration(change):
    with pytest.raises(ValueError, match='positive integers'):
        MBRLConfig(**change)


def test_validation_probe_can_be_disabled_explicitly():
    assert MBRLConfig(validation_every=0).validation_every == 0


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_validation_probe_requires_nonnegative_integer(value):
    with pytest.raises(ValueError, match="nonnegative integer"):
        MBRLConfig(validation_every=value)


def test_critic_fits_frozen_targets_for_twenty_steps(robot):
    torch.manual_seed(103); torch.set_num_threads(1)
    contract, tracking, _, _ = tracking_and_reference(robot)
    actor = JointStateActionDiT(contract, DiTConfig(width=24, depth=1, heads=3))
    wm = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    trainer = MBRLTrainer(actor, wm, tracking,
        MBRLConfig(critic_hidden_dims=(16,), critic_lr=.01))
    features = torch.zeros(16, 4, tracking.critic_feature_dim, requires_grad=True)  # Constant-value fit isolates the schedule.
    target = torch.full((16, 4), .3, requires_grad=True)
    original_target = target.detach().clone()
    calls = []
    original_step = trainer.critic_optimizer.step
    def counted_step(*args, **kwargs):
        calls.append(1)
        return original_step(*args, **kwargs)
    trainer.critic_optimizer.step = counted_step
    metrics = trainer._fit_critic(features, target)
    assert len(calls) == metrics['critic_fit_steps'] == 20
    assert metrics['critic_fit_after_mse'] < metrics['critic_fit_before_mse'] * .3
    assert features.grad is None and target.grad is None
    torch.testing.assert_close(target.detach(), original_target, atol=0, rtol=0)
    assert all(p.grad is None for p in actor.parameters())
    assert all(p.grad is None for p in wm.parameters())


def test_fixed_heldout_probe_reuses_noise_and_does_not_train(robot):
    torch.manual_seed(121); torch.set_num_threads(1)
    contract, tracking, state, reference = tracking_and_reference(robot)
    actor = JointStateActionDiT(contract, DiTConfig(width=24, depth=1, heads=3))
    wm = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    trainer = MBRLTrainer(actor, wm, tracking, MBRLConfig(critic_hidden_dims=(16,)))
    batch = dict(initial_state=state, initial_history=torch.zeros(2, 2, 29),
                 proprio_history=torch.zeros(2, 10, 93), reference=reference)
    rng_before = torch.get_rng_state().clone()
    trainer.set_validation_batch(batch)
    torch.testing.assert_close(torch.get_rng_state(), rng_before, atol=0, rtol=0)
    first = trainer._evaluate_validation()
    second = trainer._evaluate_validation()
    assert first == second and first['heldout_fixed_initial_state_and_noise']
    assert not trainer.critic_optimizer.state and not trainer.actor_optimizer.state
    assert all(p.grad is None for module in [actor, wm, trainer.critic] for p in module.parameters())
    pinned = trainer.validation_batch['initial_state'].clone()
    batch['initial_state'].add_(.1)
    torch.testing.assert_close(trainer.validation_batch['initial_state'], pinned, atol=0, rtol=0)
    assert tracking.reward_upper_bound() == pytest.approx(.06)


def masked_tracking_reference(robot, count=3, *, mask_anchor_terminations=False):
    _, model, names = robot
    links = tuple(name.replace('ankle_pitch_link', 'ankle_roll_link') for name in TrajectoryContract().link_names)
    contract = TrajectoryContract(joint_names=names, link_names=links)
    specs = {name: {'weight': 1., 'params': {'std': .3, 'keybody_names': links}} for name in
        ('global_keybodylink_pos_tracking_l2_exp', 'root_rel_keybodylink_rot_tracking_l2_exp', 'global_body_rotation_tracking_exp')}
    specs.update({name: {'weight': 1., 'params': {'std': .3}} for name in
        ('root_pos_xy_tracking_exp','root_pos_rel_z_tracking_exp','anchor_height_tracking_exp')})
    specs['local_reward_point_body_pos_tracking_exp'] = {'weight': 1., 'params': dict(std=.1,
        reward_point_body=['torso_link','left_wrist_yaw_link','right_wrist_yaw_link','left_ankle_roll_link','right_ankle_roll_link'],
        reward_point_body_offset=[[0.,0.,.5],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]],point_weights=[2.,1.,3.,2.,4.])}
    specs['action_rate_l2'] = {'weight': -.1, 'params': {}}
    specs['is_alive'] = {'weight': 1., 'params': {}}
    terms = {'global_keybodylink_pos_far': {'params': {'keybody_names': links,'threshold': .5}},
        'ref_gravity_projection_far': {'params': {'threshold': .8}},'anchor_ref_z_far': {'params': {'threshold': .25}}}
    tracking = DifferentiableTracking(model,contract,torch.zeros(29),specs,termination_specs=terms,
                                     mask_anchor_terminations=mask_anchor_terminations)
    state = state_batch(1)
    positions, quaternions = tracking.fk(state)
    mode_names = ['pelvis','left_wrist_yaw_link','right_wrist_yaw_link']
    if count == 5:mode_names += ['left_ankle_roll_link','right_ankle_roll_link']
    if count == 14:mode_names = list(links)
    mask = torch.tensor([[float(name in mode_names) for name in links]])
    reference = TrackingReference(state[:,None,:3].repeat(1,10,1),
        positions[:,None,tracking.link_ids].repeat(1,10,1,1),
        quaternions[:,None,tracking.link_ids].repeat(1,10,1,1),mask=mask)
    return tracking,state,reference


@pytest.mark.parametrize('count',[3,5])
def test_inactive_point_pose_error_cannot_change_masked_reward_or_world_termination(robot,count):
    tracking,state,reference = masked_tracking_reference(robot,count)
    action = torch.zeros(1,29)
    reward,survival,metrics = tracking.reward_and_survival(state,reference,action=action,previous_action=action)
    corrupt_pos,corrupt_quat = reference.link_pos.clone(),reference.link_quat_wxyz.clone()
    inactive = reference.mask[0] == 0
    # Native torso height/tilt safety is deliberately retained by default.
    inactive[tracking.contract.link_names.index('torso_link')] = False
    corrupt_pos[:,:,inactive] += 1e5
    corrupt_quat[:,:,inactive] = quat_exp(torch.tensor([1.,.8,-.7]))
    corrupt = replace(reference,link_pos=corrupt_pos,link_quat_wxyz=corrupt_quat)
    got_reward,got_survival,got = tracking.reward_and_survival(state,corrupt,action=action,previous_action=action)
    torch.testing.assert_close(got_reward,reward,atol=0,rtol=0)
    torch.testing.assert_close(got_survival,survival,atol=0,rtol=0)
    for name in metrics:torch.testing.assert_close(got[name],metrics[name],atol=0,rtol=0)
    torch.testing.assert_close(history_critic_features(tracking, state,corrupt),history_critic_features(tracking, state,reference),atol=0,rtol=0)
    active = tracking.contract.link_names.index('right_wrist_yaw_link')
    corrupt_pos = reference.link_pos.clone();corrupt_pos[:,:,active,0] += .51
    _,failed_survival,failed = tracking.reward_and_survival(state,replace(reference,link_pos=corrupt_pos),action=action,previous_action=action)
    assert failed['termination_features'][0,0] > 1
    assert failed['reward/is_alive'][0] == 0 and metrics['reward/is_alive'][0] == 1
    # Imagined soft survival uses height/tilt; native world-point failure is separate.
    torch.testing.assert_close(failed_survival, survival, atol=0, rtol=0)
    expected = torch.exp(torch.tensor(-.51**2/(count*.3**2)))
    torch.testing.assert_close(failed['reward/global_keybodylink_pos_tracking_l2_exp'][0],expected,atol=2e-6,rtol=2e-6)


def test_masked_local5_renormalizes_weights_and_empty_intersection_is_zero(robot):
    tracking,state,reference = masked_tracking_reference(robot,3)
    index = tracking.contract.link_names.index('right_wrist_yaw_link')
    pos = reference.link_pos.clone();pos[:,:,index,0] += .12
    action = torch.zeros(1,29)
    _,_,metrics = tracking.reward_and_survival(state,replace(reference,link_pos=pos),action=action,previous_action=action)
    expected = torch.exp(torch.tensor(-(.12**2*3/(1+3))/.1**2))
    torch.testing.assert_close(metrics['reward/local_reward_point_body_pos_tracking_exp'][0],expected,atol=2e-6,rtol=2e-6)
    mask = torch.tensor([[float(name in ('pelvis','left_hip_roll_link','right_hip_roll_link')) for name in tracking.contract.link_names]])
    _,_,empty = tracking.reward_and_survival(state,replace(reference,mask=mask),action=action,previous_action=action)
    assert empty['reward/local_reward_point_body_pos_tracking_exp'].item() == 0
    assert torch.isfinite(empty['termination_features']).all()


def test_all14_control_mask_matches_unmasked_reward_and_termination(robot):
    tracking,state,reference = masked_tracking_reference(robot,14)
    pos = reference.link_pos.clone();pos[:,:,1,0] += .1
    reference = replace(reference,link_pos=pos)
    action = torch.ones(1,29)*.1
    masked = tracking.reward_and_survival(state,reference,action=action,previous_action=torch.zeros_like(action))
    unmasked = tracking.reward_and_survival(state,replace(reference,mask=None),action=action,previous_action=torch.zeros_like(action))
    for a,b in zip(masked[:2],unmasked[:2]):torch.testing.assert_close(a,b,atol=0,rtol=0)
    for name in masked[2]:torch.testing.assert_close(masked[2][name],unmasked[2][name],atol=0,rtol=0)
    assert tracking.assert_core_coverage(reference)['coverage_verified']


def test_anchor_termination_mask_is_explicit_and_default_preserves_native_safety(robot):
    tracking,state,reference = masked_tracking_reference(robot,3)
    torso = tracking.contract.link_names.index('torso_link')
    pos = reference.link_pos.clone();pos[:,:,torso,2] += .3
    quat = reference.link_quat_wxyz.clone();quat[:,:,torso] = quat_exp(torch.tensor([torch.pi/2,0.,0.]))
    reference = replace(reference,link_pos=pos,link_quat_wxyz=quat)
    default = tracking.termination_features(state,reference)
    assert default[0,0] == 0 and default[0,1] > 1 and default[0,2] > 1
    masked_tracking,_,_ = masked_tracking_reference(robot,3,mask_anchor_terminations=True)
    masked = masked_tracking.termination_features(state,reference)
    assert masked[0,0] == 0 and masked[0,1] == 0 and masked[0,2] == 0


def test_mask_gate_refuses_pitch_roll_aliases(robot):
    tracking,state,reference = masked_tracking_reference(robot,14)
    tracking.world_position_link_names = tuple(name.replace('ankle_roll_link','ankle_pitch_link') for name in tracking.world_position_link_names)
    with pytest.raises(ValueError,match='unbound'):
        tracking.assert_core_coverage(reference)


def test_inactive_torso_tracking_is_masked_while_native_anchor_safety_remains(robot):
    tracking,state,reference = masked_tracking_reference(robot,3)
    tracking.reward_specs['anchor_height_tracking_exp']['params']['anchor_body_name'] = 'torso_link'
    action = torch.ones(1,29)*.1
    before_reward,before_survival,before = tracking.reward_and_survival(state,reference,action=action,previous_action=torch.zeros_like(action))
    torso = tracking.contract.link_names.index('torso_link')
    pos = reference.link_pos.clone();pos[:,:,torso,2] += .3
    quat = reference.link_quat_wxyz.clone();quat[:,:,torso] = quat_exp(torch.tensor([torch.pi/2,0.,0.]))
    _,after_survival,after = tracking.reward_and_survival(state,replace(reference,link_pos=pos,link_quat_wxyz=quat),
        action=action,previous_action=torch.zeros_like(action))
    for name in ('global_body_rotation_tracking_exp','anchor_height_tracking_exp','root_pos_xy_tracking_exp',
                 'root_pos_rel_z_tracking_exp','global_keybodylink_pos_tracking_l2_exp',
                 'root_rel_keybodylink_rot_tracking_l2_exp','local_reward_point_body_pos_tracking_exp','action_rate_l2'):
        torch.testing.assert_close(before['reward/'+name],after['reward/'+name],atol=0,rtol=0)
    assert before['reward/anchor_height_tracking_exp'].item() == after['reward/anchor_height_tracking_exp'].item() == 0
    assert after_survival < before_survival  # Preserved native torso safety, not a tracking reward.
    assert after['termination_features'][0,1] > 1 and after['termination_features'][0,2] > 1
    assert after['reward/is_alive'] < before['reward/is_alive']


def test_critic_distinguishes_current_orientation_alias_on_real_g1(robot):
    tracking,state,reference = masked_tracking_reference(robot,3)
    changed = state.clone()
    changed[:,13+tracking.contract.joint_names.index('right_wrist_yaw_joint')] += 1.
    pos,quat = tracking.fk(changed)
    torch.testing.assert_close(pos[:,tracking.link_ids],reference.link_pos[:,0],atol=0,rtol=0)
    target = reference.link_quat_wxyz.clone();target[:,0] = quat[:,tracking.link_ids]
    other = replace(reference,link_quat_wxyz=target)
    before,after = history_critic_features(tracking, state,reference),history_critic_features(tracking, state,other)
    assert before.shape == (1,1939)
    torch.testing.assert_close(before[:,:128],after[:,:128],atol=0,rtol=0)
    assert not torch.equal(before[:,128:212],after[:,128:212])
    # Current-only reference orientation never changes the Actor's future commands.
    for a,b in zip(tracking.actor_inputs(state,torch.zeros(1,29),reference),
                   tracking.actor_inputs(state,torch.zeros(1,29),other)):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    spec = tracking.critic_feature_spec()
    assert spec['feature_dim'] == 1939 and spec['version'] == 4
    assert sum(block['size'] for block in spec['blocks']) == 1939


def test_critic_future_goal_uses_exact_actor_commands_and_time_validity(robot):
    tracking,state,reference = masked_tracking_reference(robot,3)
    index = tracking.contract.link_names.index('right_wrist_yaw_link')
    pos = reference.link_pos.clone();pos[:,3,index,0] += .2
    quat = reference.link_quat_wxyz.clone();quat[:,3,index] = quat_exp(torch.tensor([.2,.3,.4]))
    changed = replace(reference,link_pos=pos,link_quat_wxyz=quat)
    before,after = history_critic_features(tracking, state,reference),history_critic_features(tracking, state,changed)
    torch.testing.assert_close(before[:,:212],after[:,:212],atol=0,rtol=0)
    assert not torch.equal(before[:,212:],after[:,212:])
    commands = tracking.actor_inputs(state,torch.zeros(1,29),changed)[1]
    torch.testing.assert_close(after[:,212:927],commands.flatten(-2),atol=0,rtol=0)
    torch.testing.assert_close(commands[0,:,-3],torch.arange(1,6).float(),atol=0,rtol=0)
    valid = torch.ones(1,10,dtype=torch.bool);valid[:,3] = False
    a = history_critic_features(tracking, state,replace(reference,valid=valid))
    b = history_critic_features(tracking, state,replace(changed,valid=valid))
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert not torch.equal(before,a)  # Validity itself remains explicit.
    # The terminal Critic at step H=4 uses future frames 5..9, all present in F=10.
    assert history_critic_features(tracking, state,reference,step=4).shape == (1,1939)


def test_new_critic_goal_blocks_keep_inactive_points_hidden(robot):
    tracking,state,reference = masked_tracking_reference(robot,3)
    index = tracking.contract.link_names.index('left_knee_link')
    assert reference.mask[0,index] == 0
    pos = reference.link_pos.clone();pos[:,:,index] += 10000.
    quat = reference.link_quat_wxyz.clone();quat[:,:,index] = quat_exp(torch.tensor([1.,1.,1.]))
    changed = replace(reference,link_pos=pos,link_quat_wxyz=quat)
    torch.testing.assert_close(history_critic_features(tracking, state,reference),history_critic_features(tracking, state,changed),atol=0,rtol=0)


def test_legacy_critic_checkpoint_requires_explicit_schema_compatibility(robot):
    from copy import copy
    from holomotion.src.models.critics.tracking import TrackingCritic
    tracking,state,reference = masked_tracking_reference(robot,3)
    actor = JointStateActionDiT(tracking.contract,DiTConfig(width=24,depth=1,heads=3))
    wm = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    trainer = MBRLTrainer(actor,wm,tracking,MBRLConfig(critic_hidden_dims=(16,)))
    saved = trainer.state_dict()
    clone = MBRLTrainer(actor,wm,tracking,trainer.config)
    clone.load_state_dict(saved)
    legacy = copy(saved);legacy.pop('critic_feature_spec')
    legacy['critic'] = TrackingCritic(feature_dim=128,hidden_dims=(16,)).state_dict()
    with pytest.raises(ValueError,match='saved input dimension 128, expected 1939'):
        clone.load_state_dict(legacy)
    legacy['critic_feature_spec'] = {'version':1,'feature_dim':128}
    with pytest.raises(ValueError,match='Incompatible Critic feature schema'):
        clone.load_state_dict(legacy)


def test_critic_history_schema_requires_both_memories_and_keeps_input_gradients(robot):
    tracking,state,reference = masked_tracking_reference(robot,3)
    memory = torch.zeros(1,2,29,requires_grad=True)
    proprio,_ = tracking.actor_inputs(state,memory[:,-1],reference)
    history = proprio[:,None].repeat(1,10,1).detach().requires_grad_()
    features = tracking.critic_features(state,reference,action_memory=memory,proprio_history=history)
    assert features.shape == (1,1939)
    torch.testing.assert_close(features[:,927:1857],history.flatten(-2),atol=0,rtol=0)
    torch.testing.assert_close(features[:,1857:1915],memory.flatten(-2),atol=0,rtol=0)
    altered_history = history.detach().clone();altered_history[:,0,0] += .5
    altered_memory = memory.detach().clone();altered_memory[:,0,0] += .5
    changed = tracking.critic_features(state,reference,action_memory=altered_memory,proprio_history=altered_history)
    torch.testing.assert_close(features[:,:927],changed[:,:927],atol=0,rtol=0)
    assert not torch.equal(features[:,927:1857],changed[:,927:1857])
    assert not torch.equal(features[:,1857:1915],changed[:,1857:1915])
    g_history,g_memory = torch.autograd.grad(features.sum(),(history,memory))
    torch.testing.assert_close(g_history,torch.ones_like(history),atol=0,rtol=0)
    torch.testing.assert_close(g_memory,torch.ones_like(memory),atol=0,rtol=0)
    with pytest.raises(TypeError,match='action_memory'):
        tracking.critic_features(state,reference)
    with pytest.raises(ValueError,match='issued-action memory'):
        tracking.critic_features(state,reference,action_memory=None,proprio_history=history)
    with pytest.raises(ValueError,match='Actor proprio history'):
        tracking.critic_features(state,reference,action_memory=memory,proprio_history=history[:,:9])
    spec = tracking.critic_feature_spec()
    assert spec['version'] == 4 and spec['actor_history_shape'] == [10,93] and spec['action_memory_shape'] == [2,29]


def test_training_and_validation_critic_histories_include_terminal_state(robot):
    torch.manual_seed(214);torch.set_num_threads(1)
    tracking,state,reference = masked_tracking_reference(robot,3)
    actor = JointStateActionDiT(tracking.contract,DiTConfig(width=24,depth=1,heads=3))
    with torch.no_grad():actor.output_projection.weight.normal_(0,.01)
    wm = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    torch.nn.init.normal_(wm.dynamics[-1].weight,std=.003)
    trainer = MBRLTrainer(actor,wm,tracking,MBRLConfig(critic_hidden_dims=(16,)))
    batch = dict(initial_state=state,initial_history=torch.zeros(1,2,29),
                 proprio_history=torch.zeros(1,10,93),reference=reference,noise=torch.randn(1,4,20,228))
    trainer.set_validation_batch(batch)
    seen=[]
    original=tracking.critic_features
    def checked(value,ref,step=0,*,action_memory,proprio_history):
        expected,_=tracking.actor_inputs(value,action_memory[:,-1],ref,step)
        torch.testing.assert_close(proprio_history[:,-1],expected,atol=0,rtol=0)
        seen.append(dict(step=step,grad=torch.is_grad_enabled(),state=value.detach().clone(),
                         history=proprio_history.detach().clone(),memory=action_memory.detach().clone()))
        return original(value,ref,step,action_memory=action_memory,proprio_history=proprio_history)
    tracking.critic_features=checked
    result=trainer.update(batch)
    assert result['finite'] and result['critic_fit_steps']==20
    for grad in [True,False]:
        records=[r for r in seen if r['grad']==grad]
        assert [r['step'] for r in records]==[0,1,2,3,4]
        torch.testing.assert_close(records[-1]['history'][:,:-1],records[-2]['history'][:,1:],atol=0,rtol=0)
        assert not torch.equal(records[-1]['state'],records[-2]['state'])
        assert not torch.equal(records[-1]['history'][:,-1],records[-2]['history'][:,-1])


def test_schema2_927_critic_checkpoint_is_rejected(robot):
    from holomotion.src.models.critics.tracking import TrackingCritic
    tracking,_,_=masked_tracking_reference(robot,3)
    actor=JointStateActionDiT(tracking.contract,DiTConfig(width=24,depth=1,heads=3))
    wm=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    trainer=MBRLTrainer(actor,wm,tracking,MBRLConfig(critic_hidden_dims=(16,)))
    saved=trainer.state_dict();saved['critic']=TrackingCritic(927,(16,)).state_dict()
    saved['critic_feature_spec']={'version':2,'feature_dim':927}
    with pytest.raises(ValueError,match='saved input dimension 927, expected 1939'):
        trainer.load_state_dict(saved)


@pytest.mark.parametrize('count',[3,5])
def test_critic_schema4_keeps_uncommanded_current_and_future_native_safety(robot,count):
    tracking,state,reference=masked_tracking_reference(robot,count)
    torso=tracking.contract.link_names.index('torso_link')
    assert reference.mask[0,torso] == 0
    baseline=history_critic_features(tracking,state,reference)
    for frame in (0,1,5):
        pos=reference.link_pos.clone();pos[:,frame,torso,2]+=.3
        quat=reference.link_quat_wxyz.clone()
        if frame > 0:quat[:,frame,torso]=quat_exp(torch.tensor([torch.pi/2,0.,0.]))
        changed=replace(reference,link_pos=pos,link_quat_wxyz=quat)
        features=history_critic_features(tracking,state,changed)
        # Preserve the complete schema3 prefix: these safety goals were hidden.
        torch.testing.assert_close(features[:,:1915],baseline[:,:1915],atol=2e-7,rtol=0)
        for a,b in zip(tracking.actor_inputs(state,torch.zeros(1,29),reference),
                       tracking.actor_inputs(state,torch.zeros(1,29),changed)):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        safety=features[:,1921:].reshape(1,6,3)
        expected_z=reference.link_pos[:,frame,torso,2]+.3
        torch.testing.assert_close(safety[:,frame,0],expected_z,atol=0,rtol=0)
        torch.testing.assert_close(safety[:,frame,1],torch.full((1,),1. if frame==0 else 0.),atol=2e-7,rtol=0)
        assert safety[0,frame,2] == 1
        assert tracking.termination_features(state,changed,frame)[0,2] > 1
        assert not torch.equal(features[:,1921:],baseline[:,1921:])
    spec=tracking.critic_feature_spec()
    assert spec['version']==4 and spec['feature_dim']==1939
    assert spec['blocks'][-2:]==[
        dict(name='actual_robot_root_rotation_rot6d_xz',offset=1915,size=6),
        dict(name='native_safety_reference_current_and_future',offset=1921,size=18)]
    assert spec['native_safety_reference_frames']==[0,1,2,3,4,5]


def test_critic_schema4_safety_validity_and_optional_anchor_mask(robot):
    tracking,state,reference=masked_tracking_reference(robot,3,mask_anchor_terminations=True)
    features=history_critic_features(tracking,state,reference)
    torch.testing.assert_close(features[:,1921:],torch.zeros(1,18),atol=0,rtol=0)
    tracking.mask_anchor_terminations=False
    valid=torch.ones(1,10,dtype=torch.bool);valid[:,[0,2,5]]=False
    reference=replace(reference,valid=valid)
    result=history_critic_features(tracking,state,reference)[:,1921:].reshape(1,6,3)
    assert torch.equal(result[0,:,2].bool(),valid[0,:6])
    torch.testing.assert_close(result[0,[0,2,5]],torch.zeros(3,3),atol=0,rtol=0)
    # Terminal V uses current s_H and future s_H+1..H+5 safety targets.
    end=history_critic_features(tracking,state,reference,step=4)[:,1921:].reshape(1,6,3)
    assert torch.equal(end[0,:,2].bool(),valid[0,4:10])


def test_critic_schema4_root_orientation_resolves_fk_consistent_future_goal_alias(robot):
    tracking,state,reference=masked_tracking_reference(robot,3)
    other=state.clone();other[:,3:7]=torch.tensor([[0.,0.,0.,1.]])
    refs=[]
    for value,direction in ((state,1.),(other,-1.)):
        sequence=value[:,None].repeat(1,10,1)
        sequence[:,:,0]+=.125+direction*torch.arange(10)*.03125
        poses,quats=tracking.fk(sequence.flatten(0,1))
        refs.append(replace(reference,root_pos=sequence[:,:,:3],
            link_pos=poses[:,tracking.link_ids].reshape(1,10,14,3),
            link_quat_wxyz=quats[:,tracking.link_ids].reshape(1,10,14,4)))
    fa,fb=[history_critic_features(tracking,s,r) for s,r in zip((state,other),refs)]
    # Both references are FK-consistent G1 trajectories, including frame zero.
    torch.testing.assert_close(fa[:,:1915],fb[:,:1915],atol=3e-7,rtol=0)
    torch.testing.assert_close(fa[:,1921:],fb[:,1921:],atol=3e-7,rtol=0)
    assert (fa[:,1915:1921]-fb[:,1915:1921]).abs().max() == 2
    zero=torch.zeros(1,29)
    rewards=[tracking.reward_and_survival(s,r,step=1,action=zero,previous_action=zero)[0]
             for s,r in zip((state,other),refs)]
    assert not torch.allclose(*rewards,atol=1e-5,rtol=0)
    # The new root descriptor does not depend on the quaternion's sign.
    negative=state.clone();negative[:,3:7]*=-1
    torch.testing.assert_close(history_critic_features(tracking,negative,refs[0])[:,1915:1921],
                               fa[:,1915:1921],atol=0,rtol=0)


def test_schema3_1915_critic_checkpoint_is_rejected(robot):
    from holomotion.src.models.critics.tracking import TrackingCritic
    tracking,_,_=masked_tracking_reference(robot,3)
    actor=JointStateActionDiT(tracking.contract,DiTConfig(width=24,depth=1,heads=3))
    wm=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(16,)))
    trainer=MBRLTrainer(actor,wm,tracking,MBRLConfig(critic_hidden_dims=(16,)))
    saved=trainer.state_dict();saved['critic']=TrackingCritic(1915,(16,)).state_dict()
    saved['critic_feature_spec']={'version':3,'feature_dim':1915}
    with pytest.raises(ValueError,match='saved input dimension 1915, expected 1939'):
        trainer.load_state_dict(saved)


@pytest.mark.parametrize("flat_dr", [False, True])
@pytest.mark.parametrize("pelvis_only", [False, True])
def test_sparse_prior_mbrl_recomputation_preserves_update(robot, monkeypatch, flat_dr, pelvis_only):
    from copy import deepcopy

    from holomotion.src.models.policies.flow.moe_flow.sparse import SparseFlowConfig
    from holomotion.src.models.policies.flow.moe_flow.sparse import SparseMoEFlowTracker
    from holomotion.src.models.layers.moe_layers import GroupedMoEBlock

    monkeypatch.setattr(GroupedMoEBlock, "_compute_sparse_experts",
                        GroupedMoEBlock._compute_with_topk_selection)
    torch.set_num_threads(1)
    torch.manual_seed(13)
    contract, tracking, state, reference = tracking_and_reference(robot, frames=54)
    contract = replace(contract, horizon=5)
    actor = SparseMoEFlowTracker(contract, SparseFlowConfig(
        num_fine_experts=4, d_model=16, n_heads=4, n_kv_heads=2,
        obs_embed_mlp_hidden=32, router_embed_mlp_hidden=32, rope_max_seq_len=64,
        encoder_token_dim=16, encoder_hidden_widths=(32, 32, 32),
        encoder_head_widths=(32, 16, 8), encoder_num_heads=4, encoder_num_layers=6,
        encoder_ff_size=64, command_dropout=0.0))
    actor.posterior.requires_grad_(False)
    actor.reuse_flow_router_encoding = True
    recompute = deepcopy(actor)
    recompute.prior.checkpoint_activations = True
    world = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(32,)))
    if flat_dr:
        from holomotion.tests.conftest import make_flat_dr_world_model
        world = make_flat_dr_world_model()
    torch.nn.init.normal_(world.dynamics[-1].weight, std=.003)
    cfg = MBRLConfig(horizon=4, flow_steps=5, critic_enabled=False)
    ordinary = MBRLTrainer(actor, world, tracking, cfg)
    checkpointed = MBRLTrainer(recompute, deepcopy(world), tracking, cfg)
    reference = replace(reference, link_pos=reference.link_pos + .02)
    if pelvis_only:
        # Mixed batches are used when Pelvis-1 has nonzero sampling mass.
        reference.mask[1].zero_()
        reference.mask[1, tracking.root_index] = 1.
    batch = dict(initial_state=state, initial_history=torch.zeros(2, 2, 29),
                 proprio_history=torch.zeros(2, 10, 93), reference=reference,
                 noise=torch.randn(2, 4, 5, 228),
                 sparse_goal_targets=torch.tensor([[1, 2, 3, 4, 5], [10, 20, 30, 40, 50]]),
                 sparse_goal_length=torch.full((2,), 54),
                 sparse_goal_gap=torch.tensor([1, 10]),
                 sparse_goal_visible=torch.tensor([[True] * 5, [False, False, False, False, True]]))
    if flat_dr:
        context = torch.zeros(2, 4, 122)
        context[..., 33:91] = 1
        context[..., 1:30] = .005
        batch["contexts"] = context
    initial_prior = {name: param.detach().clone() for name, param in actor.prior.named_parameters()}
    old_result = ordinary.update(batch)
    new_result = checkpointed.update(batch)
    assert old_result["finite"] and new_result["finite"]
    assert any(not torch.equal(initial_prior[name], param) for name, param in actor.prior.named_parameters())
    for (name, uncheckpointed), checkpointed_param in zip(actor.named_parameters(), recompute.parameters()):
        torch.testing.assert_close(uncheckpointed, checkpointed_param, msg=name)
        if name.startswith("posterior."):
            assert checkpointed_param.grad is None

# ============================================================================
# Merged from test_mbrl_native.py
# ============================================================================

"""Synthetic-only regression tests; no real actor checkpoints or dataset IO."""

from holomotion.src.algo.mbrl.world_model.losses import world_model_sequence_loss
from holomotion.src.algo.mbrl.world_model.normalization import fit_world_model_normalizers
import math
import torch
from omegaconf import OmegaConf

from holomotion.src.algo.mbrl.collection.physics_profile import apply_fixed_physics_profile, fixed_physics_receipt
from holomotion.src.algo.mbrl.runner import GPUSequenceReplay, validate_world_model
from holomotion.tests.conftest import terminal_state71
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig


def configuration():
    return OmegaConf.create(dict(
        domain_rand=dict(action_delay=dict(enabled=True, min_delay=0, max_delay=2),
            randomize_mass=dict(mode="startup", params=dict(mass_range=[-1, 2])),
            push_by_setting_velocity=dict(mode="interval"),
            obs_noise=dict(actor_dof_pos=dict(n_min=-.2, n_max=.2))),
        terrain=dict(terrain_type="generator", random_spawn=True, dynamic_friction=.8),
        robot=dict(motion=dict(sampling_strategy="source_adaptive", failure_replay=dict(enabled=True))),
        link_observation=dict(proprio_noise=dict(dof_pos=dict(n_min=-.2, n_max=.2)), command_noise=dict(enabled=True)),
        obs=dict(obs_groups=dict(unified=dict(enable_corruption=True))),
        env=dict(config=dict(num_envs=16, simulation=dict(sim_freq=200),
            tracking_extensions=dict(command_noise=dict(enabled=True)),
            robot=dict(motion=dict(sampling_strategy="source_adaptive", failure_replay=dict(enabled=True)))))))


def test_fixed_profile_is_inplace_and_no_native_event_survives():
    cfg = configuration()
    receipt = apply_fixed_physics_profile(cfg)
    assert receipt["profile"] == "supermimic_fixed_plane_g1_v1"
    assert cfg.domain_rand == cfg.env.config.domain_rand
    assert cfg.terrain == cfg.env.config.terrain
    assert "randomize_mass" not in cfg.domain_rand
    assert "push_by_setting_velocity" not in cfg.domain_rand
    assert cfg.domain_rand.action_delay.max_delay == 0
    assert cfg.terrain.terrain_type == "plane"
    assert not cfg.obs.obs_groups.unified.enable_corruption
    assert not cfg.env.config.tracking_extensions.command_noise.enabled
    assert not cfg.robot.motion.failure_replay.enabled
    assert cfg.env.config.robot.motion.sampling_strategy == "uniform"
    assert cfg.link_observation.proprio_noise.dof_pos.n_min == 0
    cfg.env.config.num_envs = 256
    assert receipt["config_sha256"] == fixed_physics_receipt(cfg)["config_sha256"]


def test_terminal_state_uses_preserved_origins_and_world_angular_velocity():
    terminal = dict(root_pos_w=torch.tensor([[101., 202., 3.]]), env_origins=torch.tensor([[100., 200., 0.]]),
        root_quat_wxyz=torch.tensor([[math.sqrt(.5), 0., 0., math.sqrt(.5)]]),
        root_lin_vel_w=torch.tensor([[1., 2., 3.]]), root_ang_vel_local=torch.tensor([[1., 0., 0.]]),
        joint_pos=torch.zeros(1, 29), joint_vel=torch.ones(1, 29))
    state = terminal_state71(terminal)
    torch.testing.assert_close(state[:, :3], torch.tensor([[1., 2., 3.]]))
    torch.testing.assert_close(state[:, 7:10], terminal["root_lin_vel_w"])
    torch.testing.assert_close(state[:, 10:13], torch.tensor([[0., 1., 0.]]), atol=1e-6, rtol=0)
    assert state.shape == (1, 71)


def replay_fixture():
    replay = GPUSequenceReplay(12, 5, "cpu")
    for step in range(9):
        state = torch.zeros(5, 71)
        state[:, 0] = step * .1
        state[:, 2], state[:, 3] = 1., 1.
        state[:, 13] = torch.arange(5)
        post = state.clone()
        post[:, 0] += .1
        done, truncated = torch.zeros(5, dtype=torch.bool), torch.zeros(5, dtype=torch.bool)
        if step == 3:
            done[0] = True
            post[0, 0] = 4.  # True terminal target, unlike following reset pre-state.
        if step == 5:
            truncated[1] = True
        reference_valid = torch.ones(5, 10, dtype=torch.bool)
        replay.add(dict(state=state, post_state=post, action=torch.zeros(5, 29),
            action_history=torch.zeros(5, 2, 29), proprio_history=torch.zeros(5, 10, 93),
            history_valid=torch.ones(5, dtype=torch.bool), valid=torch.ones(5, dtype=torch.bool),
            terminated=done, truncated=truncated, mode=torch.zeros(5, dtype=torch.long),
            ref_root_pos=torch.zeros(5, 10, 3), ref_link_pos=torch.zeros(5, 10, 14, 3),
            ref_link_quat_wxyz=torch.nn.functional.pad(torch.ones(5, 10, 14, 1), (0, 3)),
            ref_valid=reference_valid, ref_mask=torch.ones(5, 14)))
    return replay


def test_actor_sampler_excludes_reset_crossing_but_uses_all_envs():
    replay = replay_fixture()
    for _ in range(5):
        batch = replay.sample(100, 4, actor=True)
        assert not batch["terminated"].any()
        assert not batch["truncated"].any()
        assert batch["initial_state"][:, 13].eq(0).any()  # No environment is reserved.
        assert batch["reference"].link_pos.shape == (100, 10, 14, 3)
    initial, _, _, _ = replay.normalizer_inputs()
    assert set(initial[:, 13].tolist()) == set(range(5))


def test_wm_sequence_keeps_terminal_target_and_then_masks_reset_tail():
    replay = replay_fixture()
    replay._indices = lambda *args, **kwargs: (torch.tensor([2]), torch.tensor([0]))
    batch = replay.sample(1, 4, heldout=True)
    assert batch["states"][0, 2, 0] == 4.
    assert batch["terminated"].tolist() == [[False, True, False, False]]
    wm = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(8,)))
    loss = world_model_sequence_loss(wm,batch["states"], batch["actions"], batch["initial_history"],
                           valid=batch["valid"], terminated=batch["terminated"], truncated=batch["truncated"])
    assert int(loss["valid_transitions"]) == 2


def test_heldout_zero_delta_gate_rejects_no_improvement():
    replay = replay_fixture()
    model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(8,)))
    result = validate_world_model(model, replay, dict(wm_horizon=4, wm_validation_batches=1, wm_validation_batch_size=32))
    assert not result["passed"]
    assert result["horizon_4"]["ratio"] == 1.


def test_native_collector_records_pre_reset_terminal_and_pre_step_mode():
    from types import SimpleNamespace
    from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
    from holomotion.src.algo.mbrl.runner import NativeCollector

    count = 5
    contract = TrajectoryContract()
    positions = torch.zeros(count, 3)
    positions[:, 2] = 1
    quat = torch.nn.functional.pad(torch.ones(count, 1), (0, 3))
    origins = torch.tensor([[100., 200., 0.]]).expand(count, -1)
    actions = torch.zeros(count, 29)

    def robot_state():
        return SimpleNamespace(root_pos_w=positions + origins, env_origins=origins,
            root_quat_wxyz=quat, root_lin_vel_w=torch.zeros(count, 3), root_ang_vel_w=torch.zeros(count, 3),
            joint_pos=torch.zeros(count, 29), joint_vel=torch.zeros(count, 29))

    command = SimpleNamespace(mode_indices=torch.zeros(count, dtype=torch.long), link_mask=torch.ones(count, 14), _swap_pending=False)
    def gather(key, offsets):
        dimensions = {"root_pos": (3,), "rg_pos": (14, 3), "rb_rot": (14, 4)}[key]
        value = torch.zeros(count, len(offsets), *dimensions)
        if key == "rb_rot":
            value[..., 3] = 1  # Native dataset XYZW.
        return value, torch.ones(count, len(offsets), dtype=torch.bool)
    command.gather = gather
    runtime = SimpleNamespace(actions=actions, clip_actions=1., validate_rollout=lambda: None,
        adapter=SimpleNamespace(read=robot_state, root_link_velocity_from_qpos_qvel=lambda: torch.zeros(count, 6)))
    env = SimpleNamespace(num_envs=count, device=torch.device("cpu"), command=command, runtime=runtime,
        observation=SimpleNamespace(fk=SimpleNamespace(body_names=contract.link_names)),
        reset_all=lambda: None)
    env.lifecycle = SimpleNamespace(last_pre_reset_state71=None)
    steps = [0]
    def step(action):
        steps[0] += 1
        positions[:, 0] += 1
        actions.copy_(action.clamp(-1, 1))
        done = torch.zeros(count, dtype=torch.bool)
        timeout = done.clone()
        boundary = torch.empty(0, dtype=torch.long)
        if steps[0] == 1:
            done[0] = True
        ids = done.nonzero().flatten()
        robot = robot_state()
        terminal = {key: value[ids].clone() for key, value in vars(robot).items()}
        env.lifecycle.last_pre_reset_state71 = terminal_state71(vars(robot)).clone()
        if ids.numel():
            positions[ids, 0] = 0
            actions[ids] = 0
            command.mode_indices[ids] = 1
        if steps[0] == 2:
            boundary = torch.tensor([1])
            positions[1, 0] = 1000  # Must not become a one-step target.
        return {}, torch.zeros(count), done, timeout, dict(terminal_env_ids=ids, terminal_state=terminal, reference_reset_ids=boundary)
    env.step = step
    actor = SimpleNamespace(contract=contract, eval=lambda: None,
        sample=lambda history, commands, steps: torch.full((count, 20, 228), .25))
    tracking = SimpleNamespace(actor_inputs=lambda state, last, reference, step: (torch.zeros(count, 93), torch.zeros(count, 5, 143)))
    replay = GPUSequenceReplay(8, count, "cpu")
    collector = NativeCollector(env, actor, tracking, replay, dict(horizon=4, profile_steps=0), lambda *a, **kw: None)
    collection = collector.collect(10, float("inf"))
    # Feed the actual collector result (including its seconds field) through
    # the exact row builder used by record_metrics("real_collection", **collection).
    from holomotion.src.algo.mbrl.runner import build_metric_row
    import json
    row = build_metric_row(dict(stage="real_collection", rank=0, cycle=1, actor_updates=0, seconds=12.), collection)
    assert row["seconds"] == 12.
    assert row["collection_seconds"] == collection["seconds"]
    assert row["collected"] == collection["collected"] == 10
    json.dumps(row, allow_nan=False)
    assert replay.data["post_state"][0, 0, 0] == 1.  # Preserved terminal, not reset x=0.
    assert replay.data["mode"][0, 0] == 0  # Assigned mask before reset changed mode.
    assert replay.data["mode"][1, 0] == 1
    assert replay.data["valid"][0, 0]
    assert not replay.data["valid"][1, 1]
    assert replay.data["truncated"][1, 1]
    assert replay.data["action_history"][1, 0].eq(0).all()
    assert replay.data["action_history"][1, 1, -1].eq(.25).all()


def test_differentiable_actor_inputs_match_native_snapshot_for_three_masks():
    """Native atomic observation parity, including tilted WXYZ and world gyro."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    from holomotion.src.env.mjlab.components.observations import LinkObservationRuntime
    from holomotion.src.env.mjlab.components.state import RobotState
    from holomotion.src.algo.mbrl.motion_tracking.tracking_task import TrackingReference
    from holomotion.src.data.rollout.windows import MODES
    from holomotion.src.core.math.quaternion_wxyz import quat_exp

    robot_val = robot.__wrapped__()
    contract, tracking, state, _ = tracking_and_reference(robot_val, count=3)
    state[:, :3] = torch.tensor([[.3, -.4, .8], [-.2, .7, 1.], [.9, .2, .7]])
    state[:, 3:7] = quat_exp(torch.tensor([[.12, -.17, .31], [-.22, .08, -.41], [.05, .21, .09]]))
    state[:, 7:13] = torch.linspace(-.4, .5, 18).reshape(3, 6)
    state[:, 13:42] = torch.linspace(-.2, .3, 87).reshape(3, 29)
    state[:, 42:] = torch.linspace(-1., 1., 87).reshape(3, 29)
    positions, quats = tracking.fk(state)
    frames = 10
    drift = torch.arange(frames)[None, :, None, None] * torch.tensor([.01, -.02, .003])
    ref_positions = positions[:, None].repeat(1, frames, 1, 1) + drift
    ref_quats = quats[:, None].repeat(1, frames, 1, 1)
    ref_root = state[:, None, :3].repeat(1, frames, 1) + drift[:, :, 0]
    mask = torch.zeros(3, 14)
    for row, mode in enumerate(("VR-3", "VR-5", "WholeBody-14")):
        mask[row, MODES[mode]] = 1
    reference = TrackingReference(ref_root, ref_positions[:, :, tracking.link_ids],
        ref_quats[:, :, tracking.link_ids], torch.ones(3, frames, dtype=torch.bool), mask)
    last = torch.linspace(-.1, .2, 87).reshape(3, 29)
    expected_proprio, expected_commands = tracking.actor_inputs(state, last, reference)
    origins = torch.tensor([[100., 200., 0.]]).expand(3, -1)
    zeros3 = torch.zeros(3, 3)
    command = SimpleNamespace(device=torch.device("cpu"), _is_evaluating=False, link_mask=mask)
    def gather(key, offsets):
        values = {"root_pos": ref_root, "rg_pos": ref_positions,
                  "rb_rot": ref_quats[..., [1, 2, 3, 0]]}[key]
        return values[:, offsets], torch.ones(3, len(offsets), dtype=torch.bool)
    command.gather = gather
    command.state = lambda **kwargs: RobotState(
        joint_pos=state[:, 13:42], joint_vel=state[:, 42:], root_pos_w=ref_root[:, 0] + origins,
        root_quat_wxyz=state[:, 3:7], root_lin_vel_w=zeros3, root_ang_vel_w=zeros3,
        body_pos_w=ref_positions[:, 0] + origins[:, None], body_quat_wxyz=ref_quats[:, 0],
        body_lin_vel_w=torch.zeros_like(positions), body_ang_vel_w=torch.zeros_like(positions), env_origins=origins)
    class NativeFK:
        body_names = tracking.fk.body_names
        input_joint_names = contract.joint_names
        def __call__(self, joints):
            local = torch.zeros(joints.shape[0], 71)
            local[:, 3], local[:, 13:42] = 1., joints
            return tracking.fk(local)
    native = LinkObservationRuntime(command=command, fk=NativeFK(), joint_names=contract.joint_names,
        body_names=tracking.fk.body_names, default_joint_pos=torch.zeros(29), config=dict(
            link_names=contract.link_names, frame_offsets=[1, 2, 3, 4, 5], include_error_terms=True,
            proprio_noise={}, command_noise={"enabled": False}))
    measured = RobotState(joint_pos=state[:, 13:42], joint_vel=state[:, 42:], root_pos_w=state[:, :3] + origins,
        root_quat_wxyz=state[:, 3:7], root_lin_vel_w=state[:, 7:10], root_ang_vel_w=state[:, 10:13],
        body_pos_w=positions + origins[:, None], body_quat_wxyz=quats,
        body_lin_vel_w=torch.zeros_like(positions), body_ang_vel_w=torch.zeros_like(positions), env_origins=origins)
    atomic = native.snapshot(measured, last, corruption_enabled=False)["atomic"]
    actual_proprio = torch.cat([atomic[name].reshape(3, -1) for name in (
        "actor_projected_gravity", "actor_rel_robot_root_ang_vel", "actor_dof_pos", "actor_dof_vel", "actor_last_action")], -1)
    values = torch.cat((atomic["actor_link_target_pos"].reshape(3, 5, 14, 3),
                        atomic["actor_link_target_rot6d"].reshape(3, 5, 14, 6)), -1).flatten(-2)
    actual_commands = torch.cat((values, mask[:, None].expand(-1, 5, -1),
        atomic["actor_link_time_offsets"].reshape(3, 5, 1), atomic["actor_link_time_valid"].reshape(3, 5, 1),
        atomic["actor_link_reference_height"].reshape(3, 1, 1).expand(-1, 5, -1)), -1)
    torch.testing.assert_close(actual_proprio, expected_proprio, atol=3e-6, rtol=1e-6)
    torch.testing.assert_close(actual_commands, expected_commands, atol=3e-6, rtol=1e-6)


def test_native_mesh_path_uses_package_root_in_arbitrary_cwd(tmp_path, monkeypatch):
    from pathlib import Path
    from holomotion.src.algo.mbrl.collection.setup import resolve_native_mesh_dir
    public = Path(__file__).resolve().parents[2]
    relative = "assets/robots/unitree/G1/meshes"
    monkeypatch.chdir(tmp_path)
    assert resolve_native_mesh_dir(relative) == str((public / relative).resolve())
    assert resolve_native_mesh_dir(str(tmp_path / "custom_meshes")) == str(tmp_path / "custom_meshes")
    assert resolve_native_mesh_dir(None) is None


def test_real_g1_scene_compiles_from_wrong_cwd_with_same_physics(tmp_path, monkeypatch):
    """Compile shipped visual/collision meshes, retaining the complete G1 MJCF."""
    from pathlib import Path
    import xml.etree.ElementTree as ET
    import numpy as np
    mjlab_scene = pytest.importorskip("mjlab.scene")
    Scene, SceneCfg = mjlab_scene.Scene, mjlab_scene.SceneCfg
    from mjlab.terrains.terrain_entity import TerrainEntityCfg
    from holomotion.src.env.mjlab.components.entity import g1_entity_cfg
    from holomotion.src.algo.mbrl.collection.setup import resolve_native_mesh_dir

    public = Path(__file__).resolve().parents[2]
    asset = public / "assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.xml"
    xml = ET.parse(asset).getroot()
    names = tuple(joint.get("name") for joint in xml.findall(".//body/joint") if joint.get("type") != "free")
    default = {name: 0. for name in names}
    relative_meshes = "assets/robots/unitree/G1/meshes"

    def compile_scene(meshes):
        entity = g1_entity_cfg(asset, names, default, [0., 0., .8], mesh_dir=meshes)
        scene = Scene(SceneCfg(num_envs=1, terrain=TerrainEntityCfg(terrain_type="plane"),
                               entities={"robot": entity}), device="cpu")
        return scene.compile()

    monkeypatch.chdir(public)
    reference = compile_scene(relative_meshes)
    monkeypatch.chdir(tmp_path)
    actual = compile_scene(resolve_native_mesh_dir(relative_meshes))
    assert actual.nmesh > 0 and actual.nq == 36 and actual.nv == 35 and actual.nu == 29
    assert (actual.nbody, actual.ngeom, actual.nmesh) == (reference.nbody, reference.ngeom, reference.nmesh)
    for name in ("body_mass", "body_inertia", "body_ipos", "geom_type", "geom_size", "geom_friction",
                 "actuator_gainprm", "actuator_biasprm", "dof_damping", "dof_armature"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(reference, name), err_msg=name)


def test_collector_keeps_actor_roll14_and_gathers_independent_pitch_reference():
    from types import SimpleNamespace
    from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
    from holomotion.src.algo.mbrl.runner import NativeCollector
    links = list(TrajectoryContract().link_names)
    links[3], links[6] = "left_ankle_roll_link", "right_ankle_roll_link"
    contract = TrajectoryContract(link_names=tuple(links))
    extra = ("left_ankle_pitch_link", "right_ankle_pitch_link")
    body_names = tuple(reversed((*links, *extra)))
    count, frames = 5, 10
    values = torch.arange(len(body_names)).float()[None, None, :, None].expand(count, frames, -1, 3)
    quats = torch.zeros(count, frames, len(body_names), 4)
    quats[..., 3] = 1  # HDF5 XYZW.
    def gather(key, offsets):
        result = {"rg_pos": values, "rb_rot": quats, "root_pos": torch.zeros(count, frames, 3)}[key]
        return result[:, offsets], torch.ones(count, len(offsets), dtype=torch.bool)
    env = SimpleNamespace(device=torch.device("cpu"), num_envs=count, reset_all=lambda: None,
        command=SimpleNamespace(gather=gather, link_mask=torch.ones(count, 14)),
        observation=SimpleNamespace(fk=SimpleNamespace(body_names=body_names)))
    replay = GPUSequenceReplay(8, count, "cpu", extra)
    collector = NativeCollector(env, SimpleNamespace(contract=contract), None, replay, {"horizon": 4}, lambda *a, **kw: None)
    reference = collector.reference()
    assert reference.reward_link_names == extra
    assert contract.link_names[3] == "left_ankle_roll_link"
    torch.testing.assert_close(reference.link_pos[0, 0, 3], torch.full((3,), float(body_names.index("left_ankle_roll_link"))))
    torch.testing.assert_close(reference.reward_link_pos[0, 0, 0], torch.full((3,), float(body_names.index("left_ankle_pitch_link"))))
    assert reference.reward_link_quat_wxyz[..., 0].eq(1).all()
    assert reference.reward_link_quat_wxyz[..., 1:].eq(0).all()


def test_world_model_records_every_update_for_convergence_trends():
    from holomotion.src.algo.mbrl.runner import fit_world_model
    replay = replay_fixture()
    model = DifferentiableWorldModel(WorldModelConfig(hidden_dims=(8,)))
    fit_world_model_normalizers(model,*replay.normalizer_inputs())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    updates = []
    fit_world_model(model, optimizer, replay, 3, {"wm_horizon": 2, "wm_batch_size": 8},
        lambda *a, **kw: None, float("inf"), record_metrics=lambda stage, **values: updates.append((stage, values)))
    assert [item[1]["update"] for item in updates] == [1, 2, 3]
    assert all(item[0] == "fit_world_model" and math.isfinite(item[1]["loss"]) for item in updates)
    assert not any(parameter.requires_grad for parameter in model.parameters())



def test_metric_row_preserves_canonical_metadata_and_reserved_payload_collisions():
    from holomotion.src.algo.mbrl.runner import build_metric_row
    metadata=dict(stage="real_collection", rank=0, cycle=1, actor_updates=0, seconds=12.)
    values=dict(stage="payload_stage", rank=9, cycle=8, actor_updates=7, seconds=.5, collection_seconds=.4, loss=2.)
    row=build_metric_row(metadata,values)
    for key,value in metadata.items():
        assert row[key]==value
    assert row["collection_seconds"]==.5 and row["loss"]==2.
    assert row["payload_metadata"]==dict(stage="payload_stage",rank=9,cycle=8,actor_updates=7,collection_seconds=.4)
    assert values["seconds"]==.5  # Builder does not mutate the caller's payload.
    other=build_metric_row(dict(stage="fit_world_model",seconds=20.),dict(seconds=.2))
    assert other["seconds"]==20. and other["stage_seconds"]==.2


def test_heldout_contact_preserves_real_state_and_rollout_diagnostics():
    model=DifferentiableWorldModel(WorldModelConfig(hidden_dims=(8,),contact_body_names=('torso',),contact_hidden_dims=(1,), contact_prediction_enabled=True))
    with torch.no_grad():
        for value in model.parameters():value.zero_()
        model.dynamics[0].weight[0,68]=1.
        model.dynamics[-1].weight[2,0]=.1
        model.contact_head[0].weight[0,0]=1.
        model.contact_head[-1].weight[0,0]=1.
        model.contact_prior.fill_(.5);model.contact_prior_count.fill_(8)
    class Replay:
        device=torch.device('cpu')
        def sample(self,count,horizon,heldout=False):
            assert heldout
            states=torch.zeros(2,horizon+1,71);states[:,:,2]=.8;states[:,:,3]=1.
            actions=torch.zeros(2,horizon,29);actions[:,:,0]=1.
            return dict(states=states,actions=actions,initial_history=torch.zeros(2,2,29),
                valid=torch.ones(2,horizon,dtype=torch.bool),terminated=torch.zeros(2,horizon,dtype=torch.bool),
                truncated=torch.zeros(2,horizon,dtype=torch.bool),contact_labels=torch.ones(2,horizon,1))
    result=validate_world_model(model,Replay(),dict(wm_horizon=4,horizon=4,wm_validation_batches=1,wm_validation_batch_size=2))
    one,multi=[result[f'horizon_{h}']['contact'] for h in (1,4)]
    assert abs(one['contact_bce']-one['contact_rollout_bce'])<1e-7
    assert abs(one['contact_bce']-multi['contact_bce'])<1e-7
    assert multi['contact_rollout_bce']<multi['contact_bce']
    assert multi['contact_rollout_brier']<multi['contact_brier']
    assert multi['contact_rollout_true_count_mean']==multi['contact_true_count_mean']==1
    assert 'diagnostic only' in multi['contact_metric_conditioning']
    assert not result['passed']  # The original state-MSE gate still rejects this biased model.

# ============================================================================
# Merged from test_mjlab_learner.py
# ============================================================================

"""Synthetic fixed-state learner contracts, separate from real-HDF5 smoke."""

from types import SimpleNamespace
from dataclasses import replace

import pytest
import torch
from tensordict import TensorDict

from holomotion.src.algo.ppo.base import BaseOnpolicyRL
from holomotion.src.algo.ppo.storage import PpoAuxTransition
from holomotion.src.algo.ppo.ppo_tf import PPOTF
from holomotion.src.algo.ppo.ppo import PPO
try:
    from holomotion.src.algo.ppo.ppo_tf_mjlab import MjlabPPOTF
except ModuleNotFoundError:
    MjlabPPOTF = None
from holomotion.src.env.mjlab.components.state import RobotState


def state():
    origin = torch.tensor([[10., -2., 0.], [-3., 7., 0.]])
    root = origin + torch.tensor([[1., 2., .8], [1., 2., .8]])
    quat = torch.tensor([[2**-.5, 0., 0., 2**-.5]]).expand(2, -1)
    return RobotState(joint_pos=torch.zeros(2, 29), joint_vel=torch.zeros(2, 29),
        root_pos_w=root, root_quat_wxyz=quat, root_lin_vel_w=torch.tensor([[0., 1., 0.]]).expand(2, -1),
        root_ang_vel_w=torch.zeros(2, 3), body_pos_w=root[:, None] + torch.tensor([[[0., 1., 0.]]]),
        body_quat_wxyz=quat[:, None], body_lin_vel_w=torch.zeros(2, 1, 3),
        body_ang_vel_w=torch.zeros(2, 1, 3), env_origins=origin)


def test_native_auxiliary_targets_match_root_frame_and_contact_duration_contract():
    if MjlabPPOTF is None:
        pytest.skip("Optional mjlab package is not installed")
    algo = MjlabPPOTF.__new__(MjlabPPOTF)
    actual = state()
    reference = state()
    reference = replace(reference, body_pos_w=reference.body_pos_w + torch.tensor([0., 1., 0.]))
    algo.env = SimpleNamespace(runtime=SimpleNamespace(adapter=SimpleNamespace(read=lambda: actual),
        scene={"contact_forces": SimpleNamespace(data=SimpleNamespace(current_contact_time=torch.tensor([[0.], [.02]])))}),
        lifecycle=SimpleNamespace(_reference=lambda: reference))
    algo.use_aux_state_pred = True
    algo.num_envs, algo.device = 2, "cpu"
    algo.transition_cls = PpoAuxTransition
    algo._aux_keybody_body_ids = algo._aux_contact_body_ids = torch.tensor([0])
    algo._aux_contact_force_threshold_n = None
    outputs = TensorDict({"actions": torch.zeros(2, 29), "mu": torch.zeros(2, 29),
        "sigma": torch.ones(2, 29), "actions_log_prob": torch.zeros(2)}, batch_size=[2])
    transition = algo._build_transition(TensorDict({}, batch_size=[2]), outputs,
        TensorDict({"values": torch.ones(2, 1)}, batch_size=[2]))
    torch.testing.assert_close(transition.gt_base_lin_vel_b, torch.tensor([[1., 0., 0.]]).expand(2, -1), atol=1.e-6, rtol=0)
    torch.testing.assert_close(transition.gt_robot_keybody_rel_pos, torch.tensor([[[1., 0., 0.]]]).expand(2, -1, -1), atol=1.e-6, rtol=0)
    torch.testing.assert_close(transition.gt_ref_keybody_rel_pos, torch.tensor([[[2., 0., 0.]]]).expand(2, -1, -1), atol=1.e-6, rtol=0)
    assert transition.gt_keybody_contacts.tolist() == [[0.], [1.]]
    assert not transition.gt_root_height_rel_terrain.any()


def test_native_runtime_retains_committed_sequence_update_and_kv_semantics():
    if MjlabPPOTF is None:
        pytest.skip("Optional mjlab package is not installed")
    assert MjlabPPOTF.update is PPOTF.update
    assert MjlabPPOTF._sequence_batches is PPOTF._sequence_batches
    assert MjlabPPOTF._build_storage is PPOTF._build_storage
    assert MjlabPPOTF.process_env_step is PPOTF.process_env_step
    assert MjlabPPOTF._rollout_forward is PPOTF._rollout_forward
    assert MjlabPPOTF._compute_analytic_kl is PPO._compute_analytic_kl
    assert MjlabPPOTF._setup_environment is not BaseOnpolicyRL._setup_environment


def test_training_iteration_limit_preserves_final_checkpoint(tmp_path):
    if MjlabPPOTF is None:
        pytest.skip("Optional mjlab package is not installed")
    updates, saves = [], []
    runner = SimpleNamespace(env=SimpleNamespace(reset_all=lambda: ({},)),
        _wrap_obs_dict=lambda obs: obs, _ensure_storage=lambda obs: None, train_mode=lambda: None,
        current_learning_iteration=0, num_learning_iterations=2,
        accelerator=SimpleNamespace(wait_for_everyone=lambda: None, end_training=lambda: None),
        is_main_process=True, log_interval=100, save_interval=100, log_dir=str(tmp_path),
        rollout_policy=lambda obs: obs, update=lambda: updates.append(1) or {},
        _log_iteration=lambda **kwargs: None, save=lambda path: saves.append(path),
        _release_cuda_cache=lambda: None, _post_iteration_hook=lambda it: None,
        ep_infos=[], _post_training_hook=lambda: None)
    BaseOnpolicyRL.learn(runner)
    assert len(updates) == 2
    assert runner.current_learning_iteration == 1
    assert saves[-1] == str(tmp_path / 'model_1.pt')


def test_native_loss_and_gradient_gates_prevent_optimizer_on_nan():
    if MjlabPPOTF is None:
        pytest.skip("Optional mjlab package is not installed")
    actor, critic = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    learner = SimpleNamespace(actor=actor, critic=critic, device=torch.device('cpu'))
    MjlabPPOTF.validate_optimizer_step(learner, (torch.tensor(1.), torch.tensor(2.)), (torch.tensor(1.), torch.tensor(1.)))
    with pytest.raises(FloatingPointError, match='loss'):
        MjlabPPOTF.validate_optimizer_step(learner, (torch.tensor(float('nan')),), (torch.tensor(1.), torch.tensor(1.)))
    for p in actor.parameters(): p.grad = torch.ones_like(p)
    for p in critic.parameters(): p.grad = torch.ones_like(p)
    MjlabPPOTF.validate_optimizer_step(learner, (torch.tensor(1.),), (None, None))
    actor.weight.grad[0, 0] = float('inf')
    with pytest.raises(FloatingPointError, match='gradient'):
        MjlabPPOTF.validate_optimizer_step(learner, (torch.tensor(1.),), (None, None))

def test_preclip_norm_detects_corruption_after_clip_and_packs_once(monkeypatch):
    if MjlabPPOTF is None:
        pytest.skip("Optional mjlab package is not installed")
    actor, critic = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    learner = SimpleNamespace(actor=actor, critic=critic, device=torch.device('cpu'))
    for model in (actor, critic):
        for p in model.parameters(): p.grad = torch.ones_like(p)
    actor.weight.grad[0, 0] = float('inf')
    norms = tuple(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.) for m in (actor, critic))
    calls = []
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'all_reduce', lambda flags, op: calls.append(flags.clone()))
    before = [p.detach().clone() for m in (actor, critic) for p in m.parameters()]
    with pytest.raises(FloatingPointError):
        MjlabPPOTF.validate_optimizer_step(learner, (torch.tensor(1.), torch.tensor(1.)), norms)
    assert len(calls) == 1 and calls[0].numel() == 4
    assert all(torch.equal(x, p) for x, p in zip(before, [p for m in (actor, critic) for p in m.parameters()]))

def _optimizer_gate_rank(rank, rendezvous, fault):
    from datetime import timedelta
    torch.distributed.init_process_group('gloo', init_method='file://' + rendezvous,
        rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        actor, critic = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
        learner = SimpleNamespace(actor=actor, critic=critic, device=torch.device('cpu'))
        optimizer = torch.optim.SGD(list(actor.parameters()) + list(critic.parameters()), lr=.1)
        loss = actor(torch.ones(1, 2)).sum() + critic(torch.ones(1, 2)).sum()
        loss.backward()
        if rank == 1 and fault == 'gradient': actor.weight.grad[0, 0] = float('nan')
        norms = tuple(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.) for m in (actor, critic))
        checked_loss = loss * float('nan') if rank == 1 and fault == 'loss' else loss
        before = [p.detach().clone() for p in optimizer.param_groups[0]['params']]
        stopped = False
        try:
            MjlabPPOTF.validate_optimizer_step(learner, (checked_loss, loss), norms)
            optimizer.step()
        except FloatingPointError:
            stopped = True
        assert stopped
        assert all(torch.equal(x, p) for x, p in zip(before, optimizer.param_groups[0]['params']))
        # Healthy rank and faulty rank both reach this barrier; no local-only raise.
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()

@pytest.mark.parametrize('fault', ['loss', 'gradient'])
def test_real_two_rank_gate_stops_both_optimizers(tmp_path, fault):
    if MjlabPPOTF is None:
        pytest.skip("Optional mjlab package is not installed")
    torch.multiprocessing.spawn(_optimizer_gate_rank,
        args=(str(tmp_path / 'rendezvous'), fault), nprocs=2, join=True)


def test_native_auxiliary_contact_labels_use_configured_force_threshold():
    if MjlabPPOTF is None:
        pytest.skip("Optional mjlab package is not installed")
    algo = MjlabPPOTF.__new__(MjlabPPOTF)
    actual = state()
    sensor = SimpleNamespace(current_contact_time=torch.tensor([[.1], [0.]]),
        force=torch.tensor([[[6., 8., 0.]], [[9., 0., 6.]]]))
    algo.env = SimpleNamespace(runtime=SimpleNamespace(adapter=SimpleNamespace(read=lambda: actual),
        scene={'contact_forces': SimpleNamespace(data=sensor)}),
        lifecycle=SimpleNamespace(_reference=lambda: actual))
    algo.use_aux_state_pred = True
    algo.num_envs, algo.device = 2, 'cpu'
    algo.transition_cls = PpoAuxTransition
    algo._aux_keybody_body_ids = algo._aux_contact_body_ids = torch.tensor([0])
    algo._aux_contact_force_threshold_n = 10.
    output = TensorDict({'actions': torch.zeros(2, 29), 'mu': torch.zeros(2, 29),
        'sigma': torch.ones(2, 29), 'actions_log_prob': torch.zeros(2)}, batch_size=[2])
    transition = algo._build_transition(TensorDict({}, batch_size=[2]), output,
        TensorDict({'values': torch.ones(2, 1)}, batch_size=[2]))
    # Exactly 10 N is inactive. A full vector norm above 10 N is active,
    # regardless of the opposite contact-duration labels and vertical force.
    assert transition.gt_keybody_contacts.tolist() == [[0.], [1.]]
