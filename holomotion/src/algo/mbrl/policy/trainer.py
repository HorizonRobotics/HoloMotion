"""Short-horizon Model-Based RL updates through a frozen world model.

Actor objective is discounted differentiable tracking reward plus a frozen
critic's terminal bootstrap. The critic is optional, trained with detached GAE
returns. No frozen BC reference policy or auxiliary BC policy losses remain.
Only the first of 20 predicted actions is issued, with
a configurable positive number of Euler flow steps (default 8). No native
environment, checkpoint, or cluster-platform dependency.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, fields
import math
import time

import torch
from torch import nn
from holomotion.src.models.critics.tracking import TrackingCritic

from holomotion.src.algo.mbrl.motion_tracking.tracking_task import TrackingReference
from holomotion.src.algo.mbrl.config import MBRLConfig
from holomotion.src.algo.mbrl.optimizers import build_actor_optimizer, build_critic_optimizer
from holomotion.src.models.policies.flow.dit import validate_flow_steps
from holomotion.src.models.policies.flow.dit import verify_flow_sampling_readback
from holomotion.src.algo.mbrl.motion_tracking.temporal_goals import ImaginedTemporalGoals




@contextmanager
def frozen_parameters(*modules):
    """Freeze weights, retaining the autograd path to module inputs."""
    previous = [(parameter, parameter.requires_grad) for module in modules if module is not None
                for parameter in module.parameters()]
    try:
        for parameter, _ in previous:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, enabled in previous:
            parameter.requires_grad_(enabled)


def detached_gae(rewards, values, discounts, gae_lambda=.95):
    """Return detached [B,H] value targets, including terminal bootstrap.

    rewards/discounts [B,H], values [B,H+1]. Discounts already contain gamma
    and smooth survival. Invalid/truncated reference tails must have zero
    discount; native time limits are not learned as failures by this surrogate.
    """
    if values.shape != (rewards.shape[0], rewards.shape[1] + 1) or discounts.shape != rewards.shape:
        raise ValueError('GAE shape mismatch')
    with torch.no_grad():
        advantage = torch.zeros_like(values[:, 0])
        targets = []
        for step in reversed(range(rewards.shape[1])):
            delta = rewards[:, step] + discounts[:, step] * values[:, step + 1] - values[:, step]
            advantage = delta + discounts[:, step] * gae_lambda * advantage
            targets.append(advantage + values[:, step])
        return torch.stack(list(reversed(targets)), 1).detach()


def synchronize_gradients(module, distributed=None):
    """Manually average all parameter gradients, including rank-local zeros.

    The generative sampler invokes a method rather than DDP.forward; explicit
    reduction avoids silently training independent Actors on multiple ranks.
    """
    dist = torch.distributed if distributed is None else distributed
    if not dist.is_available() or not dist.is_initialized():
        return
    parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
    if not parameters:
        return
    if any(parameter.device != parameters[0].device or parameter.dtype != parameters[0].dtype
           for parameter in parameters):
        raise ValueError('Flat gradient synchronization requires one device/dtype per module')
    # One collective in fixed named-module parameter order, including None zeros.
    flat = torch.cat([(torch.zeros_like(parameter) if parameter.grad is None else parameter.grad)
                      .reshape(-1) for parameter in parameters])
    dist.all_reduce(flat)
    flat.div_(dist.get_world_size())
    offset = 0
    for parameter in parameters:
        gradient = flat[offset:offset + parameter.numel()].view_as(parameter)
        if parameter.grad is None:
            parameter.grad = gradient.clone()
        else:
            parameter.grad.copy_(gradient)
        offset += parameter.numel()


class MBRLTrainer:
    def _critic_features(self, *args, physics_context=None, **kwargs):
        if self.world_model.config.collection_dynamics_adaptation:
            if physics_context is None:
                raise ValueError('Randomized native Critic requires measured physics context')
            kwargs['physics_context'] = physics_context
        return self.tracking.critic_features(*args, **kwargs)

    def _policy_inputs(self, state, last_action, reference, step, temporal_goals=None, *, physics_context=None, proprio_only=False):
        # Imagined policy observations use the same task corruption as collection;
        # model states, true rewards and privileged Critic inputs stay clean.
        context = physics_context
        kwargs = {}
        if self.world_model.config.collection_dynamics_adaptation:
            if context is None:
                raise ValueError('Randomized imagined Actor inputs require measured physics context')
            kwargs['joint_default_offset'] = context[...,1:30]
        method=getattr(self.tracking,'imagined_actor_inputs',self.tracking.actor_inputs)
        if proprio_only:
            return self.tracking.actor_inputs(state, last_action, reference, step, noisy=True, proprio_only=True, **kwargs), None
        if temporal_goals is None:
            return method(state, last_action, reference, step, **kwargs)
        proprio = self.tracking.actor_inputs(state, last_action, reference, step, noisy=True, proprio_only=True, **kwargs)
        observation_noise = getattr(self.tracking, "actor_observation_noise", {}).get("command_noise")
        commands = temporal_goals.commands(state, proprio, reference, step, observation_noise,
                                           self.sparse_localization_noise_m)
        return proprio, commands

    """Own only Actor/critic optimization; runner owns world-model fitting.

    update batch keys:
      initial_state [B,71] (or states [B,K+1,71]), initial_history [B,2,29],
      proprio_history [B,10,93] including the current sample,
      reference TrackingReference with F >= horizon+6.
    Optional actions/valid fields preserve replay/probe compatibility; no BC loss is used.
    contexts [B,H,C] pass known physics to the WM; noise [B,H,20,228] fixes
    flow noise for deterministic tests. Inputs are already on the Actor device.
    All gradients remain local to each short rollout; no replay tensor acquires
    gradients, and WM parameters/mode are restored for the next fitting phase.
    """
    def __init__(self, actor, world_model, tracking, config=None, *, actor_optimizer=None,
                 critic=None, critic_optimizer=None, distributed=None):
        self.actor, self.world_model, self.tracking = actor, world_model, tracking
        self.sparse_actor = getattr(getattr(actor, "config", None), "architecture", None) == "sparse_moe_flow"
        self.sparse_localization_noise_m = 0.0
        self.sampling_options = {"posterior": False} if self.sparse_actor else {}
        self.config = config or MBRLConfig()
        self.distributed = torch.distributed if distributed is None else distributed
        self.actor_optimizer = (actor_optimizer if actor_optimizer is not None else
            build_actor_optimizer(actor, self.config))
        # Compatibility attribute only: no fixed BC policy is instantiated.
        self.anchor_actor = None
        # Execution-only option: not part of learning config/checkpoint state.
        # The native runner pins it in its experiment spec and enables it only
        # after separate runtime acceptance. Default behavior stays immediate.
        self.defer_rollout_tensor_checks = False
        parameter = next(actor.parameters())
        self.critic = None
        self.critic_optimizer = None
        if self.config.critic_enabled:
            if self.config.critic_input_normalization == "native_ema" and critic is None:
                raise ValueError("Native EMA requires an explicitly initialized native PPO Critic")
            self.critic = (critic if critic is not None else TrackingCritic(tracking.critic_feature_dim, self.config.critic_hidden_dims,
                input_normalization=self.config.critic_input_normalization,
                minimum_scale=self.config.critic_normalizer_minimum_scale,
                hidden_layer_norm=self.config.critic_hidden_layer_norm)).to(parameter)
            self.critic_optimizer = (critic_optimizer if critic_optimizer is not None else
                build_critic_optimizer(self.critic, self.config))
        elif critic is not None or critic_optimizer is not None:
            raise ValueError('Critic supplied while critic_enabled=False')
        self.target_critic = None
        self.target_critic_ready = False
        self.target_critic_ema_updates = 0
        self.target_initialized_after_critic_only_updates = None
        self.updates = 0
        self.critic_only_updates = 0
        self.validation_batch = None
        # Every rank starts at the same weights before explicit gradient averaging.
        if self.distributed.is_available() and self.distributed.is_initialized():
            for module in (self.actor, self.anchor_actor, self.critic):
                if module is not None:
                    for tensor in module.state_dict().values():
                        self.distributed.broadcast(tensor, src=0)

    def critic_target_spec(self):
        return dict(schema="critic_bootstrap_target_v1", mode=self.config.critic_target_mode,
            ema_decay=self.config.critic_target_ema_decay, ready=self.target_critic_ready,
            ema_updates=self.target_critic_ema_updates,
            initialized_after_critic_only_updates=self.target_initialized_after_critic_only_updates,
            initialization="exact online copy before first Actor update after warmup",
            update="one parameter EMA after each complete fixed-target online Critic fit",
            buffers="exact online copy, including frozen input RMS",
            input_gradient="retained", value_clipping=False)

    def _prepare_critic_target(self, update_actor):
        if self.config.critic_target_mode == "ema" and update_actor and not self.target_critic_ready:
            self.target_critic = deepcopy(self.critic).eval().requires_grad_(False)
            for parameter in self.target_critic.parameters():
                parameter.grad = None
            self.target_critic_ready = True
            self.target_initialized_after_critic_only_updates = self.critic_only_updates

    def _bootstrap_critic(self):
        # Critic-only warmup stays exactly on the original online bootstrap.
        if self.config.critic_target_mode == "ema" and self.target_critic_ready:
            if self.target_critic is None:
                raise RuntimeError("Ready EMA Critic is missing; refusing silent reinitialization")
            return self.target_critic
        return self.critic

    @torch.no_grad()
    def _update_critic_target(self):
        if not self.target_critic_ready:
            return
        decay = self.config.critic_target_ema_decay
        target_parameters = dict(self.target_critic.named_parameters())
        online_parameters = dict(self.critic.named_parameters())
        if target_parameters.keys() != online_parameters.keys():
            raise ValueError("EMA target parameter schema mismatch")
        for name, parameter in target_parameters.items():
            parameter.mul_(decay).add_(online_parameters[name], alpha=1-decay)
        online_buffers = dict(self.critic.named_buffers())
        for name, buffer in self.target_critic.named_buffers():
            buffer.copy_(online_buffers[name])
        self.target_critic_ema_updates += 1

    def _finite(self, losses, modules):
        parameter = next(self.actor.parameters())
        finite = torch.ones((), device=parameter.device, dtype=torch.int32)
        for loss in losses:
            finite *= torch.isfinite(loss.detach()).all().to(finite.dtype)
        for module in modules:
            if module is not None:
                for p in module.parameters():
                    if p.grad is not None:
                        finite *= torch.isfinite(p.grad).all().to(finite.dtype)
        if self.distributed.is_available() and self.distributed.is_initialized():
            self.distributed.all_reduce(finite, op=self.distributed.ReduceOp.MIN)
        return bool(finite)

    def set_validation_batch(self, batch):
        """Pin an independent held-out replay batch; it never enters optimizers."""
        def clone(value):
            if isinstance(value, torch.Tensor):
                return value.detach().clone()
            if isinstance(value, TrackingReference):
                return TrackingReference(**{field.name: clone(getattr(value, field.name)) for field in fields(value)})
            if isinstance(value, dict):
                return {name: clone(item) for name, item in value.items()}
            return value
        self.validation_batch = clone(batch)
        state = self.validation_batch.get('initial_state')
        if state is None:
            state = self.validation_batch['states'][:, 0]
        generator = torch.Generator(device=state.device).manual_seed(20261101)
        self.validation_batch['noise'] = torch.randn(state.shape[0], self.config.horizon,
            self.actor.contract.horizon, self.actor.contract.token_dim,
            generator=generator, device=state.device, dtype=state.dtype)

    def _fit_critic(self, features, targets):
        """One rollout, one detached target snapshot, then shuffled 5 x 4 fit.

        No EMA target network and no refreshed targets inside the fit loop.
        Before/after errors refer to the exact same full set of targets.
        """
        features, targets = features.detach().flatten(0, 1), targets.detach().flatten()
        if targets.numel() < self.config.critic_minibatches:
            raise ValueError('Critic samples must cover every configured minibatch')
        with torch.no_grad():
            before_values = self.critic(features)
            before = (before_values - targets).square().mean()
        last_gradient, maximum_gradient = targets.new_zeros(()), targets.new_zeros(())
        steps = 0
        for _ in range(self.config.critic_epochs):
            permutation = torch.randperm(targets.numel(), device=targets.device)
            for ids in torch.tensor_split(permutation, self.config.critic_minibatches):
                self.critic_optimizer.zero_grad(set_to_none=True)
                loss = (self.critic(features[ids]) - targets[ids]).square().mean()
                loss.backward()
                synchronize_gradients(self.critic, self.distributed)
                if not self._finite((loss,), (self.critic,)):
                    raise FloatingPointError('Non-finite fixed-target critic loss/gradient; fit stopped')
                last_gradient = nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                maximum_gradient = torch.maximum(maximum_gradient, last_gradient.detach())
                self.critic_optimizer.step()
                steps += 1
        with torch.no_grad():
            after_values = self.critic(features)
            after = (after_values - targets).square().mean()
        return dict(critic_loss=float(after), critic_fit_before_mse=float(before),
            critic_fit_after_mse=float(after), critic_fit_ratio=float(after / before.clamp_min(1e-12)),
            critic_fit_steps=steps, critic_grad_norm=float(last_gradient),
            critic_grad_norm_max=float(maximum_gradient), critic_value_mean=float(after_values.mean()),
            critic_value_min=float(after_values.min()), critic_value_max=float(after_values.max()),
            critic_value_before_mean=float(before_values.mean()), critic_target_mean=float(targets.mean()),
            critic_target_min=float(targets.min()), critic_target_max=float(targets.max()))

    @torch.no_grad()
    def _native_critic_targets(self, batch):
        """Fixed n-step targets from one latest real collection, never from WM.

        Native sampling already rejects unsafe prefixes and zeroes scalar
        rewards after the first true failure. Only surviving endpoints exist
        in this batch; no state/reference from a reset episode is evaluated.
        """
        if batch is None:
            raise ValueError('native_replay Critic fitting requires native_critic_batch')
        recorded_steps = validate_flow_steps(batch['collection'].get('flow_steps', 8))
        if recorded_steps != self.config.flow_steps:
            raise ValueError('Native Critic collection flow_steps differs from configured Actor solver')
        state, memory, history = (batch[key].detach() for key in
            ('initial_state', 'initial_history', 'proprio_history'))
        reference = batch['reference']
        if isinstance(reference, dict):
            reference = TrackingReference(**reference)
        count = state.shape[0]
        nstep = batch['nstep']
        if isinstance(nstep, bool) or not isinstance(nstep, int) or nstep < 1:
            raise ValueError('Native Critic nstep must be a positive integer')
        bounds = state.new_tensor([count, -count, nstep, -nstep], dtype=torch.int64)
        if self.distributed.is_available() and self.distributed.is_initialized():
            self.distributed.all_reduce(bounds, op=self.distributed.ReduceOp.MAX)
        if count < 1 or int(bounds[0]) != -int(bounds[1]) or int(bounds[2]) != -int(bounds[3]):
            raise ValueError('Native Critic requires equal positive per-rank anchor counts and nstep')
        rewards, failure, survivors = batch['rewards'].detach(), batch['failure'], batch['survivor_indices']
        if rewards.shape != (count, nstep) or failure.shape != (count,) or failure.dtype != torch.bool:
            raise ValueError('Invalid native Critic reward/failure shape')
        if survivors.ndim != 1 or survivors.dtype != torch.long or not torch.equal(survivors, (~failure).nonzero().flatten()):
            raise ValueError('Native Critic surviving endpoint indices do not match failure mask')
        reference.validate(count, 6)
        self.tracking.assert_core_coverage(reference, require_native_core=False)
        features = self._critic_features(state, reference, 0,
            action_memory=memory, proprio_history=history, physics_context=None if batch.get('contexts') is None else batch['contexts'][:,0])
        discounts = rewards.new_tensor(self.config.gamma).pow(torch.arange(nstep, device=rewards.device))
        observed = (rewards * discounts).sum(-1)
        tail = torch.zeros_like(observed)
        if len(survivors):
            end = batch['endpoint']
            end_reference = end['reference']
            if isinstance(end_reference, dict):
                end_reference = TrackingReference(**end_reference)
            end_reference.validate(len(survivors), 7)
            action, post = end['action'].detach(), end['post_state'].detach()
            end_memory = torch.cat((end['action_history'][:, 1:].detach(), action[:, None]), 1)
            context = end.get('physics_context')
            context = self.world_model.advance_context(context, action)
            proprio, _ = self._policy_inputs(post, action, end_reference, 1, physics_context=context)
            end_history = torch.cat((end['proprio_history'][:, 1:].detach(), proprio[:, None]), 1)
            end_features = self._critic_features(post, end_reference, 1,
                action_memory=end_memory, proprio_history=end_history, physics_context=context)
            critic = self._bootstrap_critic()
            mode = critic.training
            critic.eval()
            try:
                endpoint_values = critic(end_features)
            finally:
                critic.train(mode)
            tail[survivors] = self.config.gamma ** nstep * endpoint_values
        targets = (observed + tail).detach()
        if not self._finite((features, targets), ()):
            raise FloatingPointError('Non-finite real Critic target/features; no optimizer step')
        metadata = batch['collection']
        metrics = dict(native_critic_nstep=nstep, native_critic_samples=count,
            native_critic_observed_return_mean=float(observed.mean()),
            native_critic_bootstrap_mean=float(tail.mean()),
            native_critic_failure_fraction=float(failure.float().mean()),
            native_critic_prefix_length_mean=float(batch['lengths'].float().mean()),
            native_critic_endpoint_queries=len(survivors),
            native_critic_collection_start=int(metadata['start']), native_critic_collection_end=int(metadata['end']),
            native_critic_source_actor_updates=int(metadata['actor_updates']),
            native_critic_actor_update_drift=self.updates-int(metadata['actor_updates']),
            native_critic_behavior_noise_std=float(metadata['action_noise_std']),
            native_critic_behavior_policy='collected policy plus independent action noise before native clip',
            native_critic_targets_fixed_before_fit=True)
        if 'anchor_times' in batch:
            metrics.update(native_critic_anchor_time_min=int(batch['anchor_times'].min()),
                native_critic_anchor_time_max=int(batch['anchor_times'].max()),
                native_critic_available_anchors=int(batch['available_anchors']))
        return features.detach()[:, None], targets[:, None], metrics

    def _update_native_critic_only(self, batch):
        """Optional fixed-Actor calibration; no Actor/WM forward, grad or step."""
        features, target, metrics = self._native_critic_targets(batch)
        metrics.update(self._fit_critic(features, target))
        self._update_critic_target()
        self.critic_only_updates += 1
        metrics.update(actor_loss=0., actor_grad_norm=0., critic_enabled=True, finite=True,
            updates=self.updates, actor_updated=False, critic_only_updates=self.critic_only_updates,
            update_kind='native_critic_only', critic_fit_source='native_replay',
            critic_input_normalization=self.config.critic_input_normalization,
            critic_feature_dim=self.tracking.critic_feature_dim,
            critic_feature_schema_version=self.tracking.critic_feature_schema_version)
        if self.config.critic_target_mode == 'ema':
            metrics.update(critic_bootstrap_mode='ema' if self.target_critic_ready else 'online_warmup',
                critic_target_ready=self.target_critic_ready, critic_target_ema_decay=self.config.critic_target_ema_decay,
                critic_target_ema_updates=self.target_critic_ema_updates)
        upper_reward = self.tracking.reward_upper_bound()
        if upper_reward is not None and self.config.gamma < 1:
            upper_value = upper_reward / (1-self.config.gamma)
            metrics.update(surrogate_reward_upper_bound=upper_reward, discounted_value_upper_bound=upper_value,
                critic_target_upper_violation_fraction=float((target > upper_value).float().mean()),
                critic_value_upper_bound_violated=metrics['critic_value_max'] > upper_value)
        return metrics

    @torch.no_grad()
    def _evaluate_validation(self):
        """Same held-out initial states, references and noise at every probe."""
        batch = self.validation_batch
        if batch is None:
            return {}
        state = batch.get('initial_state')
        if state is None:
            state = batch['states'][:, 0]
        memory, history, reference = batch['initial_history'], batch['proprio_history'], batch['reference']
        if isinstance(reference, dict):
            reference = TrackingReference(**reference)
        modes = (self.actor.training, self.world_model.training)
        self.actor.eval(); self.world_model.eval()
        rewards, discounts, values, predictions = [], [], [], []
        bootstrap_critic = self._bootstrap_critic()
        objective = state.new_zeros(state.shape[0]); weight = torch.ones_like(objective)
        imagined_context = None if batch.get('contexts') is None else batch['contexts'][:,0].detach()
        temporal_goals = ImaginedTemporalGoals(batch) if self.sparse_actor else None
        try:
            for step in range(self.config.horizon):
                proprio, commands = self._policy_inputs(state, memory[:, -1], reference, step, temporal_goals, physics_context=imagined_context)
                history = torch.cat((history[:, :-1] if step == 0 else history[:, 1:], proprio[:, None]), 1)
                features = self._critic_features(state, reference, step,
                        action_memory=memory, proprio_history=history, physics_context=imagined_context)
                online_value = self.critic(features) if self.critic is not None else objective.new_zeros(objective.shape)
                value = bootstrap_critic(features) if bootstrap_critic is not self.critic else online_value
                values.append(value); predictions.append(online_value)
                plan = self.actor.sample(history, commands, steps=self.config.flow_steps, noise=batch['noise'][:, step], **self.sampling_options)
                verify_flow_sampling_readback(self.actor, self.config.flow_steps)
                action = plan[:, 0, self.actor.contract.state_dim:].clamp(-self.config.clip_actions, self.config.clip_actions)
                contexts = batch.get('contexts')
                context = imagined_context if self.world_model.config.collection_dynamics_adaptation else None if contexts is None else contexts[:,step]
                next_state = self.world_model(state, action, memory, context)
                contact = self.world_model.contact_logits(state, action, memory, context).sigmoid() if self.world_model.contact_head is not None else None
                reward, survival, _ = self.tracking.reward_and_survival(next_state, reference, step+1,
                    action=action, previous_action=memory[:, -1], contact_probabilities=contact)
                if reference.valid is not None:
                    valid = reference.valid[:, step+1].to(reward)
                    reward, survival = reward * valid, survival * valid
                objective = objective + weight * reward
                weight = weight * self.config.gamma * survival
                rewards.append(reward); discounts.append(self.config.gamma * survival)
                imagined_context = self.world_model.advance_context(imagined_context, action)
                memory = self.world_model.advance_history(memory, action); state = next_state
            terminal_proprio, _ = self._policy_inputs(state, memory[:, -1], reference, self.config.horizon, physics_context=imagined_context, proprio_only=temporal_goals is not None)
            terminal_history = torch.cat((history[:, 1:], terminal_proprio[:, None]), 1)
            features = self._critic_features(state, reference, self.config.horizon,
                action_memory=memory, proprio_history=terminal_history, physics_context=imagined_context)
            online_terminal = self.critic(features) if self.critic is not None else objective.new_zeros(objective.shape)
            terminal = bootstrap_critic(features) if bootstrap_critic is not self.critic else online_terminal
            values.append(terminal); predictions.append(online_terminal)
            reward_tensor, value_tensor = torch.stack(rewards, 1), torch.stack(values, 1)
            online_values = torch.stack(predictions, 1)
            targets = detached_gae(reward_tensor, value_tensor, torch.stack(discounts, 1), self.config.gae_lambda)
            result = dict(heldout_surrogate_reward_mean=float(reward_tensor.mean()),
                heldout_discounted_reward_mean=float(objective.mean()),
                heldout_bootstrap_mean=float((weight*terminal).mean()),
                heldout_value_mean=float(online_values.mean()), heldout_value_max=float(online_values.max()),
                heldout_target_mean=float(targets.mean()), heldout_target_max=float(targets.max()),
                heldout_critic_mse=float((online_values[:, :-1] - targets).square().mean()),
                heldout_fixed_initial_state_and_noise=True)
            if self.config.critic_target_mode == "ema":
                result.update(heldout_bootstrap_critic_mode="ema" if self.target_critic_ready else "online_warmup",
                    heldout_target_critic_value_mean=float(value_tensor.mean()),
                    heldout_target_critic_value_max=float(value_tensor.max()),
                    heldout_target_critic_terminal_mean=float(terminal.mean()),
                    heldout_target_critic_terminal_max=float(terminal.max()))
            return result
        finally:
            self.actor.train(modes[0]); self.world_model.train(modes[1])

    @torch.no_grad()
    def _time_batched_critic_features(self, reference, states, memories, histories, contexts):
        from holomotion.src.algo.mbrl.motion_tracking.imagination_batch import flatten_reference_windows, flatten_time

        horizon = self.config.horizon
        chunk_steps = self.config.critic_feature_chunk_steps or horizon
        batch_size = states[0].shape[0]
        result = None
        for start in range(0, horizon, chunk_steps):
            end = min(start + chunk_steps, horizon)
            window = slice(start, end)
            features = self._critic_features(
                flatten_time(states[window]), flatten_reference_windows(reference, list(range(start, end))),
                0, action_memory=flatten_time(memories[window]), proprio_history=flatten_time(histories[window]),
                physics_context=flatten_time(contexts[window]) if contexts else None,
            ).reshape(batch_size, end - start, -1)
            if end - start == horizon:
                return features
            if result is None:
                result = features.new_empty((batch_size, horizon, features.shape[-1]))
            result[:, window].copy_(features)
            del features
        return result

    def _rollout_for_update(self, batch, update_actor, *, sample_weight=1., bc_denominators=None,
                            backward_before_critic=None):
        """One graph, one frozen bootstrap snapshot; caller owns optimizer steps."""
        c = self.config
        state = batch.get('initial_state')
        if state is None:
            state = batch['states'][:, 0]
        state = state.detach()
        memory = batch['initial_history'].detach()
        history = batch['proprio_history'].detach()
        reference = batch['reference']
        if isinstance(reference, dict):
            reference = TrackingReference(**reference)
        reference.validate(state.shape[0], c.horizon + 6)
        self.tracking.assert_core_coverage(reference, require_native_core=False)
        if state.ndim != 2 or state.shape[-1] != 71:
            raise ValueError('Initial world state must be [B,71]')
        contract = self.actor.contract
        if history.shape != (state.shape[0], contract.history_steps, contract.proprio_dim):
            raise ValueError('Proprio history must include current Actor sample')
        if memory.shape != (state.shape[0], self.world_model.config.action_history_steps, 29):
            raise ValueError('Issued-action history does not match the world model')
        if not memory.shape[1]:
            raise ValueError('Actor proprioception requires previous issued action')
        bootstrap_critic = self._bootstrap_critic()
        rewards, discounts, values, critic_inputs = [], [], [], []
        reward_metrics = []
        reward_states, reward_actions, reward_previous, contacts = [], [], [], []
        feature_states, feature_memory, feature_history, feature_context = [], [], [], []
        packed_critic_features = None
        raw_actions, applied_actions, online_rollout_values = [], [], []

        @torch.no_grad()
        def append_intermediate_values(packed):
            flat = packed.flatten(0, 1)
            online = self.critic(flat).reshape(packed.shape[:2])
            bootstrap = online if bootstrap_critic is self.critic else bootstrap_critic(flat).reshape(packed.shape[:2])
            online_rollout_values.extend(online.unbind(1))
            values.extend(bootstrap.unbind(1))
        objective = state.new_zeros(state.shape[0]); weight = torch.ones_like(objective)
        imagined_context = None if batch.get('contexts') is None else batch['contexts'][:,0].detach()
        fk_stats = {}
        fk_scope = self.tracking.fk.reuse_results(stats=fk_stats, compile_compute=c.compile_rollout_fk, depth_batch_compute=c.depth_rollout_fk) if c.reuse_rollout_fk else nullcontext()
        temporal_goals = ImaginedTemporalGoals(batch) if self.sparse_actor else None
        with torch.set_grad_enabled(update_actor), frozen_parameters(
                self.world_model, self.critic, self.actor if not update_actor else None), fk_scope:
            for step in range(c.horizon):
                proprio, commands = self._policy_inputs(state, memory[:, -1], reference, step, temporal_goals, physics_context=imagined_context)
                history = torch.cat((history[:, :-1] if step == 0 else history[:, 1:], proprio[:, None]), 1)
                if c.batch_tracking_computations:
                    if self.critic is not None:
                        feature_states.append(state.detach())
                        feature_memory.append(memory.detach())
                        feature_history.append(history.detach())
                        if imagined_context is not None:
                            feature_context.append(imagined_context.detach())
                else:
                    # Intermediate values are detached targets/diagnostics only.
                    # The terminal bootstrap below keeps its input gradient.
                    with torch.set_grad_enabled(update_actor and not c.batched_rollout_values):
                        features = self._critic_features(state, reference, step,
                            action_memory=memory, proprio_history=history, physics_context=imagined_context)
                        critic_inputs.append(features.detach())
                        if not c.batched_rollout_values or self.critic is None:
                            online_value = self.critic(features) if self.critic is not None else objective.new_zeros(objective.shape)
                            value = bootstrap_critic(features) if bootstrap_critic is not self.critic else online_value
                            online_rollout_values.append(online_value.detach())
                            values.append(value.detach())
                noise = batch.get('noise')
                noise = torch.randn(state.shape[0], contract.horizon, contract.token_dim,
                                    device=state.device, dtype=state.dtype) if noise is None else noise[:, step].detach()
                plan = self.actor.sample_differentiable(history, commands, steps=c.flow_steps, noise=noise, **self.sampling_options)
                verify_flow_sampling_readback(self.actor, c.flow_steps)
                raw_action = plan[:, 0, contract.state_dim:]
                action = raw_action.clamp(-c.clip_actions, c.clip_actions)
                raw_actions.append(raw_action.detach()); applied_actions.append(action.detach())
                context = batch.get('contexts')
                context = imagined_context if self.world_model.config.collection_dynamics_adaptation else None if context is None else context[:,step].detach()
                next_state = self.world_model(state, action, memory, context)
                contact = self.world_model.contact_logits(state, action, memory, context).sigmoid() if self.world_model.contact_head is not None else None
                if c.batch_tracking_computations:
                    reward_states.append(next_state)
                    reward_actions.append(action)
                    reward_previous.append(memory[:, -1])
                    if contact is not None:
                        contacts.append(contact)
                else:
                    reward, survival, metrics = self.tracking.reward_and_survival(
                        next_state, reference, step + 1, action=action, previous_action=memory[:, -1], contact_probabilities=contact)
                    if reference.valid is not None:
                        valid = reference.valid[:, step + 1].to(reward)
                        reward, survival = reward * valid, survival * valid
                    objective = objective + weight * reward
                    discount = c.gamma * survival
                    weight = weight * discount
                    rewards.append(reward.detach()); discounts.append(discount.detach()); reward_metrics.append(metrics)
                state = next_state
                imagined_context = self.world_model.advance_context(imagined_context, action)
                memory = self.world_model.advance_history(memory, action)
            if c.batch_tracking_computations:
                from holomotion.src.algo.mbrl.motion_tracking.imagination_batch import flatten_reference_windows, flatten_time
                batch_size = state.shape[0]
                reward_reference = flatten_reference_windows(reference, list(range(1, c.horizon + 1)))
                all_reward, all_survival, all_metrics = self.tracking.reward_and_survival(
                    flatten_time(reward_states), reward_reference, 0,
                    action=flatten_time(reward_actions), previous_action=flatten_time(reward_previous),
                    contact_probabilities=flatten_time(contacts) if contacts else None)
                all_reward = all_reward.reshape(batch_size, c.horizon)
                all_survival = all_survival.reshape(batch_size, c.horizon)
                if reference.valid is not None:
                    valid = reference.valid[:, 1:c.horizon + 1].to(all_reward)
                    all_reward, all_survival = all_reward * valid, all_survival * valid
                all_metrics = {key: value.reshape(batch_size, c.horizon, *value.shape[1:])
                               for key, value in all_metrics.items()}
                # Keep the original temporal multiplication/accumulation order.
                for step in range(c.horizon):
                    reward, survival = all_reward[:, step], all_survival[:, step]
                    objective = objective + weight * reward
                    discount = c.gamma * survival
                    weight = weight * discount
                    rewards.append(reward.detach()); discounts.append(discount.detach())
                    reward_metrics.append({key: value[:, step] for key, value in all_metrics.items()})
                if self.critic is not None and backward_before_critic is None:
                    packed_critic_features = self._time_batched_critic_features(
                        reference, feature_states, feature_memory, feature_history, feature_context)
            if c.batched_rollout_values and self.critic is not None and backward_before_critic is None:
                if packed_critic_features is None:
                    packed_critic_features = torch.stack(critic_inputs, 1)
                append_intermediate_values(packed_critic_features)
            terminal_proprio, _ = self._policy_inputs(state, memory[:, -1], reference, c.horizon, physics_context=imagined_context, proprio_only=temporal_goals is not None)
            terminal_history = torch.cat((history[:, 1:], terminal_proprio[:, None]), 1)
            terminal_features = self._critic_features(state, reference, c.horizon,
                action_memory=memory, proprio_history=terminal_history, physics_context=imagined_context)
            online_terminal_value = self.critic(terminal_features) if self.critic is not None else objective.new_zeros(objective.shape)
            terminal_value = bootstrap_critic(terminal_features) if bootstrap_critic is not self.critic else online_terminal_value
            reward_objective = objective
            bootstrap_objective = weight * terminal_value
            objective = reward_objective + bootstrap_objective
            # The return objective uses only reward plus terminal value.
            actor_loss = -objective.mean() * sample_weight
        if backward_before_critic is not None:
            # Drop the Actor graph's saved activations before the detached Critic FK.
            # Both the terminal and intermediate values use the same Critic weights.
            backward_before_critic(actor_loss)
            critic_fk_stats = {}
            critic_fk_scope = self.tracking.fk.reuse_results(
                stats=critic_fk_stats, compile_compute=c.compile_rollout_fk,
                depth_batch_compute=c.depth_rollout_fk) if c.reuse_rollout_fk else nullcontext()
            with critic_fk_scope:
                packed_critic_features = self._time_batched_critic_features(
                    reference, feature_states, feature_memory, feature_history, feature_context)
            append_intermediate_values(packed_critic_features)
            for key, value in critic_fk_stats.items():
                fk_stats[key] = fk_stats.get(key, 0) + value
        online_rollout_values.append(online_terminal_value.detach())
        values.append(terminal_value.detach())
        critic_rollout = None if self.critic is None else dict(
            rewards=torch.stack(rewards, 1), values=torch.stack(values, 1), discounts=torch.stack(discounts, 1))
        # All returned diagnostics/critic data are detached. Only loss retains
        # this microbatch graph, and the caller deletes it after backward.
        metrics = dict(actor_loss=actor_loss.detach(),
            imagined_objective=objective.detach().mean(),
            imagined_reward_per_step=torch.stack(rewards).mean(),
            survival_mean=torch.stack(discounts).mean() / c.gamma,
            surrogate_reward_objective_mean=reward_objective.detach().mean(),
            terminal_bootstrap_mean=bootstrap_objective.detach().mean(),
            terminal_value_mean=terminal_value.detach().mean(),
            terminal_value_max=terminal_value.detach().max(),
            _bootstrap_abs_mean=bootstrap_objective.detach().abs().mean(),
            _surrogate_abs_mean=reward_objective.detach().abs().mean(),
            raw_action_abs_max=torch.stack(raw_actions).abs().max(),
            applied_action_abs_max=torch.stack(applied_actions).abs().max(),
            action_clip_fraction=(torch.stack(raw_actions).abs() > c.clip_actions).float().mean())
        if c.reuse_rollout_fk:
            metrics.update({f'fk_{key}_per_rollout': state.new_full((), value) for key, value in fk_stats.items()})
        if c.critic_target_mode == 'ema':
            online_values, bootstrap_values = torch.stack(online_rollout_values, 1), torch.stack(values, 1)
            metrics.update(online_rollout_value_mean=online_values.mean(), online_rollout_value_max=online_values.max(),
                online_terminal_value_mean=online_terminal_value.detach().mean(),
                online_terminal_value_max=online_terminal_value.detach().max(),
                target_critic_rollout_value_mean=bootstrap_values.mean(), target_critic_rollout_value_max=bootstrap_values.max(),
                target_critic_terminal_value_mean=terminal_value.detach().mean(),
                target_critic_terminal_value_max=terminal_value.detach().max())
        upper_reward = self.tracking.reward_upper_bound()
        if upper_reward is not None and c.gamma < 1:
            upper_value = upper_reward / (1-c.gamma)
            metrics.update(terminal_value_upper_violation_fraction=(terminal_value.detach() > upper_value).float().mean())
        for key in reward_metrics[0]:
            metrics[key] = torch.stack([row[key].detach().float().mean() for row in reward_metrics]).mean()
        if packed_critic_features is None and self.critic is not None:
            packed_critic_features = torch.stack(critic_inputs, 1)
        return actor_loss, packed_critic_features, critic_rollout, metrics

    def _bc_accumulation_denominators(self, batches):
        """Compatibility hook for old execution probes; no BC loss remains."""
        return None

    def _reduce_accumulated_metrics(self, metrics):
        if self.config.actor_accumulation_steps == 1 or not (self.distributed.is_available() and self.distributed.is_initialized()):
            return metrics
        # Native ranks use equal logical sample counts. Microbatch sizes within
        # a rank may differ; they were already weighted by their sample counts.
        world = self.distributed.get_world_size()
        for maximum in (False, True):
            names = [key for key in metrics if key.endswith('_max') == maximum]
            if names:
                values = torch.stack([metrics[key] for key in names])
                self.distributed.all_reduce(values, op=self.distributed.ReduceOp.MAX if maximum else self.distributed.ReduceOp.SUM)
                if not maximum:
                    values /= world
                metrics.update(zip(names, values.unbind()))
        return metrics

    def update(self, batch, *, update_actor=True, cold_anchor_batch=None, native_critic_batch=None, force_validation=False):
        """One logical update; each graph is freed before the next microbatch.

        With actor_accumulation_steps > 1, supply that many independently sampled
        replay batches. All use unchanged Actor/WM/Critic snapshots. No optimizer
        step occurs until every rollout/loss/gradient is finite on every rank.
        """
        if cold_anchor_batch is not None:
            raise ValueError('Frozen BC policy constraints were removed; cold_anchor_batch is unsupported')
        defer_checks = self.defer_rollout_tensor_checks
        if type(defer_checks) is not bool:
            raise ValueError('defer_rollout_tensor_checks must be boolean')
        if defer_checks and getattr(self, '_rollout_graph', None) is not None:
            raise ValueError('Deferred eager checks cannot be combined with a rollout CUDA graph')
        if type(force_validation) is not bool:
            raise ValueError('force_validation must be boolean')
        if type(update_actor) is not bool or (not update_actor and self.critic is None):
            raise ValueError('Critic-only updates require a Critic and boolean update_actor')
        c = self.config
        rollout_graph = getattr(self, '_rollout_graph', None)
        postpone_critic = c.defer_critic_features and update_actor
        if postpone_critic and (defer_checks or rollout_graph is not None):
            raise ValueError('Critic feature deferral requires eager rollout without deferred tensor checks')
        if c.critic_fit_source == 'native_replay' and not update_actor:
            return self._update_native_critic_only(native_critic_batch)
        batches = (batch,) if isinstance(batch, dict) else tuple(batch)
        if len(batches) != c.actor_accumulation_steps or any(not isinstance(item, dict) for item in batches):
            raise ValueError('Provide exactly actor_accumulation_steps replay microbatches')
        counts = [item['initial_state'].shape[0] if item.get('initial_state') is not None else item['states'].shape[0] for item in batches]
        total = sum(counts)
        if min(counts) < 1 or (self.critic is not None and total * c.horizon < c.critic_minibatches):
            raise ValueError('Rollout does not contain enough critic samples for configured minibatches')
        if c.actor_accumulation_steps > 1 and self.distributed.is_available() and self.distributed.is_initialized():
            bounds = next(self.actor.parameters()).new_tensor([total, -total], dtype=torch.int64)
            self.distributed.all_reduce(bounds, op=self.distributed.ReduceOp.MAX)
            if int(bounds[0]) != -int(bounds[1]):
                raise ValueError('Distributed accumulation requires equal logical sample counts per rank')
        bc_denominators = self._bc_accumulation_denominators(batches)
        self._prepare_critic_target(update_actor)
        actor_mode, wm_mode = self.actor.training, self.world_model.training
        self.actor.eval(); self.world_model.eval()
        self.actor_optimizer.zero_grad(set_to_none=True)
        if self.critic_optimizer is not None:
            self.critic_optimizer.zero_grad(set_to_none=True)
        aggregate, critic_inputs, critic_rollouts = {}, [], []
        deferred_check_count = 0
        profile = self.updates < getattr(self, 'profile_updates', 0)
        timings = {}
        def stamp(name=None):
            if not profile:
                return
            if next(self.actor.parameters()).is_cuda:
                torch.cuda.synchronize(next(self.actor.parameters()).device)
            now = time.monotonic()
            if name is not None:
                timings[name] = timings.get(name, 0.) + now - stamp.previous
            stamp.previous = now

        def backward_actor(loss):
            if not self._finite((loss,), ()):
                raise FloatingPointError('Non-finite imagined rollout; no Actor optimizer step')
            if update_actor:
                loss.backward()
            stamp("profile_rollout_backward_seconds")

        def backward_before_critic(loss):
            stamp("profile_rollout_forward_seconds")
            backward_actor(loss)

        stamp()
        try:
            native_fit = None
            if c.critic_fit_source == 'native_replay':
                native_fit = self._native_critic_targets(native_critic_batch)
            graphed = None
            if update_actor and rollout_graph is not None:
                from holomotion.src.algo.mbrl.runtime.rollout_cuda_graph import rollout_noise
                prepared = rollout_noise(self, batches)
                graphed = rollout_graph.replay(prepared, bc_denominators)
                stamp("profile_graphed_rollout_forward_backward_seconds")
            for index, (microbatch, count) in enumerate(zip(batches, counts)):
                weight = count / total
                stamp("profile_setup_seconds")
                if graphed is None:
                    if defer_checks:
                        from holomotion.src.utils.tensor_checks import DeferredTensorChecks
                        checks = DeferredTensorChecks()
                        # Only scalar arithmetic assertions are collected.
                        # Python shape/dtype/name/index guards still execute
                        # immediately. No capture constants/custom derivatives
                        # are activated by this context.
                        with checks.collect():
                            loss, features, critic_rollout, metrics = self._rollout_for_update(
                                microbatch, update_actor, sample_weight=weight,
                                bc_denominators=bc_denominators)
                    elif postpone_critic:
                        loss, features, critic_rollout, metrics = self._rollout_for_update(
                            microbatch, update_actor, sample_weight=weight, bc_denominators=bc_denominators,
                            backward_before_critic=backward_before_critic)
                    else:
                        loss, features, critic_rollout, metrics = self._rollout_for_update(microbatch, update_actor,
                            sample_weight=weight, bc_denominators=bc_denominators)
                    if postpone_critic:
                        stamp("profile_deferred_critic_seconds")
                    else:
                        stamp("profile_rollout_forward_seconds")
                        if defer_checks:
                            deferred_check_count += len(checks.conditions)
                            checks.validate(self.distributed, device=next(self.actor.parameters()).device)
                            del checks
                            stamp("profile_rollout_checks_seconds")
                        backward_actor(loss)
                else:
                    loss, features, critic_rollout, metrics = graphed[index]
                if self.critic is not None:
                    critic_inputs.append(features); critic_rollouts.append(critic_rollout)
                for name, value in metrics.items():
                    if name not in aggregate:
                        aggregate[name] = value if name == 'actor_loss' or name.endswith('_max') else value * weight
                    elif name.endswith('_max'):
                        aggregate[name] = torch.maximum(aggregate[name], value)
                    else:
                        aggregate[name] += value if name == 'actor_loss' else value * weight
                del loss, features, critic_rollout, metrics
            # One fixed TD(lambda) target snapshot for the full logical batch.
            target = None
            if self.critic is not None:
                target = native_fit[1] if native_fit is not None else detached_gae(*(torch.cat([row[key] for row in critic_rollouts], 0)
                    for key in ('rewards', 'values', 'discounts')), c.gae_lambda)
            # Exactly one gradient average/clip/Adam per complete logical update.
            if update_actor:
                synchronize_gradients(self.actor, self.distributed)
            if not self._finite((aggregate['actor_loss'],) + (() if target is None else (target,)), (self.actor,) if update_actor else ()):
                raise FloatingPointError('Non-finite imagined rollout; no Actor optimizer step')
            actor_grad = next(self.actor.parameters()).new_zeros(())
            if update_actor:
                actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), c.max_grad_norm)
                if c.actor_coordinate_grad_clip is not None:
                    nn.utils.clip_grad_value_(self.actor.parameters(), c.actor_coordinate_grad_clip)
                self.actor_optimizer.step()
            stamp("profile_actor_optimizer_seconds")
            critic_metrics = dict(critic_loss=0., critic_grad_norm=0., critic_fit_steps=0)
            if self.critic is not None:
                if native_fit is not None:
                    features = native_fit[0]
                else:
                    features = critic_inputs[0] if len(critic_inputs) == 1 else torch.cat(critic_inputs, 0)
                critic_metrics = self._fit_critic(features, target)
                self._update_critic_target()
            stamp("profile_critic_fit_seconds")
            if update_actor:
                self.updates += 1
            else:
                self.critic_only_updates += 1
            aggregate = self._reduce_accumulated_metrics(aggregate)
            bootstrap_abs, reward_abs = aggregate.pop('_bootstrap_abs_mean'), aggregate.pop('_surrogate_abs_mean')
            aggregate['bootstrap_abs_fraction'] = bootstrap_abs / (bootstrap_abs + reward_abs).clamp_min(1e-12)
            metrics = {key: float(value) for key, value in aggregate.items()}
            if native_fit is not None:
                metrics.update(native_fit[2], critic_fit_source='native_replay')
            metrics.update(actor_grad_norm=float(actor_grad), critic_enabled=c.critic_enabled, finite=True,
                updates=self.updates, actor_updated=update_actor, critic_only_updates=self.critic_only_updates,
                update_kind='actor_critic' if update_actor else 'critic_only',
                critic_input_normalization=c.critic_input_normalization,
                critic_fit_source=c.critic_fit_source,
                critic_target_kind="imagined_lambda_return" if c.critic_fit_source == "imagined" else "real_nstep",
                critic_feature_dim=self.tracking.critic_feature_dim,
                critic_feature_schema_version=self.tracking.critic_feature_schema_version)
            metrics.update(critic_metrics)
            if defer_checks:
                metrics.update(deferred_rollout_checks=True,
                               deferred_rollout_check_count=deferred_check_count)
            if c.critic_target_mode == 'ema':
                metrics.update(critic_bootstrap_mode='ema' if self.target_critic_ready else 'online_warmup',
                    critic_target_ready=self.target_critic_ready, critic_target_ema_decay=c.critic_target_ema_decay,
                    critic_target_ema_updates=self.target_critic_ema_updates,
                    critic_target_initialized_after_critic_only_updates=self.target_initialized_after_critic_only_updates,
                    critic_target_value_timing='rollout before online fit and parameter EMA')
            upper_reward = self.tracking.reward_upper_bound()
            if upper_reward is not None and c.gamma < 1:
                upper_value = upper_reward / (1-c.gamma)
                metrics.update(surrogate_reward_upper_bound=upper_reward, discounted_value_upper_bound=upper_value,
                    critic_target_upper_violation_fraction=0. if target is None else float((target > upper_value).float().mean()),
                    critic_value_upper_bound_violated=metrics.get('critic_value_max', 0.) > upper_value)
            if c.actor_accumulation_steps > 1:
                world = self.distributed.get_world_size() if self.distributed.is_available() and self.distributed.is_initialized() else 1
                metrics.update(actor_accumulation_steps=c.actor_accumulation_steps,
                    actor_microbatch_size_min=min(counts), actor_microbatch_size_max=max(counts),
                    actor_effective_batch_local=total, actor_effective_batch_global=total * world)
            stamp("profile_metrics_seconds")
            probe_counter = self.updates if update_actor else self.critic_only_updates
            if c.validation_every > 0 and self.validation_batch is not None and (force_validation or probe_counter == 1 or probe_counter % c.validation_every == 0):
                metrics.update(self._evaluate_validation())
            metrics['fixed_initial_validation_executed'] = (c.validation_every > 0
                and self.validation_batch is not None
                and (force_validation or probe_counter == 1 or probe_counter % c.validation_every == 0))
            stamp("profile_actor_validation_seconds")
            metrics.update(timings)
            return metrics
        except BaseException:
            self.actor_optimizer.zero_grad(set_to_none=True)
            raise
        finally:
            self.actor.train(actor_mode); self.world_model.train(wm_mode)

    def critic_feature_spec(self):
        spec = deepcopy(self.tracking.critic_feature_spec())
        if self.critic is not None:
            normalization = self.critic.normalization_spec()
            spec['input_normalization'] = {key: value for key, value in normalization.items() if key != 'count'}
        return spec

    def state_dict(self):
        return {'config': asdict(self.config), 'updates': self.updates,
                'critic_only_updates': self.critic_only_updates,
                'critic_target_spec': self.critic_target_spec(),
                'critic_target': None if self.target_critic is None else self.target_critic.state_dict(),
                'critic_normalization_spec': None if self.critic is None else self.critic.normalization_spec(),
                'critic_feature_spec': self.critic_feature_spec(),
                'bc_policy_regularizers_removed': True,
                'actor_optimizer': self.actor_optimizer.state_dict(),
                'critic': None if self.critic is None else self.critic.state_dict(),
                'critic_optimizer': None if self.critic_optimizer is None else self.critic_optimizer.state_dict()}

    def load_state_dict(self, state, *, runtime_overrides=(), remove_bc_policy_regularizers=False):
        if self.critic is not None:
            saved_norm = state.get('critic_normalization_spec')
            expected_norm = self.critic.normalization_spec()
            if saved_norm is None or any(saved_norm.get(key) != expected_norm[key] for key in
                    ('schema', 'mode', 'feature_dim', 'minimum_scale', 'constant_variance_threshold', 'constant_scale')):
                raise ValueError('Incompatible Critic input normalization schema; start a fresh Critic')
            expected = self.critic_feature_spec()
            saved = state.get('critic_feature_spec')
            if saved != expected:
                legacy_width = None
                for name, value in (state.get('critic') or {}).items():
                    if name == 'network.0.weight':
                        legacy_width = int(value.shape[1])
                saved_width = saved.get('feature_dim') if isinstance(saved, dict) else legacy_width
                raise ValueError(f'Incompatible Critic feature schema: saved input dimension '
                    f'{saved_width or "legacy/unspecified"}, expected {expected["feature_dim"]} '
                    f'(schema version {expected["version"]}). Start a fresh Critic; Actor loading is unchanged.')
        saved_config = dict(state['config'])
        if type(remove_bc_policy_regularizers) is not bool:
            raise ValueError('remove_bc_policy_regularizers must be boolean')
        legacy_regularizers = {name: saved_config.get(name, 0.)
                               for name in ('bc_coef', 'anchor_coef', 'cold_anchor_coef')}
        if any(value != 0 for value in legacy_regularizers.values()) and not remove_bc_policy_regularizers:
            raise ValueError('Legacy BC policy constraints require explicit removal migration')
        saved_config.update(bc_coef=0., anchor_coef=0., cold_anchor_coef=0.)
        self.bc_regularizer_migration = dict(explicit=remove_bc_policy_regularizers,
            former_coefficients=legacy_regularizers,
            discarded_reference_weights='anchor_actor' in state)
        saved_config['flow_steps'] = validate_flow_steps(saved_config.get('flow_steps', 8))
        # Old default checkpoints predate target fields; only the disabled mode can resume them.
        saved_config.setdefault('compile_rollout_fk', False)
        saved_config.setdefault('depth_rollout_fk', False)
        saved_config.setdefault('reuse_rollout_fk', False)
        saved_config.setdefault('batched_rollout_values', False)
        saved_config.setdefault('batch_tracking_computations', False)
        saved_config.setdefault('critic_feature_chunk_steps', 0)
        saved_config.setdefault('defer_critic_features', False)
        saved_config.setdefault('critic_fit_source', 'imagined')
        saved_config.setdefault('cold_anchor_coef', 0.)
        saved_config.setdefault('optimizer_backend', 'adam')
        saved_config.setdefault('actor_accumulation_steps', 1)
        saved_config.setdefault('critic_target_mode', 'none')
        saved_config.setdefault('critic_target_ema_decay', .995)
        saved_config.setdefault('critic_hidden_layer_norm', False)
        if type(saved_config['critic_hidden_layer_norm']) is not bool:
            raise ValueError('Saved critic_hidden_layer_norm must be boolean')
        if saved_config['critic_hidden_layer_norm'] != self.config.critic_hidden_layer_norm:
            raise ValueError('Critic hidden LayerNorm configuration differs from saved state')
        # Old checkpoints use the legacy Actor optimizer defaults. Canonicalize
        # JSON beta lists without changing an explicitly injected optimizer.
        actor_options = MBRLConfig(
            actor_adam_betas=saved_config.get('actor_adam_betas', (.9, .999)),
            actor_coordinate_grad_clip=saved_config.get('actor_coordinate_grad_clip'),
            cold_anchor_coef=saved_config['cold_anchor_coef'])
        saved_config.update(actor_adam_betas=actor_options.actor_adam_betas,
                            actor_coordinate_grad_clip=actor_options.actor_coordinate_grad_clip,
                            cold_anchor_coef=actor_options.cold_anchor_coef)
        allowed = {'validation_every', 'batch_tracking_computations', 'critic_feature_chunk_steps', 'defer_critic_features', 'batched_rollout_values', 'reuse_rollout_fk', 'compile_rollout_fk', 'depth_rollout_fk', 'actor_accumulation_steps'}
        if set(runtime_overrides) - allowed:
            raise ValueError('Only validated runtime options may differ on resume')
        current_config = asdict(self.config)
        for key in runtime_overrides:
            saved_config[key] = current_config[key]
        if saved_config != current_config:
            raise ValueError('Model-Based RL trainer configuration differs from saved state')
        target_spec = state.get('critic_target_spec')
        if target_spec is None:
            if self.config.critic_target_mode != "none" or state.get('critic_target') is not None:
                raise ValueError('EMA resume requires its saved target state and configuration')
        else:
            if any(target_spec.get(key) != self.critic_target_spec()[key] for key in ('schema','mode','ema_decay')):
                raise ValueError('Incompatible EMA Critic target configuration')
            if type(target_spec.get('ready')) is not bool:
                raise ValueError('Saved EMA target ready flag must be boolean')
            ready = target_spec['ready']
            saved_target = state.get('critic_target')
            if ready != (saved_target is not None) or (ready and self.config.critic_target_mode != 'ema'):
                raise ValueError('Saved EMA target ready/state mismatch')
            if self.config.critic_target_mode == 'ema' and int(state['updates']) > 0 and not ready:
                raise ValueError('EMA Actor checkpoint is missing its activated target')
            if type(target_spec.get('ema_updates')) is not int or target_spec['ema_updates'] < 0:
                raise ValueError('Invalid saved target EMA update counter')
            if ready and (type(target_spec.get('initialized_after_critic_only_updates')) is not int
                          or target_spec['initialized_after_critic_only_updates'] < 0):
                raise ValueError('Saved target activation warmup counter is invalid')
        self.actor_optimizer.load_state_dict(state['actor_optimizer'])
        if self.critic is not None:
            self.critic.load_state_dict(state['critic'])
            if float(self.critic.normalizer_count) != float(saved_norm['count']):
                raise ValueError('Critic normalizer count differs from saved input schema')
            if self.critic.input_normalization == 'replay_frozen' and (not bool(self.critic.normalizer_count > 0)
                    or not bool(torch.isfinite(self.critic.input_mean).all())
                    or not bool(torch.isfinite(self.critic.input_scale).all() & (self.critic.input_scale > 0).all())):
                raise ValueError('Saved Critic replay normalization is unfitted or invalid')
            self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        if target_spec is not None:
            self.target_critic_ready = target_spec['ready']
            self.target_critic_ema_updates = target_spec['ema_updates']
            self.target_initialized_after_critic_only_updates = target_spec['initialized_after_critic_only_updates']
            self.target_critic = None
            if self.target_critic_ready:
                self.target_critic = deepcopy(self.critic).eval().requires_grad_(False)
                self.target_critic.load_state_dict(state['critic_target'])
                for name, buffer in self.target_critic.named_buffers():
                    if not torch.equal(buffer, dict(self.critic.named_buffers())[name]):
                        raise ValueError('Saved EMA target RMS buffers differ from online Critic')
                for parameter in self.target_critic.parameters():
                    parameter.grad = None
        self.updates = int(state['updates'])
        self.critic_only_updates = int(state.get('critic_only_updates', 0))
