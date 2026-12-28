"""Collect real simulator transitions from an existing MJLab tracking task."""

from holomotion.src.algo.mbrl.policy.native_critic_training import update_native_critic_normalizer

import hashlib
import math
import os
import time

import torch
from holomotion.src.env.mjlab.components.observation_snapshot import native_actor_inputs_from_snapshot

from holomotion.src.algo.mbrl.config import contact_prediction_requested
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.policies.flow.dit import validate_flow_steps
from holomotion.src.models.policies.flow.dit import verify_flow_sampling_readback
from holomotion.src.algo.mbrl.runtime.reporting import RuntimeReporter


def real_state71(env):
    """Read world link-origin twist, never MuJoCo free-joint local qvel."""
    robot = env.runtime.adapter.read()
    twist = env.runtime.adapter.root_link_velocity_from_qpos_qvel()
    return torch.cat((robot.root_pos_w - robot.env_origins, robot.root_quat_wxyz,
                      twist, robot.joint_pos, robot.joint_vel), -1).clone()




class ShortStepProfiler:
    def __init__(self, steps, device):
        self.limit, self.device = int(steps), torch.device(device)
        self.samples = {}
        self.vector_steps = 0

    def timed(self, name, function):
        enabled = self.vector_steps < self.limit
        if enabled and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        result = function()
        if enabled and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if enabled:
            self.samples.setdefault(name, []).append(time.perf_counter() - started)
        return result

    def report(self):
        return {name: dict(samples=len(values), mean_seconds=sum(values) / len(values),
            min_seconds=min(values), max_seconds=max(values)) for name, values in self.samples.items()}


class CollectionActionNoise:
    """Independent exploration in issued normalized-action units, collection only."""
    def __init__(self, std, device, seed):
        self.std,self.seed=float(std),int(seed)
        self.generator=torch.Generator(device=device).manual_seed(self.seed)
        self.stats=torch.zeros(7,29,dtype=torch.float64,device=device)
        self.samples,self.total_samples=0,0

    def begin_cycle(self):
        self.stats.zero_();self.samples=0  # Keep the private random stream across cycles.

    @torch.no_grad()
    def apply(self, clean, clip):
        noise=torch.randn(clean.shape,device=clean.device,dtype=clean.dtype,generator=self.generator)*self.std
        noisy=clean+noise
        executed=noisy.clamp(-clip,clip)
        delta=executed-clean.clamp(-clip,clip)
        values,applied=noise.reshape(-1,29).double(),delta.reshape(-1,29).double()
        self.stats[0].add_(values.sum(0));self.stats[1].add_(values.square().sum(0))
        self.stats[2].add_(applied.sum(0));self.stats[3].add_(applied.square().sum(0))
        for index,value in ((4,values.abs().amax(0)),(5,applied.abs().amax(0)),(6,clean.reshape(-1,29).abs().amax(0))):
            self.stats[index].copy_(torch.maximum(self.stats[index],value))
        self.samples+=len(values);self.total_samples+=len(values)
        return noisy,executed

    def report(self):
        count=max(1,self.samples);values=self.stats.detach().cpu()
        mean=values[0]/count;std=(values[1]/count-mean.square()).clamp_min(0).sqrt()
        applied_mean=values[2]/count;applied_std=(values[3]/count-applied_mean.square()).clamp_min(0).sqrt()
        return dict(enabled=True,requested_std=self.std,units='issued normalized action; before native clip',
            private_seed=self.seed,device=str(self.stats.device),cycle_samples=self.samples,stream_samples_total=self.total_samples,
            raw_noise_mean_by_joint=mean.tolist(),raw_noise_std_by_joint=std.tolist(),raw_noise_abs_max_by_joint=values[4].tolist(),
            applied_delta_mean_by_joint=applied_mean.tolist(),applied_delta_std_by_joint=applied_std.tolist(),
            applied_delta_abs_max_by_joint=values[5].tolist(),clean_actor_abs_max_by_joint=values[6].tolist(),
            applied_delta='clip(clean Actor + independent noise) - clip(clean Actor)',
            physical_replay_memory='same clipped noisy issued action; native delay targets derived by unchanged runtime',
            bc_replay_target='same noisy/clipped issued action in replay.actions; no clean or teacher label added',
            extra_actor_imagination_action_noise=False,heldout_split='none; all environments supply learning and diagnostic resamples',
            contains_action_payload=False,contains_network_weights=False)


def collection_action_noise(spec, device):
    std=spec.get('collection_action_noise_std',0.)
    if isinstance(std,bool) or not isinstance(std,(int,float)) or not math.isfinite(std) or std<0:
        raise ValueError('collection_action_noise_std must be finite and nonnegative')
    if std==0:return None  # Exact old path: no generator, tensors or random draws.
    seed=int(spec.get('seed',20261101))+int(os.environ.get('RANK','0'))+31847
    return CollectionActionNoise(std,device,seed)


def collection_statistics_from_ppo(window):
    """Expose native PPO's existing raw-denominator window, without redefining episodes."""
    return dict(
        collected=window["environment_steps"],
        episodes_terminated=window["completed_episodes"],
        reference_resets=window["clip_realign_count"],
        real_reward_per_transition=window["reward_per_step_mean"],
        real_completed_episode_return_mean=window["completed_episode_return_mean"],
        real_completed_episode_length_mean=window["completed_episode_length_steps_mean"],
        real_completed_episode_length_observations=window["completed_episodes"],
        ppo_failure_count=window["failure_count"],
        ppo_timeout_count=window["timeout_count"],
        ppo_completed_episode_reward_per_step_mean=window["completed_episode_reward_per_step_mean"])




def restore_explicit_reference_sampling(config, dataset):
    """Restore data sampling after physical defaults, without changing physics."""
    if not dataset.get("source_probabilities"):
        return
    from copy import deepcopy
    from omegaconf import open_dict
    from holomotion.src.data.rollout.reference_selection import dataset_source_probabilities
    strategy = dataset.get("sampling_strategy", "uniform")
    if strategy not in {"uniform", "source_adaptive"}:
        raise ValueError("Unsupported explicit source sampling strategy")
    priors = dataset_source_probabilities(dataset)
    with open_dict(config):
        for motion in (config.robot.motion, config.env.config.robot.motion):
            motion.sampling_strategy = strategy
            motion.source_sampling.probabilities = priors
            if dataset.get("source_adaptive") is not None:
                motion.source_adaptive = deepcopy(dataset["source_adaptive"])


class NativeSourceSamplerCollective:
    """Existing sampler synchronization interface backed by torch.distributed."""
    def __init__(self, distributed):
        self.distributed = distributed
        self.num_processes = (distributed.get_world_size()
            if distributed.is_available() and distributed.is_initialized() else 1)

    def gather(self, value):
        if self.num_processes == 1:
            return value
        gathered = [torch.empty_like(value) for _ in range(self.num_processes)]
        self.distributed.all_gather(gathered, value.contiguous())
        return torch.cat(gathered, dim=0)


def source_sampler_receipt(cache, *, motion_config):
    """Small opt-in evidence; excludes rank-local selection counters."""
    from omegaconf import OmegaConf
    controller = cache.adaptive_controller
    weights = controller.window_weights.detach().cpu().contiguous()
    return dict(actual_sampling_strategy=str(motion_config.sampling_strategy),
        actual_source_priors=dict(motion_config.source_sampling.probabilities),
        actual_source_adaptive=OmegaConf.to_container(motion_config.source_adaptive, resolve=True),
        actual_cache_sampling_kind=cache.adaptive_sampling_kind,
        identity=controller.identity, version=controller.version,
        statistics_round=controller.round, swap_index=cache.swap_index,
        source_names=list(controller.source_names),
        source_probabilities=controller.source_probabilities.tolist(),
        window_weights_sha256=hashlib.sha256(weights.numpy().tobytes()).hexdigest(),
        metrics=controller.metrics())


class NativeCollector:
    def __init__(self, env, actor, tracking, replay, spec, report):
        self.env, self.actor, self.tracking, self.replay = env, actor, tracking, replay
        self.spec, self.report = spec, report
        self.low_return_sampler = None
        low_return = spec.get('low_return_sampling', {})
        if type(low_return.get('enabled', False)) is not bool:
            raise ValueError('low_return_sampling.enabled must be boolean')
        if low_return.get('enabled', False):
            from holomotion.src.data.reference.sampling.low_return import LowReturnSampler
            from holomotion.src.data.reference.sampling.low_return import real_reward_upper_bound
            maximum = real_reward_upper_bound(env.lifecycle.reward_specs, env.runtime.policy_dt)
            self.low_return_sampler = LowReturnSampler(env.cache, low_return, env.num_envs,
                maximum, env.command.n_future_frames, env.device)
            env.command.low_return_sampler = self.low_return_sampler
        self.source_sampler_collective = None
        self.source_sampler_report = None
        if getattr(getattr(getattr(env, 'command', None), '_motion_cache', None), 'adaptive_sampling_enabled', False):
            self.source_sampler_collective = NativeSourceSamplerCollective(torch.distributed)
        if replay.contact_body_names and not contact_prediction_requested(spec):
            raise ValueError('Contact label replay requires explicitly enabled legacy prediction')
        self.flow_steps = validate_flow_steps(spec.get('flow_steps', 8))
        self.device = env.device
        self.count = env.num_envs
        self.action_noise=collection_action_noise(spec,self.device)
        self.observation_noise_source = spec.get("observation_noise_source", "none")
        if self.observation_noise_source not in ("none", "saved_native"):
            raise ValueError("observation_noise_source must be none or saved_native")
        self.physics_context = None
        if spec.get("wm_reference_semantics", False):
            from holomotion.src.algo.mbrl.collection.physics_context import MeasuredPhysicsContext33
            from holomotion.src.algo.mbrl.collection.dynamics_context import MeasuredCollectionContext
            context_class = MeasuredCollectionContext if spec.get('wm_collection_dynamics_adaptation', False) else MeasuredPhysicsContext33
            self.physics_context = context_class(env.runtime)
        self.reference_frames = max(int(spec.get("horizon", 4)), int(spec.get("wm_horizon", 4))) + 6
        self.temporal_plan = None
        sparse_actor = getattr(getattr(actor, "config", None), "architecture", None) == "sparse_moe_flow"
        if sparse_actor:
            from holomotion.src.core.representation.sparse_goals import MAX_TARGET_OFFSET
            from holomotion.src.data.reference.temporal_goals import TemporalGoalPlan
            if replay.reference_store is None:
                raise ValueError("Sparse Model-Based RL requires indexed reference replay")
            self.temporal_plan = TemporalGoalPlan(self.count, device=self.device,
                seed=int(spec.get("seed", 20261101)) + int(os.environ.get("RANK", "0")),
                policy_hz=actor.contract.policy_hz,
                target_profile_probabilities=spec["sparse_target_profile_probabilities"],
                localization_noise_m=spec["sparse_localization_noise_m"])
            self.reference_frames = max(self.reference_frames, int(spec.get("horizon", 4)) + MAX_TARGET_OFFSET)
        self.history = torch.zeros(self.count, actor.contract.history_steps, actor.contract.proprio_dim, device=self.device)
        self.age = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.action_history = torch.zeros(self.count, 2, actor.contract.num_actions, device=self.device)
        self.profiler = ShortStepProfiler(spec.get("profile_steps", 0), self.device)
        self.link_ids = torch.tensor([list(env.observation.fk.body_names).index(name)
                                     for name in actor.contract.link_names], device=self.device)
        self.reward_link_ids = torch.tensor([list(env.observation.fk.body_names).index(name)
                                             for name in replay.reward_link_names], device=self.device, dtype=torch.long)
        self.total_collected, self.total_done, self.total_reference_resets = 0, 0, 0
        self.episode_returns = torch.zeros(self.count, device=self.device)
        env.reset_all()
        self.use_native_ppo_statistics = spec.get("use_native_ppo_statistics", False)
        if type(self.use_native_ppo_statistics) is not bool:
            raise ValueError("use_native_ppo_statistics must be bool")
        self.ppo_episode_statistics = None
        if self.use_native_ppo_statistics:
            from holomotion.src.algo.statistics import EpisodeStatistics
            self.ppo_episode_statistics = EpisodeStatistics(self.count, self.device)
            # The environment already records every transition through the same
            # TrackingLearningMetrics instance used by native PPO. Clear only
            # its empty startup window; retain PPO's reference-reset semantics.
            env.learning_metrics.pop_window()

    def reference(self):
        from holomotion.src.algo.mbrl.motion_tracking.tracking_task import TrackingReference
        offsets = list(range(self.reference_frames))
        root, root_valid = self.env.command.gather("root_pos", offsets)
        links, valid = self.env.command.gather("rg_pos", offsets)
        quats, quat_valid = self.env.command.gather("rb_rot", offsets)
        kwargs = dict(root_pos=root, link_pos=links.index_select(2, self.link_ids),
            link_quat_wxyz=quats.index_select(2, self.link_ids)[..., [3, 0, 1, 2]],
            valid=root_valid & valid & quat_valid, mask=self.env.command.link_mask.clone())
        if self.replay.reward_link_names:
            kwargs.update(reward_link_pos=links.index_select(2, self.reward_link_ids),
                reward_link_quat_wxyz=quats.index_select(2, self.reward_link_ids)[..., [3, 0, 1, 2]],
                reward_link_names=self.replay.reward_link_names)
        if hasattr(self.tracking, '_velocity_goal_layout') and self.tracking._velocity_goal_layout():
            from holomotion.src.core.kinematics.reference_motion import derive_reference_kinematics_torch
            temporal = list(range(-1, self.reference_frames + 1))
            root_positions = self.env.command.gather('root_pos', temporal)[0]
            root_quats = self.env.command.gather('root_rot', temporal)[0][..., [3, 0, 1, 2]]
            joint_positions = self.env.command.gather('dof_pos', temporal)[0]
            qpos = torch.cat((root_positions, root_quats, joint_positions), -1).contiguous()
            kinematics = derive_reference_kinematics_torch(qpos, fps=self.actor.contract.policy_hz)
            linear, linear_valid = self.env.command.gather('body_vel', offsets)
            angular, angular_valid = self.env.command.gather('body_ang_vel', offsets)
            kwargs.update(root_lin_vel_world=kinematics.root_linvel_world[:, 1:-1],
                root_ang_vel_world=kinematics.root_angvel_world[:, 1:-1],
                link_lin_vel_world=linear.index_select(2, self.link_ids),
                link_ang_vel_world=angular.index_select(2, self.link_ids),
                valid=kwargs['valid'] & linear_valid & angular_valid)
            if self.replay.reward_link_names:
                kwargs.update(reward_link_lin_vel_world=linear.index_select(2, self.reward_link_ids),
                    reward_link_ang_vel_world=angular.index_select(2, self.reward_link_ids))
        return TrackingReference(**kwargs)

    @torch.no_grad()
    def collect(self, transitions, deadline):
        self.actor.eval()
        target_steps = math.ceil(int(transitions) / self.count)
        started, last_log = time.monotonic(), 0.0
        done_count = torch.zeros((), dtype=torch.long, device=self.device)
        reference_count = torch.zeros_like(done_count)
        reward_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        reward_squares = torch.zeros_like(reward_sum)
        reward_min = torch.full((), float("inf"), device=self.device)
        reward_max = torch.full((), -float("inf"), device=self.device)
        raw_action_max = torch.zeros((), device=self.device)
        applied_action_max = torch.zeros_like(raw_action_max)
        clipped_elements = torch.zeros_like(reward_sum)
        episode_return_sum = torch.zeros_like(reward_sum)
        episode_step_sum = torch.zeros_like(reward_sum)
        episode_length_observations = 0
        reward_term_sums = {}
        if self.action_noise is not None:self.action_noise.begin_cycle()
        for step in range(target_steps):
            if time.monotonic() > deadline:
                raise TimeoutError("Model-Based RL wall time limit reached during real collection")
            def prepare_state_reference_history():
                goal_metadata = {}
                state = real_state71(self.env)
                reference = self.reference()
                if self.temporal_plan is not None:
                    from holomotion.src.algo.mbrl.motion_tracking.temporal_goals import prior_commands
                    plan = self.temporal_plan
                    frames = self.env.command._frame_indices
                    lengths = self.env.cache.current_batch.lengths.index_select(0, self.env.command._clip_indices)
                    offsets, _ = plan.update(frames, lengths)
                    proprio = (native_actor_inputs_from_snapshot(self.env, self.actor.contract, proprio_only=True)
                        if self.observation_noise_source == "saved_native" else
                        self.tracking.actor_inputs(state, self.env.runtime.actions, reference, 0, proprio_only=True))
                    commands = prior_commands(state, proprio, reference, offsets, offsets, plan.visible,
                        getattr(self.env.observation, "config", {}).get("command_noise"), plan.localization_noise_m)
                    goal_metadata = dict(sparse_goal_targets=offsets, sparse_goal_length=lengths - frames,
                                         sparse_goal_visible=plan.visible, sparse_goal_gap=plan.gaps)
                else:
                    proprio, commands = (native_actor_inputs_from_snapshot(self.env, self.actor.contract)
                        if self.observation_noise_source == "saved_native" else
                        self.tracking.actor_inputs(state, self.env.runtime.actions, reference, 0))
                previous = self.history[:, 1:].clone()
                self.history[:, :-1].copy_(previous)
                self.history[:, -1].copy_(proprio)
                fresh = self.age.eq(0)
                self.history[fresh] = proprio[fresh, None]
                self.age += 1
                context = None if self.physics_context is None else self.physics_context().detach().clone()
                if context is not None and (context.shape != (self.count, self.physics_context.dimension) or not bool(torch.isfinite(context).all())):
                    raise ValueError('Measured physics context must be finite and match the declared schema')
                critic_context = context if self.spec.get('wm_collection_dynamics_adaptation', False) else None
                native_critic = getattr(self, 'native_critic', None)
                if native_critic is not None:
                    if not getattr(self, 'native_critic_parity_verified', False):
                        from holomotion.src.algo.mbrl.motion_tracking.critic_observation import verify_native_critic_observation
                        parity = verify_native_critic_observation(native_critic, self.tracking, self.env,
                            state, reference, self.action_history, self.history, physics_context=critic_context)
                        RuntimeReporter.write_json(self.native_critic_parity_path, parity)
                        self.native_critic_parity_verified = True
                    features = self.tracking.critic_features(state, reference, 0,
                        action_memory=self.action_history, proprio_history=self.history, physics_context=critic_context)
                    update_native_critic_normalizer(native_critic,features, torch.distributed)
                return state, reference, commands, context, goal_metadata
            state, reference, commands, physics_context, goal_metadata = self.profiler.timed("state_reference_history", prepare_state_reference_history)
            reference_source = None
            if getattr(self.replay, "reference_store", None) is not None:
                reference_source = self.replay.reference_store.capture(
                    self.env.cache.current_batch, self.env.cache.swap_index,
                    self.env.command._clip_indices, self.env.command._frame_indices,
                    self.link_ids, getattr(self, "reward_link_ids", None), reference)
            sampling = {'posterior': False} if self.temporal_plan is not None else {}
            action = self.profiler.timed(f"student_{self.flow_steps}step_batch_sample", lambda:
                self.actor.sample(self.history, commands, steps=self.flow_steps, **sampling)[:, 0, self.actor.contract.state_dim:])
            verify_flow_sampling_readback(self.actor, self.flow_steps)
            if not torch.isfinite(action).all():
                raise FloatingPointError("Nonfinite student action during real collection")
            if self.action_noise is None:
                executed = action.clamp(-self.env.runtime.clip_actions, self.env.runtime.clip_actions)
            else:
                action,executed=self.action_noise.apply(action,self.env.runtime.clip_actions)
                if not torch.isfinite(action).all():
                    raise FloatingPointError('Nonfinite noisy collection action')
            step_mode = self.env.command.mode_indices.clone()
            reset_sampling_state = None
            if self.low_return_sampler is not None:
                reset_sampling_state = (self.env.command._clip_indices.clone(), self.env.command._frame_indices.clone())
            _, real_reward, done, timeout, info = self.profiler.timed("env_step", lambda: self.env.step(action))
            if self.ppo_episode_statistics is not None:
                self.ppo_episode_statistics.record(real_reward, done)

            def record_and_reset():
                nonlocal episode_length_observations
                post = real_state71(self.env)
                terminal_ids = info["terminal_env_ids"]
                if terminal_ids.numel():
                    snapshot = getattr(self.env.lifecycle, "last_pre_reset_state71", None)
                    if snapshot is None or snapshot.shape != (self.count, 71):
                        raise RuntimeError("Terminal replay requires the pre-reset primary State71 snapshot")
                    post[terminal_ids] = snapshot[terminal_ids]
                boundary = torch.zeros_like(done)
                boundary[info.get("reference_reset_ids", [])] = True
                # Clip exhaustion realigns before observation and has no preserved
                # terminal state. Its post-reset state is never a dynamics target.
                valid = (~boundary | done).clone()
                truncated = timeout.clone() | boundary
                if self.spec.get('wm_collection_dynamics_adaptation', False):
                    from holomotion.src.algo.mbrl.collection.dynamics_context import collection_replay_transition
                    post, truncated = collection_replay_transition(post,
                        getattr(self.env.lifecycle, 'last_pre_reset_state71', None), terminal_ids,
                        info['external_velocity_event_ids'], timeout, boundary)
                cache_swap = bool(self.env.command._swap_pending)
                if cache_swap:
                    truncated.fill_(True)
                if self.low_return_sampler is not None:
                    self.low_return_sampler.record(*reset_sampling_state, real_reward, info["terminated"], boundary, timeout | cache_swap)
                    if cache_swap:
                        self.low_return_sampler.flush()
                # The existing BC regularizer reads replay.actions: with exploration
                # enabled its label remains the actual noisy/clipped issued action.
                values = dict(state=state, post_state=post, action=executed, reward=real_reward,
                    action_history=self.action_history, proprio_history=self.history,
                    history_valid=self.age.ge(self.actor.contract.history_steps),
                    valid=valid, terminated=done & ~timeout, truncated=truncated,
                    mode=step_mode,
                    ref_root_pos=reference.root_pos, ref_link_pos=reference.link_pos,
                    ref_link_quat_wxyz=reference.link_quat_wxyz,
                    ref_valid=reference.valid, ref_mask=reference.mask, **goal_metadata)
                for field in ('root_lin_vel_world', 'root_ang_vel_world', 'link_lin_vel_world', 'link_ang_vel_world',
                              'reward_link_lin_vel_world', 'reward_link_ang_vel_world'):
                    value = getattr(reference, field)
                    if value is not None:
                        values['ref_' + field] = value
                if physics_context is not None:
                    values["physics_context"] = physics_context
                if self.replay.contact_body_names:
                    labels = getattr(self.env.lifecycle, 'last_contact_labels', None)
                    if not isinstance(labels, torch.Tensor) or labels.shape != (self.count, len(self.replay.contact_body_names)):
                        raise RuntimeError('Native contact labels missing or body mapping changed')
                    values['contact_labels'] = labels
                if self.replay.reward_link_names:
                    values.update(ref_reward_link_pos=reference.reward_link_pos,
                                  ref_reward_link_quat_wxyz=reference.reward_link_quat_wxyz)
                if not torch.isfinite(torch.cat((state, post, executed, real_reward[:, None]), -1)).all():
                    raise FloatingPointError("Nonfinite State71 or executed action in real replay")
                if getattr(self.replay, "proprio_storage", "dense") == "indexed_frames":
                    self.replay.add(values, reference_source=reference_source, proprio_age=self.age)
                elif getattr(self.replay, "reference_store", None) is None:
                    self.replay.add(values)
                else:
                    self.replay.add(values, reference_source=reference_source)
                self.action_history = DifferentiableWorldModel.advance_history(self.action_history, executed)
                self.action_history[done] = 0
                self.age[done | boundary] = 0
                if self.temporal_plan is not None:
                    self.temporal_plan.initialized &= ~(done | boundary)
                if cache_swap:
                    refreshed = (self.env.lifecycle.rollout_barrier(self.source_sampler_collective)
                        if self.source_sampler_collective is not None else self.env.lifecycle.rollout_barrier())
                    if self.source_sampler_report is not None:
                        self.source_sampler_report()
                    if refreshed is None:
                        raise RuntimeError("Pending native reference cache was not refreshed")
                    self.age.zero_()
                    if self.temporal_plan is not None:
                        self.temporal_plan.initialized.zero_()
                done_count.add_(done.sum())
                reference_count.add_(boundary.sum())
                reward_sum.add_(real_reward.double().sum())
                reward_squares.add_(real_reward.double().square().sum())
                reward_min.copy_(torch.minimum(reward_min, real_reward.min()))
                reward_max.copy_(torch.maximum(reward_max, real_reward.max()))
                raw_action_max.copy_(torch.maximum(raw_action_max, action.abs().max()))
                applied_action_max.copy_(torch.maximum(applied_action_max, executed.abs().max()))
                clipped_elements.add_(action.ne(executed).sum())
                self.episode_returns.add_(real_reward)
                episode_return_sum.add_(self.episode_returns[done].double().sum())
                self.episode_returns[done] = 0
                lengths = info.get("terminal_episode_steps")
                if isinstance(lengths, torch.Tensor):
                    episode_step_sum.add_(lengths.double().sum())
                    episode_length_observations += lengths.numel()
                for name, term in info.get("reward_terms", {}).items():
                    if isinstance(term, torch.Tensor):
                        reward_term_sums.setdefault(name, torch.zeros_like(reward_sum)).add_(term.double().sum())
            self.profiler.timed("record_and_reset", record_and_reset)
            self.profiler.vector_steps += 1
            self.total_collected += self.count
            if time.monotonic() - last_log >= 20:
                self.report("collect", collected=self.total_collected, replay_transitions=len(self.replay),
                    replay_bytes=self.replay.storage_bytes(), current_cycle_vector_steps=step + 1,
                    cycle_target_vector_steps=target_steps, profile=self.profiler.report(),
                    real_reward_per_transition=float(reward_sum / ((step + 1) * self.count)),
                    real_completed_episode_length_mean=(float(episode_step_sum / episode_length_observations) if episode_length_observations else None),
                    real_completed_episode_length_observations=episode_length_observations)
                last_log = time.monotonic()
        self.env.runtime.validate_rollout()
        self.total_done += int(done_count.item())
        self.total_reference_resets += int(reference_count.item())
        count = target_steps * self.count
        reward_mean = reward_sum / count
        result = dict(collected=count, seconds=time.monotonic() - started,
                    episodes_terminated=int(done_count.item()), reference_resets=int(reference_count.item()),
                    real_reward_per_transition=float(reward_mean),
                    contact_label_history_length=getattr(self.env.lifecycle, "contact_label_history_length", None),
                    contact_body_names=list(self.replay.contact_body_names),
                    real_reward_std=float((reward_squares / count - reward_mean.square()).clamp_min(0).sqrt()),
                    real_reward_min=float(reward_min), real_reward_max=float(reward_max),
                    real_completed_episode_return_mean=(float(episode_return_sum / done_count) if int(done_count) else None),
                    real_completed_episode_length_mean=(float(episode_step_sum / episode_length_observations) if episode_length_observations else None),
                    real_completed_episode_length_observations=episode_length_observations,
                    real_reward_term_means={name: float(value / count) for name, value in reward_term_sums.items()},
                    raw_action_abs_max=float(raw_action_max), applied_action_abs_max=float(applied_action_max),
                    action_clip_fraction=float(clipped_elements / (count * self.actor.contract.num_actions)),
                    profile=self.profiler.report(), replay_bytes=self.replay.storage_bytes())
        if self.action_noise is not None:result['collection_action_noise']=self.action_noise.report()
        if self.use_native_ppo_statistics:
            result.update(collection_statistics_from_ppo(self.env.learning_metrics.pop_window()))
            result.update(self.ppo_episode_statistics.means())
        return result


def configure_mbrl_task_state_readback(runtime, spec):
    """Optionally move the existing pending forward before task reward/term.

    Only this runtime instance is wrapped. No physics step, reference advance
    or scene.update is added; contact-history sampling remains unchanged.
    """
    mode=spec.get('native_task_state_readback','legacy_cached')
    if mode not in ('legacy_cached','current_primary'):
        raise ValueError('native_task_state_readback must be legacy_cached or current_primary')
    schedule=getattr(runtime,'forward_schedule',None)
    receipt=dict(mode=mode,scope='SuperMimic runtime instance only',
        merge_full_forward_enabled=getattr(schedule,'enabled',None),
        primary_replay_state71='unchanged current qpos/qvel',
        contact_history='unchanged physics-substep updates; no extra scene.update',
        reference_advancement='unchanged after reward/termination')
    if mode=='legacy_cached':
        if getattr(runtime,'_mbrl_current_task_readback_installed',False):
            raise ValueError('Cannot change an installed current_primary runtime back to legacy_cached')
        return receipt
    if schedule is None or not callable(getattr(schedule,'flush',None)) or not callable(getattr(runtime.adapter,'read',None)):
        raise ValueError('Current task readback requires native forward_schedule.flush and adapter.read')
    if not getattr(runtime,'_mbrl_current_task_readback_installed',False):
        original_step=runtime.step
        def current_step(actions):
            original_step(actions)
            schedule.flush()  # Existing pending full-forward; does not advance time.
            return runtime.adapter.read()
        runtime.step=current_step
        runtime._mbrl_current_task_readback_installed=True
    receipt.update(reward_and_tilt_state='fresh derived state after original physics substeps',
        normal_step_forward='same pending forward moved from _observe; later flush is idempotent',
        terminal_forward='fresh physics readback plus ordinary post-reset forward when reset writes state')
    return receipt


def collection_steps_for_cycle(spec, cycle, world_size, num_envs):
    """Warm the replay once, then collect at the configured update/data ratio.

    The ratio counts policy updates per vectorized simulator step, following
    SuperMimic's convention. Legacy fixed-transition recipes stay unchanged.
    """
    if type(cycle) is not int or cycle < 0:
        raise ValueError("Cycle index must be a nonnegative integer")
    if min(world_size, num_envs) < 1:
        raise ValueError("Collection topology must be positive")
    ratio = spec.get("update_to_data_ratio")
    if ratio is None:
        per_rank = math.ceil(int(spec.get("collect_transitions", 100000)) / world_size)
        return math.ceil(per_rank / num_envs)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("update_to_data_ratio must be finite and in (0,1]")
    if spec.get("critic_fit_source", "imagined") != "imagined":
        raise ValueError("High-frequency collection requires imagined Critic targets")
    if cycle == 0:
        warmup = spec.get("collection_warmup_steps", 64)
        minimum = max(int(spec.get("horizon", 4)), int(spec.get("wm_horizon", 4))) + 1
        if type(warmup) is not int or warmup < minimum:
            raise ValueError("Replay warmup is too short for the configured horizons")
        return warmup
    steps_per_update = 1.0 / ratio
    return math.floor(cycle * steps_per_update) - math.floor((cycle - 1) * steps_per_update)
