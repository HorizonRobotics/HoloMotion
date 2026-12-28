"""GPU storage and sampling for simulator transitions and reference windows."""

import torch

from holomotion.src.models.policies.flow.dit import validate_flow_steps


class ProprioFrameReplay:
    """Keep each recorded observation once, including the prefix of the oldest window."""

    def __init__(self, capacity, history):
        width = history.shape[1]
        slots = capacity + width - 1
        self.frames = history.new_empty((slots, history.shape[0], history.shape[2]))
        self.lengths = torch.empty((slots, history.shape[0]), dtype=torch.int32, device=history.device)
        self.offsets = torch.arange(width - 1, -1, -1, device=history.device)

    def add(self, step, history, age):
        row = step % len(self.frames)
        self.frames[row].copy_(history[:, -1])
        self.lengths[row].copy_(age.clamp_max(history.shape[1]))

    def gather(self, times, envs):
        slots = len(self.frames)
        lengths = self.lengths[times.remainder(slots), envs].long()
        # The live collector pads a fresh episode with its first observed frame.
        offsets = torch.minimum(self.offsets, lengths[:, None] - 1)
        rows = (times[:, None] - offsets).remainder(slots)
        return self.frames[rows, envs[:, None]]

    def storage_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.frames, self.lengths, self.offsets))


class GPUSequenceReplay:
    """Vector-step ring. Windows stay in one env and end at reset boundaries.

    Storage stays on the collection GPU. A terminal transition can be a valid
    one-step target; its next transition is excluded by sequence masks.
    """
    def __init__(self, capacity_steps, num_envs, device, reward_link_names=(), contact_body_names=(), *, actor_anchor_sampling="survivor_window", reference_storage="dense", proprio_storage="dense"):
        if capacity_steps < 2 or num_envs < 2:
            raise ValueError("Replay requires at least two vector steps/environments")
        if actor_anchor_sampling not in ("survivor_window", "initial_state"):
            raise ValueError("actor_anchor_sampling must be survivor_window or initial_state")
        self.actor_anchor_sampling = actor_anchor_sampling
        self.capacity = int(capacity_steps)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.reward_link_names = tuple(reward_link_names)
        self.contact_body_names = tuple(contact_body_names)
        self.data = {}
        self.total_steps = 0
        self._actor_candidates = {}
        if reference_storage not in ("dense", "indexed_cache"):
            raise ValueError("Unknown replay reference storage")
        self.reference_store = None
        if proprio_storage not in ("dense", "indexed_frames"):
            raise ValueError("Unknown replay proprioception storage")
        self.proprio_storage = proprio_storage
        self.proprio_store = None
        if reference_storage == "indexed_cache":
            from holomotion.src.algo.mbrl.collection.reference_replay_store import ReferenceReplayStore
            self.reference_store = ReferenceReplayStore(self.capacity, self.num_envs, self.device)

    def __len__(self):
        return min(self.total_steps, self.capacity) * self.num_envs

    @torch.no_grad()
    def add(self, values, *, reference_source=None, proprio_age=None):
        if self.reference_store is not None:
            values = self.reference_store.encode(self.total_steps % self.capacity, values, reference_source)
        if self.proprio_storage == "indexed_frames":
            if proprio_age is None:
                raise ValueError("Indexed replay requires the recorded observation age")
            values = values.copy()
            history = values.pop("proprio_history")
            if self.proprio_store is None:
                self.proprio_store = ProprioFrameReplay(self.capacity, history)
            self.proprio_store.add(self.total_steps, history, proprio_age)
        if not self.data:
            self.data = {name: torch.empty((self.capacity, self.num_envs, *value.shape[1:]),
                          dtype=value.dtype, device=self.device) for name, value in values.items()}
        if set(values) != set(self.data):
            raise ValueError("Replay schema changed during collection")
        row = self.total_steps % self.capacity
        for name, value in values.items():
            if value.shape != self.data[name].shape[1:]:
                raise ValueError(f"Replay field shape changed: {name}")
            self.data[name][row].copy_(value)
        self.total_steps += 1
        self._actor_candidates.clear()

    def _times(self, horizon):
        start = max(0, self.total_steps - self.capacity)
        stop = self.total_steps - horizon + 1
        if stop <= start:
            raise ValueError("Insufficient replay for requested sequence horizon")
        return torch.arange(start, stop, device=self.device)

    def _environment_ids(self, heldout):
        # User requested that every environment supplies learning data. The
        # heldout argument remains an API alias for a fresh diagnostic resample;
        # it does not reserve or exclude environment IDs.
        return torch.arange(self.num_envs, device=self.device)

    def _indices(self, count, horizon, heldout=False, actor=False):
        key = (horizon, bool(heldout), bool(actor), self.total_steps)
        if key not in self._actor_candidates:
            times = self._times(horizon)
            envs = self._environment_ids(heldout)
            rows = times.remainder(self.capacity)
            good = self.data["valid"][rows][:, envs].clone()
            if actor:
                good &= self.data["history_valid"][rows][:, envs]
                good &= self.data["ref_valid"][rows][:, envs].all(-1)
                if self.actor_anchor_sampling == "survivor_window":
                    for step in range(horizon):
                        rr = (times + step).remainder(self.capacity)
                        good &= self.data["valid"][rr][:, envs]
                        good &= ~self.data["terminated"][rr][:, envs]
                        good &= ~self.data["truncated"][rr][:, envs]
            options = good.nonzero()
            if not options.numel():
                raise ValueError("Replay contains no valid uninterrupted actor/WM anchors")
            self._actor_candidates[key] = (times[options[:, 0]], envs[options[:, 1]])
        times, envs = self._actor_candidates[key]
        choice = torch.randint(len(times), (count,), device=self.device)
        return times[choice], envs[choice]

    def sample(self, count, horizon, *, heldout=False, actor=False, include_reference=False):
        times, envs = self._indices(count, horizon, heldout, actor)
        return self._batch_from_indices(times, envs, horizon, actor=actor, include_reference=include_reference)

    def _cold_anchor_indices(self):
        """Train reset-prefix snapshots; keep mature RL/Critic admission intact."""
        times, envs = self._times(1), self._environment_ids(False)
        rows = times.remainder(self.capacity)
        # Truncation excludes cache swaps, clip realignment and timeout rows.
        # Valid pre-terminal states may still provide correct cold inputs.
        good = (self.data['valid'][rows][:, envs]
                & ~self.data['history_valid'][rows][:, envs]
                & ~self.data['truncated'][rows][:, envs]
                & self.data['ref_valid'][rows][:, envs].all(-1))
        options = good.nonzero()
        return times[options[:, 0]], envs[options[:, 1]]

    def critic_normalizer_batches(self, batch_size=512, *, sample_count=4096, generator=None):
        """Sample real train pre-states with a private RNG; keep pre-terminal rows."""
        if batch_size < 1 or sample_count < 0 or self.total_steps < 1:
            raise ValueError("Critic normalizer needs positive batch size and nonempty replay")
        if generator is None:
            generator = torch.Generator(device=self.device).manual_seed(20261101)
        envs = self._environment_ids(False)
        first = max(0, self.total_steps-self.capacity)
        available = self.total_steps-first
        remaining, attempts = int(sample_count), 0
        while remaining:
            attempts += 1
            if attempts > 1000:
                raise ValueError("Insufficient real history/reference coverage for Critic normalizer")
            count = min(batch_size, max(2*remaining, 1))
            times = first + torch.randint(available, (count,), device=self.device, generator=generator)
            selected_envs = envs[torch.randint(len(envs), (count,), device=self.device, generator=generator)]
            rows = times.remainder(self.capacity)
            good = self.data["history_valid"][rows, selected_envs] & self.data["ref_valid"][rows, selected_envs, :6].all(-1)
            take = good.nonzero().flatten()[:remaining]
            if take.numel():
                remaining -= int(take.numel())
                yield self._batch_from_indices(times[take], selected_envs[take], 1, actor=True)

    def _proprio_history(self, times, envs):
        if self.proprio_store is not None:
            return self.proprio_store.gather(times, envs)
        return self.data["proprio_history"][times.remainder(self.capacity), envs]

    def _batch_from_indices(self, times, envs, horizon, *, actor, include_reference=False):
        rows = (times[:, None] + torch.arange(horizon, device=self.device)).remainder(self.capacity)
        columns = envs[:, None].expand_as(rows)
        anchor = times.remainder(self.capacity)
        state = self.data["state"][anchor, envs]
        result = dict(initial_state=state,
            states=torch.cat((state[:, None], self.data["post_state"][rows, columns]), 1),
            actions=self.data["action"][rows, columns],
            initial_history=self.data["action_history"][anchor, envs],
            valid=self.data["valid"][rows, columns],
            terminated=self.data["terminated"][rows, columns],
            truncated=self.data["truncated"][rows, columns],
            mode=self.data["mode"][anchor, envs])
        if self.proprio_store is None:
            result["proprio_history"] = self.data["proprio_history"][anchor, envs]
        elif actor:
            result["proprio_history"] = self.proprio_store.gather(times, envs)
        if "physics_context" in self.data:
            context = self.data["physics_context"]
            # Actor imagination knows only its anchor physics. Real future
            # reset/randomization values must not leak into predicted rollouts.
            result["contexts"] = (context[anchor, envs][:, None].expand(-1, horizon, -1).clone()
                if actor else context[rows, columns])
        if "contact_labels" in self.data:
            result["contact_labels"] = self.data["contact_labels"][rows, columns]
        if actor or include_reference:
            for name in ("sparse_goal_targets", "sparse_goal_length", "sparse_goal_visible", "sparse_goal_gap"):
                if name in self.data:
                    result[name] = self.data[name][anchor, envs]
        if actor:
            # BC supervision ends after the first invalid/reset transition.
            # Keep the terminal issued action itself; never rewrite WM validity.
            alive = torch.ones_like(result["valid"][:, 0])
            bc_valid = []
            for step in range(horizon):
                current = alive & result["valid"][:, step]
                bc_valid.append(current)
                alive = current & ~result["terminated"][:, step] & ~result["truncated"][:, step]
            result["bc_valid"] = torch.stack(bc_valid, 1)
        reference_fields = ("ref_root_pos", "ref_link_pos", "ref_link_quat_wxyz", "ref_valid", "ref_mask")
        if actor or (include_reference and (self.reference_store is not None
                or all(name in self.data for name in reference_fields))):
            result["reference"] = self._reference_from_rows(anchor, envs)
        return result

    def _reference_from_rows(self, rows, envs):
        from holomotion.src.algo.mbrl.motion_tracking.tracking_task import TrackingReference
        cached = (self.reference_store.gather(self.data, rows, envs)
                  if self.reference_store is not None else {})
        def reference_field(name):
            return cached[name] if name in cached else self.data[name][rows, envs]
        kwargs = dict(root_pos=reference_field("ref_root_pos"),
            link_pos=reference_field("ref_link_pos"),
            link_quat_wxyz=reference_field("ref_link_quat_wxyz"),
            valid=reference_field("ref_valid"),
            mask=reference_field("ref_mask"))
        if self.reward_link_names:
            kwargs.update(reward_link_pos=reference_field("ref_reward_link_pos"),
                reward_link_quat_wxyz=reference_field("ref_reward_link_quat_wxyz"),
                reward_link_names=self.reward_link_names)
        for field in ('root_lin_vel_world', 'root_ang_vel_world', 'link_lin_vel_world', 'link_ang_vel_world',
                      'reward_link_lin_vel_world', 'reward_link_ang_vel_world'):
            key = 'ref_' + field
            if key in self.data or key in cached:
                kwargs[field] = cached[key] if key in cached else self.data[key][rows, envs]
        return TrackingReference(**kwargs)

    def mark_native_collection(self, start, *, actor_updates, action_noise_std, flow_steps, clip_actions, source_actor_checkpoint=None):
        """Optional metadata only; no new replay tensor or old-collection fallback."""
        if not 0 <= start < self.total_steps:
            raise ValueError('Native Critic needs a completed nonempty collection')
        flow_steps = validate_flow_steps(flow_steps)
        self.native_collection = dict(start=int(start), end=self.total_steps,
            retained_start=max(int(start), self.total_steps-self.capacity), actor_updates=int(actor_updates),
            action_noise_std=float(action_noise_std), flow_steps=flow_steps, clip_actions=float(clip_actions),
            behavior='frozen collected Actor plus independent Gaussian before native clip',
            on_policy_claim=False, source_actor_checkpoint=source_actor_checkpoint, contains_network_weights=False)
        self._native_critic_candidates = {}

    def _native_critic_indices(self, nstep, heldout):
        metadata = getattr(self, 'native_collection', None)
        if metadata is None or metadata['end'] != self.total_steps:
            raise ValueError('Native Critic requires latest completed collection metadata')
        key = (nstep, bool(heldout))
        if key not in self._native_critic_candidates:
            first = max(metadata['start'], self.total_steps-self.capacity)
            stop = metadata['end']-nstep+1
            if stop <= first or self.data['ref_valid'].shape[-1] < 7:
                raise ValueError('Latest retained collection is too short for native Critic nstep/reference')
            times = torch.arange(first, stop, device=self.device)
            envs = self._environment_ids(heldout)
            rows = times.remainder(self.capacity)
            good = (self.data['history_valid'][rows][:, envs]
                    & self.data['ref_valid'][rows][:, envs, :6].all(-1))
            alive, failure = good.clone(), torch.zeros_like(good)
            lengths = torch.full(good.shape, nstep, device=self.device, dtype=torch.long)
            for step in range(nstep):
                rr = (times+step).remainder(self.capacity)
                valid = self.data['valid'][rr][:, envs]
                truncated = self.data['truncated'][rr][:, envs]
                bad = alive & (~valid | truncated)
                good &= ~bad
                hard_failure = alive & valid & ~truncated & self.data['terminated'][rr][:, envs]
                lengths = torch.where(hard_failure, step+1, lengths)
                failure |= hard_failure
                alive &= valid & ~truncated & ~hard_failure
            survivors = (good & ~failure).nonzero()
            if len(survivors):
                tt, ee = survivors[:, 0], survivors[:, 1]
                last = (times[tt]+nstep-1).remainder(self.capacity)
                end_valid = self.data['ref_valid'][last, envs[ee], :7].all(-1)
                good[tt, ee] &= end_valid
            # An earlier failure never reads the new episode's state/reference.
            options = good.nonzero()
            if not options.numel():
                raise ValueError('Latest collection has no safe mature native Critic anchors')
            t, e = options[:, 0], options[:, 1]
            self._native_critic_candidates[key] = times[t], envs[e], lengths[t, e], failure[t, e]
        return self._native_critic_candidates[key]

    def sample_native_critic(self, count, nstep, *, generator, heldout=False):
        times, envs, lengths, failure = self._native_critic_indices(nstep, heldout)
        choice = torch.randint(len(times), (count,), device=self.device, generator=generator)
        times, envs, lengths, failure = times[choice], envs[choice], lengths[choice], failure[choice]
        rows = (times[:, None]+torch.arange(nstep, device=self.device)).remainder(self.capacity)
        columns = envs[:, None].expand_as(rows)
        prefix = torch.arange(nstep, device=self.device)[None] < lengths[:, None]
        rewards = torch.where(prefix, self.data['reward'][rows, columns], 0.)
        anchors = times.remainder(self.capacity)
        result = dict(initial_state=self.data['state'][anchors, envs],
            initial_history=self.data['action_history'][anchors, envs],
            proprio_history=self._proprio_history(times, envs),
            reference=self._reference_from_rows(anchors, envs), rewards=rewards,
            nstep=nstep, lengths=lengths, failure=failure, anchor_times=times,
            available_anchors=len(self._native_critic_indices(nstep, heldout)[0]),
            survivor_indices=(~failure).nonzero().flatten(), collection=dict(self.native_collection), endpoint=None)
        survivors = result['survivor_indices']
        if len(survivors):
            endpoint_times = times[survivors] + nstep - 1
            last, selected = endpoint_times.remainder(self.capacity), envs[survivors]
            result['endpoint'] = dict(post_state=self.data['post_state'][last, selected],
                action=self.data['action'][last, selected],
                action_history=self.data['action_history'][last, selected],
                proprio_history=self._proprio_history(endpoint_times, selected),
                reference=self._reference_from_rows(last, selected))
        return result

    def normalizer_inputs(self, start_step=None):
        """Valid retained real transitions, optionally from one new collection.

        Reference running statistics use start_step to avoid counting the same
        ring-buffer transition again on every training cycle.
        """
        if start_step is not None and (type(start_step) is not int or not 0 <= start_step <= self.total_steps):
            raise ValueError("Normalizer start_step must be an available nonnegative step count")
        first = max(0, self.total_steps - self.capacity, 0 if start_step is None else start_step)
        steps = torch.arange(first, self.total_steps, device=self.device)
        rows = steps.remainder(self.capacity)
        envs = self._environment_ids(False)
        valid = self.data["valid"][rows][:, envs]
        fields = ("state", "action", "post_state", "action_history")
        if "physics_context" in self.data:
            fields += ("physics_context",)
        return tuple(self.data[name][rows][:, envs][valid] for name in fields)

    def normalizer_contact_labels(self):
        if not self.contact_body_names:
            return None
        steps = torch.arange(max(0, self.total_steps - self.capacity), self.total_steps, device=self.device)
        rows, envs = steps.remainder(self.capacity), self._environment_ids(False)
        valid = self.data['valid'][rows][:, envs]
        return self.data['contact_labels'][rows][:, envs][valid]

    def storage_bytes(self):
        dense = sum(item.numel() * item.element_size() for item in self.data.values())
        reference = self.reference_store.storage_bytes() if self.reference_store is not None else 0
        proprio = self.proprio_store.storage_bytes() if self.proprio_store is not None else 0
        return dense + reference + proprio

    def archive(self, path):
        if self.reference_store is not None or self.proprio_store is not None:
            raise ValueError("Indexed replay requires archive_replay=false")
        # One block per rank/cycle, rather than a small file per episode.
        rows = torch.arange(max(0, self.total_steps - self.capacity), self.total_steps, device=self.device).remainder(self.capacity)
        torch.save(dict(schema="supermimic_gpu_replay_v1", num_envs=self.num_envs,
            reward_link_names=self.reward_link_names, contact_body_names=self.contact_body_names,
            data={name: value.index_select(0, rows).cpu() for name, value in self.data.items()}), path)
