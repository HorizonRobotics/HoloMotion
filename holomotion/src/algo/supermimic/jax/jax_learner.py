"""JAX/XLA learner adapter for the unchanged native mixed-actuator task.

The native runner owns physics, replay sampling, random draws, normalizers,
stage transitions and checkpoint/evaluation formats. Whole learned-model
rollouts and parameter gradients run in JAX. Native optimizers consume the
compiled gradients, including the selected hidden-matrix Muon scope.
"""

from __future__ import annotations
import hashlib
import json
import os
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import torch
from torch import nn

from holomotion.src.algo.supermimic.jax import jax_heft as h
from holomotion.src.algo.supermimic.jax import jax_task as t
from holomotion.src.algo.supermimic.jax.jax_bridge import ExecutionLease, attach_owned_gradients, buffers, parameters, to_jax, to_torch
from holomotion.src.algo.supermimic.learner.learner import ReferenceLearner
from holomotion.src.algo.supermimic.learner.value_bound import jax_lambda_returns, jax_upper_bound
from holomotion.src.env.reference_tracking.mdp import (
    unflatten_state,
)

UPSTREAM_COMMIT = "54860e100251fa80143627565568d5e6b0ff2c2b"
ROTATION_SHA256 = (
    "ec1049298f6c599bcc706f2d2cc37d2c1123e4fac98ac51ff70fb0cab8625398"
)


class JaxNativeLearner(ReferenceLearner):
    """Compile JAX losses under the native task and optimizer."""

    # XLA owns world-loss differentiation; CUDA graphs own collection labels.
    _torch_world_loss = False

    def __init__(self, args, motion, mdp, buffer):
        import xmimic.rot

        if (
            hashlib.sha256(Path(xmimic.rot.__file__).read_bytes()).hexdigest()
            != ROTATION_SHA256
        ):
            raise ValueError(
                "XMimic rotation dependency differs from the qualified release"
            )
        if (
            args.actor,
            args.actor_input,
            args.critic_model,
            args.world_model,
            args.actuator_model,
        ) != (
            "shared_transformer",
            "heft_style",
            "dense_transformer",
            "mlp",
            "mixed",
        ):
            raise ValueError(
                "JAX requires the fixed HEFT mixed-actuator contract"
            )
        if getattr(args, "muon_scope", "none") not in ("none", "public"):
            raise ValueError("JAX supports Adam or Actor+WM Muon")
        if not args.kv_reuse:
            raise ValueError(
                "JAX adapter requires the fixed one-layer KV reuse recipe"
            )
        super().__init__(args, motion, mdp, buffer)
        h.set_compute_dtype(jnp.bfloat16 if args.amp == "bf16" else None)
        self._motion = {} if getattr(motion, "compact_reference", False) else {
            name: to_jax(getattr(motion, name))
            for name in (
                "root_p",
                "root_R",
                "root_v_local",
                "root_w_local",
                "q",
                "qd",
                "body_p",
                "body_R",
                "body_v",
                "body_w",
                "clip_id",
                "clip_end",
            )
        }
        self._motion["goal_stride"] = motion.goal_stride
        self._native_critic_reference = None
        if getattr(motion, "stationary_compact_reference", False):
            self._native_critic_reference = jax.tree.map(to_jax, motion.native_critic_reference)
            if getattr(args, "reference_storage", None) == "async":
                for name, view in self._native_critic_reference.items():
                    if view.unsafe_buffer_pointer() != motion.native_critic_reference[name].data_ptr():
                        raise RuntimeError(f"Paged Critic field {name} lost its live device storage")
            self._native_critic_reference["goal_stride"] = motion.goal_stride
        self._kin = {
            name: getattr(mdp.kin, name)
            for name in ("parent", "joint_idx", "tracked_idx")
        }
        for name in ("axes", "off_p", "off_R"):
            self._kin[name] = to_jax(getattr(mdp.kin, name))
        self._release_kin = None
        if getattr(mdp.cfg, "tracking_recipe", "native") not in ("native", "supermimic_official"):
            self._release_kin = t.release_kinematics(self._kin, mdp.kin.body_names, mdp.cfg.tracking_recipe)
        self._default_q = to_jax(mdp.default_q)
        if mdp.cfg.tracking_recipe in ("sonic_v11_no_contact", "heft_finetune_no_contact"):
            from holomotion.src.env.reference_tracking.benchmark_plant import BenchmarkPlant
            from holomotion.src.env.reference_tracking.plant_allocation import PlantAllocation

            if not args.benchmark_plants:
                raise ValueError("SONIC v1.1 power requires benchmark plant actuator parameters")
            layout = PlantAllocation.read(args.benchmark_plants, args.num_envs)
            plants = [BenchmarkPlant.from_config(path) for path in layout.profiles]
            self._sonic_pd = tuple(jnp.asarray([getattr(plant, name) for plant in plants],
                                               dtype=jnp.float32)
                                   for name in ("kp", "kd", "offset", "scale", "effort"))
        self._soft_lo, self._soft_hi = to_jax(mdp.soft_lo), to_jax(mdp.soft_hi)
        self._world_grad_reference = jax.jit(
            jax.value_and_grad(self._jax_world_loss, has_aux=True)
        )
        self._world_grad_deferred = jax.jit(self._jax_deferred_world_grad)
        self._world_grad = (
            self._world_grad_deferred
            if os.environ.get("HOLOMOTION_XMIMIC_DEFERRED") == "1"
            else self._world_grad_reference
        )
        self._reference_execution = getattr(args, "jax_execution", "optimized") == "reference"
        self._critic_k2_fma = getattr(args, "critic_k2_fma", False)
        critic_gradient_loss = self._jax_critic_loss if self._reference_execution else self._jax_indexed_critic_loss
        if self._critic_k2_fma:
            from holomotion.src.algo.supermimic.config import validate_critic_k2_fma_contract, validate_critic_k2_fma_backend
            from holomotion.src.algo.supermimic.jax.critic_k2_fma import validate_model
            validate_critic_k2_fma_contract(args)
            validate_critic_k2_fma_backend(args, os.environ)
            validate_model(self.critic)
            if not torch.backends.cuda.matmul.allow_tf32:
                raise ValueError("Critic K2 FMA requires unchanged native TF32 settings")
            if jax.config.jax_default_matmul_precision is not None:
                raise ValueError("Critic K2 FMA requires the native DEFAULT precision context")
            critic_gradient_loss = self._jax_indexed_critic_loss_k2_fma
        self._critic_grad = jax.jit(jax.value_and_grad(critic_gradient_loss))
        self._lambda_targets = jax.jit(
            lambda rewards, dones, values: jax_lambda_returns(
                rewards, dones, values, self.args.gamma, self.args.lam
            )
        )
        self._critic_values = jax.jit(
            lambda p, b, x: h.critic(p, b, x, *self.critic.feature_dims)
        )
        self._remat = os.environ.get("HOLOMOTION_XMIMIC_REMAT", "1") != "0"
        self._compile_actor()
        self.clock = None
        self.distributed = None
        self._execution_leases = []
        self._executables = {}
        self._compile_records = []
        self._actor_precompile = None
        self._actor_signature_path = os.environ.get("HOLOMOTION_ACTOR_SIGNATURE")
        if (
            self._actor_signature_path is None
            and not getattr(args, "stage2_entmax_active_ramp", False)
            and getattr(args, "stage3_bank", None) is None
            and getattr(args, "benchmark_plants", None)
            and self.mdp.cfg.tracking_recipe not in ("sonic_release_no_contact", "sonic_v11_no_contact", "heft_finetune_no_contact")
            and args.hist == 8
            and args.pi_batch == 4096
            and args.horizon == 24
            and str(args.device).startswith("cuda")
        ):
            # ActorPrecompile checks the live inputs, lowered program and layout.
            self._actor_signature_path = Path(__file__).with_name("c5_h8_actor_signature.json")

    def metadata(self):
        return dict(
            name="native_task_jax_xla",
            upstream_commit=UPSTREAM_COMMIT,
            rotation_sha256=ROTATION_SHA256,
            compute=self.args.amp,
            tracking_recipe=getattr(self.mdp.cfg, "tracking_recipe", "native"),
            critic_k2_fma=self._critic_k2_fma,
            execution_mode=getattr(self.args, "jax_execution", "optimized"),
            parameters="float32",
            state_integration="float32",
            optimizer=(
                "native Torch Adam"
                if getattr(self.args, "muon_scope", "none") == "none"
                else "native Torch Muon + Adam"
            ),
            muon_scope=getattr(self.args, "muon_scope", "none"),
            training_cuda_graph=(
                "transition_labels"
                if getattr(self.args, "training_cuda_graph", False)
                else "off"
            ),
            world_loss_backend="XLA",
            dynamics="unchanged native mixed Unitree/implicit-PD MuJoCo Warp",
            wm_prediction=self.wm.prediction_mode,
            wm_prediction_dim=self.wm.net[-1].out_features,
            wm_loss_statistics_dim=70,
            integration_dt=self.wm.control_dt,
            integration_substep_coeff=self.wm.substep_coeff,
            deferred_world=os.environ.get("HOLOMOTION_XMIMIC_DEFERRED") == "1",
            actor_activation_checkpointing=self._remat,
            compiler_time="explicit AOT excluded from active training",
            scope="Native-task XLA learner; adapted official recipe",
        )

    def _call(self, name, fn, *args):
        """Compile first; execute updates under the active clock."""
        # A stream fence orders access but cannot retain Torch allocations.
        self._execution_leases[:] = [
            lease for lease in self._execution_leases if not lease.ready()
        ]
        key = (
            fn,
            tuple(
                (
                    getattr(x, "shape", ()),
                    str(getattr(x, "dtype", type(x).__name__)),
                )
                for x in jax.tree.leaves(args)
            ),
        )
        executable = self._executables.get(key)
        if executable is None:
            start = time.monotonic()
            if self.clock is not None:
                self.clock.compile_start()
            try:
                lowered = fn.lower(*args)
                actor_cache_hit = False
                if name == "actor_gradient":
                    export = os.environ.get("HOLOMOTION_ACTOR_SIGNATURE_EXPORT")
                    if export:
                        from holomotion.src.algo.supermimic.jax.actor_precompile import signature
                        from holomotion.src.utils.artifacts import atomic_json

                        atomic_json(Path(export), signature(args))
                    prepared = getattr(self, "_actor_precompile", None)
                    if prepared is not None:
                        executable = prepared.match(fn, args, lowered)
                        actor_cache_hit = executable is not None
                        self._actor_precompile = None
                if executable is None:
                    executable = lowered.compile()
            finally:
                if self.clock is not None:
                    self.clock.compile_end()
            self._executables[key] = executable
            text = executable.as_text()
            record = dict(
                name=name,
                seconds=time.monotonic() - start,
                hlo_sha256=hashlib.sha256(text.encode()).hexdigest(),
                cublas_gemm_sites=len(re.findall("__cublas", text)),
                dot_sites=len(re.findall(r"\bdot\(", text)),
            )
            memory = executable.memory_analysis()
            if memory is not None:
                record["memory"] = {
                    field: getattr(memory, field)
                    for field in (
                        "argument_size_in_bytes",
                        "output_size_in_bytes",
                        "temp_size_in_bytes",
                        "alias_size_in_bytes",
                    )
                }
            if name == "actor_gradient":
                record["background_compile_hit"] = actor_cache_hit
            index = len(self._compile_records)
            self._compile_records.append(record)
            target = Path(self.args.output)
            target.mkdir(parents=True, exist_ok=True)
            (target / f"jax_{index:02d}_{name}.hlo.txt").write_text(text)
            (target / "jax_compile.json").write_text(
                json.dumps(self._compile_records, indent=2) + "\n"
            )
        outputs = executable(*args)
        lease = ExecutionLease(outputs, args)
        self._execution_leases.append(lease)
        lease.record()
        if name == "world_gradient" and getattr(self, "_actor_signature_path", None):
            from holomotion.src.algo.supermimic.jax.actor_precompile import ActorPrecompile

            self._actor_precompile = ActorPrecompile(self._actor_signature_path)
            self._actor_signature_path = None
            self._actor_precompile.start(self._actor_grad)
        return outputs

    def _compile_actor(self):
        self._top_k = (
            self.pi.net.layers[0].top_k if hasattr(self.pi.net.layers[0], "shared_experts") else 0
        )
        self._entmax_k = getattr(self.pi.net.layers[0], "stage2_entmax_target_k", 0) if self._top_k else 0
        actor_objective = self._jax_imagine
        if getattr(self.args, "stage3_bank", None) is not None:
            actor_objective = self._stage3_imagine
        self._actor_grad = jax.jit(jax.value_and_grad(actor_objective, has_aux=True))

    def _stage3_imagine(self, trainable, frozen, *inputs):
        return self._jax_imagine({**frozen, **trainable}, *inputs)

    def _actor_parameters(self):
        if getattr(self.args, "stage3_bank", None) is None:
            return (parameters(self.pi),)
        if not hasattr(self, "_stage3_frozen_weights"):
            self._stage3_trainable_names = {
                name for name, parameter in self.pi.named_parameters() if parameter.requires_grad
            }
            frozen = {
                name for name, parameter in self.pi.named_parameters() if not parameter.requires_grad
            }
            self._stage3_frozen_weights = parameters(self.pi, names=frozen)
        return (
            parameters(self.pi, names=self._stage3_trainable_names),
            self._stage3_frozen_weights,
        )

    def enter_routed_stage(self):
        super().enter_routed_stage()
        self._compile_actor()

    def _wm_step(self, p, b, state, action, xi, **kwargs):
        return h.wm_step(
            p, b, state, action, xi, **kwargs,
            prediction_mode=self.wm.prediction_mode,
            activation=self.wm.activation,
            control_dt=self.wm.control_dt,
            substep_coeff=self.wm.substep_coeff,
        )

    def _jax_world_loss(self, p, b, w, taps=None):
        state = t.unflatten_state(w["s"][:, 0])

        def body(state, ax):
            if taps is None:
                state = self._wm_step(
                    p, b, state, ax[0], t.normalize_xi(ax[1])
                )
                return state, state
            state, ins = self._wm_step(
                p,
                b,
                state,
                ax[0],
                t.normalize_xi(ax[1]),
                defer=True,
                taps=ax[2],
            )
            return state, (state, ins)

        inputs = (w["a"].swapaxes(0, 1), w["xi"].swapaxes(0, 1))
        if taps is not None:
            inputs = (*inputs, taps)
        _, pred = jax.lax.scan(body, state, inputs)
        if taps is not None:
            pred, ins = pred
        pred = tuple(v.swapaxes(0, 1) for v in pred)
        std = jnp.maximum(
            jnp.sqrt(b["out_norm.var"] + 1e-8), to_jax(self.ERR_FLOOR)
        )
        err = (
            (h.state_error(pred, t.unflatten_state(w["s1"])) / std) ** 2
        ).mean(-1)
        loss = (err * w["mask"]).sum() / w["s1"].shape[0]
        if self.args.wm_loss_reduction == "mean":
            loss = loss / w["mask"].shape[1]
        return loss, (err[:, -1], ins) if taps is not None else err[:, -1]

    def _jax_deferred_world_grad(self, p, b, w):
        """Port fast.py wm_update_presampled deferral to the native loss.

        The native autocast forward and unstructured state integration are
        retained. Only recurrent Linear weight/bias reductions are deferred.
        """
        indices = (0, 3, 6, 9)
        taps = tuple(
            jnp.zeros(
                (
                    self.args.wm_window,
                    w["s"].shape[0],
                    p[f"net.{i}.weight"].shape[0],
                ),
                h.COMPUTE_DTYPE or jnp.float32,
            )
            for i in indices
        )
        (loss, (last, ins)), (g, dy) = jax.value_and_grad(
            self._jax_world_loss, argnums=(0, 3), has_aux=True
        )(p, b, w, taps)
        for i, x, d in zip(indices, ins, dy, strict=False):
            x = x.reshape(-1, x.shape[-1])
            d = d.reshape(-1, d.shape[-1])
            g[f"net.{i}.weight"] = jnp.matmul(
                d.T.astype(h.COMPUTE_DTYPE or jnp.float32),
                x,
                preferred_element_type=jnp.float32,
            )
            g[f"net.{i}.bias"] = d.astype(jnp.float32).sum(0)
        return (loss, last), g

    def _jax_critic_loss(self, p, b, x, y):
        return ((h.critic(p, b, x, *self.critic.feature_dims) - y) ** 2).mean()

    def _jax_indexed_critic_loss(self, p, b, x, y, ids):
        return self._jax_critic_loss(p, b, x[ids], y[ids])

    def _jax_indexed_critic_loss_k2_fma(self, p, b, x, y, ids):
        from holomotion.src.algo.supermimic.jax.critic_k2_fma import DOT_OPS
        size = self.args.pi_batch * self.args.horizon
        if (x.shape != (size, 477) or y.shape != (size,)
                or ids.shape != (size // 4,) or x.dtype != jnp.float32
                or y.dtype != jnp.float32 or ids.dtype not in (jnp.int32, jnp.int64)
                or self.critic.feature_dims != (185, 292)
                or h.COMPUTE_DTYPE != jnp.bfloat16):
            raise ValueError("Indexed Critic K2 FMA consumer contract mismatch")
        prediction = h.critic(p, b, x[ids], *self.critic.feature_dims,
                              _critic_dot_ops=DOT_OPS)
        return ((prediction - y[ids]) ** 2).mean()

    def _jax_imagine(
        self, pi, pib, wm, wmb, critic, cb, m, start, history, noise,
        entmax_progress=None, expert_output_scale=None
    ):
        if self._top_k:
            pi = {
                name: (
                    value
                    if name
                    in (
                        "net.layers.0.gate_up_proj",
                        "net.layers.0.down_proj",
                        "net.layers.0.router.weight",
                        "net.layers.0.residual_gate.weight",
                        "net.layers.0.residual_gate.bias",
                    )
                    else jax.lax.stop_gradient(value)
                )
                for name, value in pi.items()
            }
        batch = self.args.pi_batch
        initial_state = t.unflatten_state(start["s"])
        xi = start["xi"]
        xin = t.normalize_xi(xi)
        f0 = start["f"]
        ap0 = start["a_prev"]
        normalized = h.running_norm(pib, "obs_norm", history)
        cache = h.actor_prefill(pi, normalized[:, :-1], self.Hh)

        def body(carry, eps):
            state, ap, f, obs, cache = carry
            token = h.running_norm(pib, "obs_norm", obs)
            action, cache = h.actor_stream_step(
                pi, token, cache, top_k=self._top_k, entmax_k=self._entmax_k,
                entmax_progress=entmax_progress, expert_output_scale=expert_output_scale,
                trainable_experts=getattr(self.args, "stage3_train_experts", False),
            )
            action = action.astype(jnp.float32)
            state = self._wm_step(wm, wmb, state, action, xin)
            f = f + 1
            obs = (
                t.heft_observation(
                    m,
                    state,
                    action,
                    f,
                    self._default_q,
                    self.mdp.actor_future_frames,
                )
                + eps
            )
            return (state, action, f, obs, cache), (state, action, ap, f)

        # Recompute per-step activations during reverse-mode. The complete
        # logical batch, samples and optimizer step remain unchanged.
        rollout_body = (
            jax.checkpoint(body, prevent_cse=False) if self._remat else body
        )
        (state, _, f, _, _), seq = jax.lax.scan(
            rollout_body,
            (initial_state, ap0, f0, history[:, -1], cache),
            noise,
        )
        states, actions, previous, frames = seq

        def flat(x):
            return x.reshape((-1,) + x.shape[2:])

        all_states = tuple(flat(x) for x in states)

        reward_reference = m
        body_frames = None
        if "reward_body_p" in m:
            reward_reference = dict(m)
            for key in ("body_p", "body_R", "body_v", "body_w"):
                reward_reference[key] = m["reward_" + key]
            # The source has batch-major (environment, step) order and the
            # scan returns step-major (step, environment) observations.
            body_frames = jnp.arange(batch * self.HZ, dtype=frames.dtype).reshape(batch, self.HZ).T.reshape(-1)

        tracking_stats = {}
        if getattr(self.mdp.cfg, "tracking_recipe", "native") in ("native", "supermimic_official"):
            def reward_fn(ss):
                return t.reward(
                    self._kin,
                    reward_reference,
                    self.mdp.cfg,
                    ss,
                    frames.reshape(-1),
                    flat(actions),
                    flat(previous),
                    self._soft_lo,
                    self._soft_hi,
                    body_f=body_frames,
                )

            # The vectorized FK/reward tape is also large at 4096 x 24. Retain
            # its inputs rather than every intermediate link transform.
            reward_fn = (
                jax.checkpoint(reward_fn, prevent_cse=False)
                if self._remat
                else reward_fn
            )
            reward = reward_fn(all_states).reshape(self.HZ, batch)
            done = t.soft_termination(
                m, self.mdp.cfg, all_states, frames.reshape(-1)
            ).reshape(self.HZ, batch)
        else:
            previous_qd = jnp.concatenate(
                (initial_state[5][None], states[5][:-1]), axis=0
            )

            height = None
            if self.mdp.cfg.tracking_recipe in ("sonic_release_no_contact", "sonic_v11_no_contact"):
                from holomotion.src.env.reference_tracking.sonic_release import update_height

                def advance_height(value, current):
                    value = update_height(value, current)
                    return value, value

                _, heights = jax.lax.scan(advance_height, start["sonic_height"], m["root_p"][frames, 2])
                height = heights.reshape(-1)

            def release_fn(ss, qd_previous):
                torque = None
                heft_context = None
                if self.mdp.cfg.tracking_recipe in ("sonic_v11_no_contact", "heft_finetune_no_contact"):
                    # Imagined rollouts expose control states, not the four physics substeps.
                    domain = xi[:, -1].astype(jnp.int32)
                    kp, kd, offset, scale, limit = (table[domain] for table in self._sonic_pd)
                    target = offset + xi[:, 1:30] + scale * actions
                    predicted = kp * (target - ss[4].reshape(actions.shape)) - kd * ss[5].reshape(actions.shape)
                    torque = flat(jnp.clip(predicted, -limit, limit))
                    if self.mdp.cfg.tracking_recipe == "heft_finetune_no_contact":
                        offsets = ss[0].reshape((*frames.shape, 3))[..., :2] - m["root_p"][frames, :2]
                        lagged = jnp.concatenate((start["heft_xy_history"].swapaxes(0, 1), offsets), 0)[:self.HZ]
                        heft_context = (flat(lagged), flat(jnp.broadcast_to(limit, actions.shape)), ss[5])
                reward, _, done, terms = t.release_reward_termination(
                    self._release_kin,
                    m,
                    self.mdp.cfg,
                    ss,
                    frames.reshape(-1),
                    flat(actions),
                    flat(previous),
                    qd_previous,
                    self._soft_lo,
                    self._soft_hi,
                    running_ref_height=height,
                    applied_torque=torque, heft_context=heft_context,
                )
                if heft_context is not None:
                    severity = jnp.stack((terms["heft_height"], terms["heft_gravity"]), -1).reshape(self.HZ, batch, 2)
                    probs = jax.nn.sigmoid((severity-1)/.05)
                    # Last four tests before the start are known from the two real counters.
                    prior = start["heft_counts"][None] >= jnp.arange(4, 0, -1)[:, None, None]
                    tests = jnp.concatenate((prior.astype(probs.dtype), probs), 0)
                    failure = jnp.prod(jnp.stack([tests[k:k+self.HZ] for k in range(5)]), 0)
                    done = 1-jnp.prod(1-failure, -1)
                    truncated = jnp.max(jnp.abs(m["root_p"][frames, :2]), -1) > 15
                    done = jnp.where(truncated, 1., done).reshape(-1)
                means = {
                    "tracking_" + name: jax.lax.stop_gradient(jnp.mean(value))
                    for name, value in terms.items()
                }
                return reward, done, means

            release_fn = (
                jax.checkpoint(release_fn, prevent_cse=False)
                if self._remat
                else release_fn
            )
            reward, done, tracking_stats = release_fn(all_states, flat(previous_qd))
            reward = reward.reshape(self.HZ, batch)
            done = done.reshape(self.HZ, batch)
        alive = jnp.cumprod(1 - done, axis=0)
        survival = jnp.concatenate((jnp.ones((1, batch)), alive[:-1]), 0)
        discount = self.args.gamma ** jnp.arange(self.HZ)[:, None]
        objective = (discount * survival * reward).sum(0)

        def critic_input(state, f, native_frames=None):
            xn = jnp.broadcast_to(xin, state[0].shape[:-1] + (xin.shape[-1],))
            # Keep position and goal gathers in the same index domain. Mixing
            # them can change the XLA fusion of the detached Critic features.
            reference = m if native_frames is None else m["native_critic_reference"]
            critic_frames = f if native_frames is None else native_frames
            if native_frames is not None and self.args.reference_actor_clip_clamp:
                clip_end = reference["clip_end"][reference["clip_id"][start["native_f"]]]
                critic_frames = jnp.minimum(critic_frames, clip_end)
            return jnp.concatenate(
                (
                    t.critic_features(
                        self._kin, reference, state, critic_frames, xn,
                        positions_only=native_frames is not None,
                    ),
                    t.goal(reference, critic_frames, self.K),
                ),
                -1,
            )

        if not self.args.no_critic:
            native_last = None
            if "native_critic_reference" in m:
                native_last = start["native_f"] + self.HZ
            raw_bootstrap = h.critic(
                critic, cb, critic_input(state, f, native_last),
                *self.critic.feature_dims,
            )
            bootstrap = jax_upper_bound(raw_bootstrap, self._value_upper_bound)
            objective = (
                objective + self.args.gamma**self.HZ * alive[-1] * bootstrap
            )
        # Critic training inputs carry no gradient into the actor.
        sc = tuple(
            jnp.concatenate((s0[None], sv), 0)
            for s0, sv in zip(initial_state, states, strict=False)
        )
        fc = jnp.concatenate((f0[None], frames), 0)
        native_frames = None
        if "native_critic_reference" in m:
            native_frames = start["native_f"][None, :] + jnp.arange(
                self.HZ + 1, dtype=f0.dtype
            )[:, None]
        xc = jax.lax.stop_gradient(critic_input(sc, fc, native_frames))
        stats = {}
        if self._value_upper_bound is not None and not self.args.no_critic:
            stats = dict(
                bootstrap_above_count=(
                    raw_bootstrap > self._value_upper_bound
                ).sum(),
                bootstrap_raw_max=raw_bootstrap.max(),
            )
        return -objective.mean(), dict(
            **stats,
            **tracking_stats,
            x=xc,
            reward=jax.lax.stop_gradient(reward),
            done=jax.lax.stop_gradient(done),
            ir=(survival * reward).sum() / batch / self.HZ / 0.1,
            surv=alive[-1].mean(),
        )

    @staticmethod
    def _apply(model, opt, g, *, clip_value=False, distributed=None):
        opt.zero_grad(set_to_none=True)
        attach_owned_gradients(model, g)
        if distributed is not None:
            distributed.average_gradients(model)
        try:
            norm = nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad),
                1.0,
                error_if_nonfinite=True,
            )
        except RuntimeError as error:
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            finite_overflow = "non-finite" in str(error) and all(
                bool(torch.isfinite(gradient).all()) for gradient in gradients
            )
            if finite_overflow:
                # FP32 sum-of-squares can overflow for finite gradients.
                # Evaluate both the norm and scaling in FP64; casting a tiny
                # coefficient to FP32 first can itself underflow on CUDA.
                norm = torch.linalg.vector_norm(torch.stack([
                    torch.linalg.vector_norm(gradient.double())
                    for gradient in gradients
                ]))
                if bool(torch.isfinite(norm)):
                    coefficient = (1.0 / (norm + 1e-6)).clamp(max=1.0)
                    for gradient in gradients:
                        gradient.copy_(
                            (gradient.double() * coefficient).to(gradient.dtype)
                        )
                    print(json.dumps(dict(
                        phase="finite_gradient_norm_overflow_recovered",
                        norm64=float(norm),
                        model=type(model).__name__,
                    )), flush=True)
                else:
                    finite_overflow = False
            if not finite_overflow:
                error.gradient_diagnostic = {
                    name: dict(
                        finite=bool(torch.isfinite(p.grad).all()),
                        max_abs=float(p.grad.abs().max()),
                        norm64=float(p.grad.double().norm()),
                        parameter_finite=bool(torch.isfinite(p).all()),
                    )
                    for name, p in model.named_parameters()
                    if p.grad is not None
                }
                raise
        if clip_value:
            nn.utils.clip_grad_value_(
                (p for p in model.parameters() if p.requires_grad), 0.1
            )
        opt.step()
        return norm.detach()

    def wm_update(self):
        sampler = (
            self.buffer.sample_complete_windows
            if self.args.wm_window_sampling == "complete"
            else self.buffer.sample_windows
        )
        w = sampler(self.args.wm_batch, self.args.wm_window)
        (loss, last), g = self._call(
            "world_gradient",
            self._world_grad,
            parameters(self.wm),
            buffers(self.wm),
            jax.tree.map(to_jax, w),
        )
        self.last_world_gradient_norm = self._apply(self.wm, self.opt_wm, g, distributed=self.distributed)
        loss, last = to_torch(loss), to_torch(last)
        mask = w["mask"][:, -1]
        return loss / (
            1 if self.args.wm_loss_reduction == "mean" else self.args.wm_window
        ), (last * mask).sum() / mask.sum().clamp(min=1)

    def policy_update(self):
        # Use the exact native logical-batch sampling and RNG draw order.
        start, history = self.sample_valid_starts(self.args.pi_batch)
        with torch.no_grad():
            obs = self.mdp.add_noise(
                self.mdp.obs(
                    unflatten_state(history["s"]),
                    history["a_prev"],
                    history["xi"],
                    history["f"],
                )
            )
            noise = torch.stack(
                [
                    self.mdp.add_noise(
                        torch.zeros(
                            self.args.pi_batch,
                            self.mdp.obs_dim,
                            device=self.dev,
                        )
                    )
                    for _ in range(self.HZ)
                ]
            )
        motion_data, start_data = self._motion, start
        if getattr(self.motion, "compact_reference", False):
            with torch.no_grad():
                options = {"reward_only_body": True} if getattr(self.motion, "stationary_compact_reference", False) else {}
                local_motion, start_data = self.motion.local_actor_reference(start, self.HZ, self.K, **options)
                motion_data = jax.tree.map(to_jax, local_motion)
            if self._native_critic_reference is not None:
                motion_data["native_critic_reference"] = self._native_critic_reference
                start_data["native_f"] = start["f"]
        layer = self.pi.net.layers[0]
        expert_scale = getattr(layer, "routed_expert_output_scale", None)
        routing_inputs = ()
        if self._entmax_k or expert_scale is not None:
            routing_inputs = (
                jnp.asarray(layer.stage2_entmax_progress, jnp.float32) if self._entmax_k else None,
                jnp.asarray(expert_scale, jnp.float32) if expert_scale is not None else None,
            )
        (loss, aux), g = self._call(
            "actor_gradient",
            self._actor_grad,
            *self._actor_parameters(),
            buffers(self.pi),
            parameters(self.wm),
            buffers(self.wm),
            parameters(self.critic),
            buffers(self.critic),
            motion_data,
            jax.tree.map(to_jax, start_data),
            to_jax(obs),
            to_jax(noise),
            *routing_inputs,
        )
        if getattr(self.mdp.cfg, "tracking_recipe", "native") not in ("native", "supermimic_official"):
            self.last_tracking_imagination_terms = {
                name.removeprefix("tracking_"): to_torch(value)
                for name, value in aux.items()
                if name.startswith("tracking_")
            }
        gn = self._apply(self.pi, self.opt_pi, g, clip_value=True, distributed=self.distributed)
        value_loss = torch.zeros((), device=self.dev)
        if not self.args.no_critic:
            x = to_torch(aux["x"])
            if self.distributed is None:
                self.critic.norm.update(x)
            else:
                self.distributed.update_norms(((self.critic.norm, x),))
            cb = buffers(self.critic)
            values = self._call(
                "critic_values",
                self._critic_values,
                parameters(self.critic),
                cb,
                aux["x"],
            )

            target = (
                jax_lambda_returns(
                    aux["reward"], aux["done"], values,
                    self.args.gamma, self.args.lam,
                ) if self._reference_execution else self._call(
                    "lambda_targets", self._lambda_targets,
                    aux["reward"], aux["done"], values,
                )
            ).reshape(-1)
            if self._value_upper_bound is not None:
                target_count = (target > self._value_upper_bound).sum()
                boot_count = aux["bootstrap_above_count"]
                self.last_value_bound_stats = dict(
                    bootstrap_above_count=to_torch(boot_count),
                    bootstrap_sample_count=self.args.pi_batch,
                    bootstrap_clipped_fraction=to_torch(
                        boot_count / self.args.pi_batch
                    ),
                    bootstrap_raw_max=to_torch(aux["bootstrap_raw_max"]),
                    target_above_count=to_torch(target_count),
                    target_sample_count=target.size,
                    target_clipped_fraction=to_torch(
                        target_count / target.size
                    ),
                    target_raw_max=to_torch(target.max()),
                )
            target = jax_upper_bound(target, self._value_upper_bound)
            xflat = aux["x"][:-1].reshape(-1, x.shape[-1])
            for _ in range(self.args.critic_epochs):
                for ids in torch.randperm(len(target), device=self.dev).chunk(
                    self.args.critic_minibatches
                ):
                    ii = to_jax(ids)
                    vl, vg = self._call(
                        "critic_gradient",
                        self._critic_grad,
                        parameters(self.critic),
                        cb,
                        *((xflat[ii], target[ii]) if self._reference_execution
                          else (xflat, target, ii)),
                    )
                    self._apply(self.critic, self.opt_v, vg, distributed=self.distributed)
                    value_loss = to_torch(vl)
        return (
            to_torch(loss),
            value_loss,
            to_torch(aux["ir"]),
            gn,
            to_torch(aux["surv"]),
        )
