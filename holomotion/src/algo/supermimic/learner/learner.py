# Adapted from zita-ch/supermimic_vibed, a1508d42c9d1699a52e8233ab16d08c488441ab9.
# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see LICENSE.vibed.

"""Pinned reference world-model, actor, and critic updates.

The update equations are kept together as one reference recipe.
The framework runner owns physics, HDF5 data, clocks and validation.
"""

import time

import torch
from torch import nn

from holomotion.src.env.reference_tracking.mdp import (
    CRITIC_EXTRA,
    INV_DIM,
    MAX_STEP_REWARD,
    normalize_xi,
    unflatten_state,
)

from holomotion.src.algo.supermimic.learner.imagination import set_requires_grad
from holomotion.src.algo.supermimic.models.networks import Critic, Policy, WorldModel
from holomotion.src.algo.supermimic.learner.value_bound import torch_bound_stats, torch_lambda_returns, torch_upper_bound


class ReferenceLearner:
    _torch_world_loss = True

    def __init__(self, args, motion, mdp, buffer):
        self.args, self.motion, self.mdp, self.buffer = (
            args,
            motion,
            mdp,
            buffer,
        )
        self.dev = args.device
        self._value_upper_bound = (
            mdp.max_step_reward / (1 - args.gamma)
            if getattr(args, "value_upper_bound", False)
            else None
        )
        self.K, self.Hh, self.HZ = args.goal_frames, args.hist, args.horizon
        goal_dim = 73 * self.K
        actuator_context_extra = int(getattr(args, "actuator_model", None) == "mixed")
        selected_critic = None
        if getattr(args, "critic_model", "mlp") == "dense_transformer":
            from holomotion.src.algo.supermimic.runtime.reproducibility import isolated_rng
            from holomotion.src.algo.supermimic.models.critic_transformer import DenseTransformerCritic

            with isolated_rng(self.dev):
                selected_critic = DenseTransformerCritic(
                    INV_DIM + CRITIC_EXTRA + actuator_context_extra, goal_dim
                ).to(self.dev)
        selected_world = None
        if getattr(args, "world_model", "mlp") == "dense_transformer":
            from holomotion.src.algo.supermimic.runtime.reproducibility import isolated_rng
            from holomotion.src.algo.supermimic.models.world_transformer import DenseTransformerWorldModel

            # Dynamics initialization must not depend on the selected actor.
            with isolated_rng(self.dev):
                selected_world = DenseTransformerWorldModel().to(self.dev)
        if getattr(args, "wm_context", "compact") == "expanded":
            from holomotion.src.algo.supermimic.runtime.reproducibility import isolated_rng
            from holomotion.src.algo.supermimic.models.world_ablation import ExpandedPhysicsContext

            with isolated_rng(self.dev):
                selected_world = WorldModel(
                    context_encoder=ExpandedPhysicsContext(mdp.physics_context)
                ).to(self.dev)
        self.wm = WorldModel(
            context_extra=actuator_context_extra,
            activation=getattr(args, "wm_activation", "silu"),
            prediction_mode=getattr(args, "wm_prediction", "state_delta"),
            control_dt=getattr(mdp, "control_dt", 0.02),
            control_substeps=getattr(mdp, "control_substeps", 4),
        ).to(self.dev)
        if getattr(args, "actor", "mlp") == "shared_transformer":
            from holomotion.src.algo.supermimic.models.transformer import SharedTransformerPolicy

            self.pi = SharedTransformerPolicy(
                mdp.obs_dim,
                goal_dim,
                hist=self.Hh,
                kv_reuse=args.kv_reuse,
                options=dict(
                    num_fine_experts=getattr(args, "actor_fine_experts", 0),
                    top_k=getattr(args, "actor_top_k", 0),
                ),
                action_head_scale=getattr(args, "actor_head_scale", 0.01),
                input_representation=getattr(
                    args, "actor_input", "supermimic"
                ),
            ).to(self.dev)
        else:
            self.pi = Policy(mdp.obs_dim, goal_dim, hist=self.Hh).to(self.dev)
        self.critic = Critic(INV_DIM + CRITIC_EXTRA + actuator_context_extra + goal_dim).to(self.dev)
        if selected_world is not None:
            # Keep baseline actor/critic initialization and subsequent random
            # draws unchanged when only the dynamics architecture is varied.
            self.wm = selected_world
        if selected_critic is not None:
            self.critic = selected_critic
        muon_scope = getattr(args, "muon_scope", "none")
        if muon_scope in ("public", "world", "critic"):
            from holomotion.src.algo.supermimic.learner.joint_optimizer import make_muon_optimizer

        self.opt_wm = (
            make_muon_optimizer(self.wm, lr=args.lr)
            if muon_scope in ("public", "world")
            else torch.optim.Adam(self.wm.parameters(), lr=args.lr)
        )
        parent = getattr(args, "frozen_parent_policy", None)
        if parent is not None:
            from holomotion.src.algo.supermimic.models.frozen_moe import configure_frozen_actor, migrate_shared_actor
            source = torch.load(parent, map_location="cpu", weights_only=True)
            migrate_shared_actor(self.pi, source["pi"])
            configure_frozen_actor(self.pi)
        if getattr(args, "frozen_moe", False):
            from holomotion.src.algo.supermimic.models.frozen_moe import configure_frozen_actor
            configure_frozen_actor(self.pi, train_shared=getattr(args, "train_shared_moe", False))
        if getattr(args, "stage3_bank", None) is not None:
            from holomotion.src.algo.supermimic.models.stage3 import initialize
            initialize(self, args, mdp)
        self.opt_pi = self._make_actor_optimizer()
        self.opt_v = (
            make_muon_optimizer(self.critic, lr=args.lr)
            if muon_scope == "critic"
            else torch.optim.Adam(self.critic.parameters(), lr=args.lr)
        )
        self._configure_policy_ema()
        self.ERR_FLOOR = torch.tensor(
            [0.003] * 3
            + [0.005] * 3
            + [0.02] * 3
            + [0.05] * 3
            + [0.003] * 29
            + [0.05] * 29,
            device=self.dev,
        )
        if getattr(args, "wm_normalization", "online") == "frozen":
            from holomotion.src.algo.supermimic.models.world_ablation import ClampedWorldNorm

            self.wm.in_norm = ClampedWorldNorm(
                self.wm.in_dim,
                torch.full((self.wm.in_dim,), 0.01, device=self.dev),
            ).to(self.dev)
            self.wm.out_norm = ClampedWorldNorm(
                self.ERR_FLOOR.numel(), self.ERR_FLOOR.clone()
            ).to(self.dev)
        self.PROFILE = False
        self._world_loss_graph = None
        for target, name in (
            ("world_loss", "_world_loss"),
            ("imag_step", "_imag_step"),
            ("reward_term", "_reward_term"),
            ("critic_input_c", "_critic_input"),
        ):
            fn = getattr(self, name)
            if target == "imag_step" and getattr(self.pi, "fast_kv", False):
                fn = self._imag_step_with_policy_state
                fn = torch.compile(fn, dynamic=True) if args.compile else fn
            elif args.compile and not (
                target == "imag_step" and hasattr(self.pi, "begin_imagination")
            ):
                fn = torch.compile(fn)
            setattr(self, target, fn)
        if (
            getattr(args, "training_cuda_graph", False)
            and self._torch_world_loss
        ):
            from holomotion.src.env.reference_tracking import (
                fixed_step_graph,
            )

            self.wm.in_norm.keep_variance_storage = True
            self.wm.out_norm.keep_variance_storage = True
            self._world_loss_graph = fixed_step_graph.FixedStepGraph(
                "world_loss", self._world_loss_backward, self.wm.parameters()
            )

    def _configure_policy_ema(self):
        self.policy_ema = None
        if getattr(self.args, "policy_eval_ema", False):
            from holomotion.src.algo.supermimic.learner.policy_ema import PolicyEMA

            self.policy_ema = PolicyEMA(
                self.pi, self.opt_pi, self.args.policy_eval_ema_decay
            )

    def enter_routed_stage(self):
        """Replace the shared network in place, preserving the policy object."""
        from holomotion.src.algo.supermimic.models.frozen_moe import configure_frozen_actor, migrate_shared_actor
        from holomotion.src.algo.supermimic.runtime.reproducibility import isolated_rng
        from holomotion.src.algo.supermimic.models.transformer import SharedTransformerPolicy

        old = self.pi
        with isolated_rng(self.dev):
            routed = SharedTransformerPolicy(
                self.mdp.obs_dim, 73 * self.K, hist=self.Hh,
                kv_reuse=self.args.kv_reuse,
                options={"num_fine_experts": 2, "top_k": 2},
                input_representation=self.args.actor_input,
                action_head_scale=getattr(self.args, "actor_head_scale", 0.01),
            ).to(self.dev)
        migrate_shared_actor(routed, old.state_dict())
        old.net = routed.net
        configure_frozen_actor(old)
        self.opt_pi = self._make_actor_optimizer()
        # Bind a fresh shadow and hook to the routed optimizer.
        self._configure_policy_ema()

    def _make_actor_optimizer(self):
        router_only = (getattr(self.args, "stage3_bank", None) is not None
                       and not self.args.stage3_train_experts)
        if not router_only and getattr(self.args, "muon_scope", "none") in ("public", "actor"):
            from holomotion.src.algo.supermimic.learner.joint_optimizer import make_muon_optimizer

            return make_muon_optimizer(self.pi, lr=self.args.lr, betas=(0.9, 0.95))
        return torch.optim.Adam(
            (p for p in self.pi.parameters() if p.requires_grad),
            lr=self.args.lr,
            betas=(0.9, 0.95),
        )
    def set_learning_rate(self, rate):
        layers = getattr(getattr(self.pi, "net", None), "layers", ())
        routed = bool(layers) and hasattr(layers[0], "shared_experts")
        actor_rate = rate if routed else rate * getattr(self.args, "shared_actor_lr_multiplier", 1.0)
        for optimizer, value in ((self.opt_wm, rate), (self.opt_pi, actor_rate), (self.opt_v, rate)):
            for group in optimizer.param_groups:
                group["lr"] = value

    def _wm_rollout(self, s, a, xi):
        S = unflatten_state(s[:, 0])
        preds = []
        for j in range(self.args.wm_window):
            S = self.wm.step(S, a[:, j], normalize_xi(xi[:, j]))
            preds.append(S)
        return tuple((torch.stack([P[i] for P in preds], 1) for i in range(6)))

    def _wm_err(self, S_hat, s1, mask):
        std = torch.maximum(self.wm.out_norm.std(), self.ERR_FLOOR)
        e = (self.wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2
        e = e.mean(-1)
        loss = (e * mask).sum() / s1.shape[0]
        if getattr(self.args, "wm_loss_reduction", "sum") == "mean":
            loss = loss / mask.shape[1]
        return (loss, e[:, -1])

    def _world_loss(self, s, a, xi, s1, mask):
        return self._wm_err(self._wm_rollout(s, a, xi), s1, mask)

    def _imag_step(
        self, S, o_hist, a_prev, f, xi, xi_n, g, observation_noise=None
    ):
        a = (
            self.pi.imagined_action(o_hist[:, -1], g)
            if hasattr(self.pi, "imagined_action")
            else self.pi(o_hist, g)
        )
        S1 = self.wm.step(S, a, xi_n)
        f1 = f + 1
        o1 = self.mdp.obs(S1, a, xi, f1)
        o1 = (
            self.mdp.add_noise(o1)
            if observation_noise is None
            else o1 + observation_noise
        )
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return (S1, a, o_hist, f1, self.motion.goal(f1, self.K))

    def _imag_step_with_policy_state(
        self,
        S,
        o_hist,
        a_prev,
        f,
        xi,
        xi_n,
        g,
        observation_noise,
        policy_state,
    ):
        a, policy_state = self.pi.training_step(
            self.pi._token(o_hist[:, -1], g), policy_state
        )
        S1 = self.wm.step(S, a, xi_n)
        f1 = f + 1
        o1 = self.mdp.obs(S1, a, xi, f1) + observation_noise
        o_hist = o1.unsqueeze(1)
        return S1, a, o_hist, f1, self.motion.goal(f1, self.K), policy_state

    def _reward_term(self, S, f, a, a_prev):
        return (
            self.mdp.reward(S, f, a, a_prev),
            self.mdp.soft_termination(S, f),
        )

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

    def _world_loss_backward(self, *inputs):
        loss, e_last = self.world_loss(*inputs)
        self.opt_wm.zero_grad(set_to_none=True)
        # Each graph replay writes fresh gradients to the buffers created
        # from grad=None. Clipping and Adam consume them on the same stream.
        loss.backward()
        return loss, e_last

    def wm_update(self):
        if getattr(self.args, "wm_window_sampling", "prefix") == "complete":
            w = self.buffer.sample_complete_windows(
                self.args.wm_batch, self.args.wm_window
            )
        else:
            w = self.buffer.sample_windows(
                self.args.wm_batch, self.args.wm_window
            )
        inputs = (w["s"], w["a"], w["xi"], w["s1"], w["mask"])
        if self._world_loss_graph is None:
            loss, e_last = self._world_loss_backward(*inputs)
        else:
            loss, e_last = self._world_loss_graph(*inputs)
        self.last_world_gradient_norm = nn.utils.clip_grad_norm_(
            self.wm.parameters(), 1.0
        ).detach()
        if not torch.isfinite(self.last_world_gradient_norm):
            raise FloatingPointError("Nonfinite world-model gradient")
        self.opt_wm.step()
        m = w["mask"][:, -1]
        return (
            loss.detach()
            / (
                1
                if getattr(self.args, "wm_loss_reduction", "sum") == "mean"
                else self.args.wm_window
            ),
            (e_last.detach() * m).sum() / m.sum().clamp(min=1),
        )

    def sample_valid_starts(self, B: int):
        (starts, hists, n) = ([], [], 0)
        attempts = 0
        while n < B:
            attempts += 1
            if attempts > 64:
                raise ValueError(
                    "Replay does not provide enough starts with a complete imagination horizon"
                )
            (s, h) = self.buffer.sample_starts(2 * B, self.Hh)
            f = s["f"]
            ok = f + self.HZ <= self.motion.clip_end[self.motion.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            (
                starts.append({k: v[idx] for (k, v) in s.items()}),
                hists.append({k: v[idx] for (k, v) in h.items()}),
            )
            n += len(idx)
        cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}
        return (cat(starts), cat(hists))

    def policy_update(self):
        if (
            hasattr(self.pi, "begin_imagination")
            or getattr(self.args, "pi_microbatch", self.args.pi_batch)
            < self.args.pi_batch
        ):
            from holomotion.src.algo.supermimic.learner.imagination import policy_update_microbatched

            return policy_update_microbatched(self)
        if self.PROFILE:
            torch.cuda.synchronize()
            tq0 = time.time()
        (s, h) = self.sample_valid_starts(self.args.pi_batch)
        S = unflatten_state(s["s"])
        (xi, f, a_prev) = (s["xi"], s["f"], s["a_prev"])
        xi_n = normalize_xi(xi)
        with torch.no_grad():
            o_hist = self.mdp.obs(
                unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"]
            )
        o_hist = self.mdp.add_noise(o_hist)
        set_requires_grad(self.wm, False)
        set_requires_grad(self.critic, False)
        B = self.args.pi_batch
        g0 = self.motion.goal(f, self.K)
        g = g0
        S0 = S
        (Ss, As, Aps, Fs, Gs) = ([], [], [], [], [])
        for t in range(self.HZ):
            Aps.append(a_prev)
            (S, a_prev, o_hist, f, g) = self.imag_step(
                S, o_hist, a_prev, f, xi, xi_n, g
            )
            (Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g))
        flat = lambda xs: torch.stack(xs).flatten(0, 1)
        S_all = tuple((flat([St[i] for St in Ss]) for i in range(6)))
        f_all = flat(Fs)
        (r, d) = self.reward_term(S_all, f_all, flat(As), flat(Aps))
        (r, d) = (r.view(self.HZ, B), d.view(self.HZ, B))
        alive = torch.cumprod(1 - d, 0)
        c_t = torch.cat((torch.ones(1, B, device=self.dev), alive[:-1]), 0)
        disc = self.args.gamma ** torch.arange(
            self.HZ, device=self.dev, dtype=torch.float32
        ).unsqueeze(-1)
        J = (disc * c_t * r).sum(0)
        c = alive[-1]
        r_sum = (c_t * r).detach().sum(0)
        (rews, dones) = (r.detach(), d.detach())
        if not self.args.no_critic:
            raw_bootstrap = self.critic(self._critic_input(S, f, xi_n, g))
            bootstrap = torch_upper_bound(raw_bootstrap, self._value_upper_bound)
            if self._value_upper_bound is not None:
                self.last_value_bound_stats = torch_bound_stats(
                    raw_bootstrap, self._value_upper_bound, "bootstrap"
                )
            J = J + self.args.gamma**self.HZ * c * bootstrap
        loss = -J.mean()
        if self.PROFILE:
            torch.cuda.synchronize()
            tq1 = time.time()
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        if self.PROFILE:
            torch.cuda.synchronize()
            tq2 = time.time()
        gn = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
        if not torch.isfinite(gn):
            raise FloatingPointError(
                "Nonfinite reference-policy gradient; candidate rejected"
            )
        self.opt_pi.step()
        set_requires_grad(self.wm, True)
        set_requires_grad(self.critic, True)
        v_loss = torch.zeros(())
        if not self.args.no_critic:
            with torch.no_grad():
                S_c = tuple(
                    (
                        torch.cat(
                            (
                                S0[i].unsqueeze(0),
                                torch.stack([St[i].detach() for St in Ss]),
                            ),
                            0,
                        ).flatten(0, 1)
                        for i in range(6)
                    )
                )
                f_c = torch.cat(
                    (s["f"].unsqueeze(0), torch.stack(Fs)), 0
                ).flatten()
                g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(
                    0, 1
                )
                xi_c = (
                    xi_n.unsqueeze(0).expand(self.HZ + 1, -1, -1).flatten(0, 1)
                )
                X = self.critic_input_c(S_c, f_c, xi_c, g_c).view(
                    self.HZ + 1, B, -1
                )
            self.critic.norm.update(X)
            with torch.no_grad():
                V = self.critic(X)
                targets = torch_lambda_returns(
                    rews, dones, V, self.args.gamma, self.args.lam
                )
                if self._value_upper_bound is not None:
                    self.last_value_bound_stats.update(torch_bound_stats(
                        targets, self._value_upper_bound, "target"
                    ))
                targets = torch_upper_bound(targets, self._value_upper_bound)
            (Xf, Yf) = (X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1))
            n = Xf.shape[0]
            mb = n // self.args.critic_minibatches
            for _ in range(self.args.critic_epochs):
                perm = torch.randperm(n, device=self.dev)
                for i in range(self.args.critic_minibatches):
                    idx = perm[i * mb : (i + 1) * mb]
                    v_loss = ((self.critic(Xf[idx]) - Yf[idx]) ** 2).mean()
                    self.opt_v.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                    self.opt_v.step()
        if self.PROFILE:
            torch.cuda.synchronize()
            print(
                f"[prof] imagine fwd {1000.0 * (tq1 - tq0):.0f} ms | bwd {1000.0 * (tq2 - tq1):.0f} ms | critic {1000.0 * (time.time() - tq2):.0f} ms",
                flush=True,
            )
        return (
            loss.detach(),
            v_loss.detach(),
            (r_sum / self.HZ / 0.1).mean(),
            gn.detach(),
            c.mean().detach(),
        )
