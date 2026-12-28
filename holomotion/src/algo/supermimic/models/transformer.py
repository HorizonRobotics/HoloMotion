"""Shared-expert actor with matched recomputation and differentiable KV reuse.

Both arms use the complete SuperMimic observation and goal. Collection and
scoring use identical streaming attention. Only imagination execution differs.
With one attention layer, sliding token recomputation matches KV reuse.
"""

from contextlib import nullcontext

import torch
from torch import nn

from holomotion.src.algo.supermimic.models import networks
from holomotion.src.algo.supermimic.models.networks import RunningNorm
from holomotion.src.algo.supermimic.models.reference_router import reference_motion_indices
from holomotion.src.models.layers.attention import (
    apply_rotary_pos_emb,
    rotate_half,
)
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
from holomotion.src.models.policies.ppo.moe import GroupedMoETransformerPolicy


class _SingleExpertRouter(nn.Module):
    """One candidate always receives unit normalized routing weight."""

    def forward(self, x):
        return x.new_zeros((*x.shape[:-1], 1))


class _ReferenceRoutedTransformer(GroupedMoETransformerPolicy):
    def __init__(self, input_dim, output_dim, config, reference_indices):
        super().__init__(input_dim, output_dim, config)
        self.register_buffer(
            "_reference_indices",
            torch.tensor(reference_indices, dtype=torch.long),
            persistent=False,
        )
        for layer in self.layers:
            layer.require_router_x = True
            if layer.num_fine_experts > 1:
                layer.router = nn.Linear(
                    len(reference_indices), layer.num_fine_experts, bias=False
                )
                layer.router.requires_grad_(not layer.freeze_router)

    def _compute_router_hidden(self, token):
        return token.index_select(-1, self._reference_indices)


class SharedTransformerPolicy(nn.Module):
    def __init__(
        self,
        obs_dim,
        goal_dim,
        hist=10,
        *,
        kv_reuse=False,
        options=None,
        input_representation="supermimic",
        action_head_scale=0.01,
    ):
        super().__init__()
        self.hist, self.kv_reuse = hist, kv_reuse
        self.input_representation = input_representation
        self.fast_kv = kv_reuse
        cfg = dict(
            num_fine_experts=0,
            num_shared_experts=1,
            top_k=0,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            n_layers=1,
            obs_embed_mlp_hidden=2048,
            dense_layer_at_first=False,
            ff_mult=0.5,
            ff_mult_dense=4,
            use_gated_attn=True,
            max_ctx_len=hist,
            rope_max_seq_len=65536,
            attn_dropout=0.0,
            mlp_dropout=0.0,
        )
        cfg.update(options or {})
        routed_cfg = None
        if cfg["num_fine_experts"] > 0:
            if not 1 <= cfg["top_k"] <= cfg["num_fine_experts"]:
                raise ValueError(
                    "top_k must be between 1 and num_fine_experts"
                )
            routed_cfg = dict(cfg, sparse_expert_backend="loop")
            # Build the identical shared-only actor first. Adding routed
            # capacity must not perturb its backbone or downstream RNG.
            cfg = dict(cfg, num_fine_experts=0, top_k=0)
        elif cfg["num_fine_experts"] != 0 or cfg["top_k"] != 0:
            raise ValueError("Zero fine experts requires top_k=0")
        if cfg["n_layers"] != 1:
            raise ValueError(
                "Matched sliding recomputation requires one layer"
            )
        original_input = input_representation != "supermimic"
        if input_representation == "original_moe" and (goal_dim not in (292, 730) or obs_dim != 134 + 47 * (goal_dim // 73)):
            raise ValueError(
                "Original MoE actor requires matching 4- or 10-frame input and critic goal"
            )
        self.net = GroupedMoETransformerPolicy(
            93 + goal_dim if original_input else obs_dim + goal_dim, 29, cfg
        )
        # Match SuperMimic's small initial action scale in both arms.
        with torch.no_grad():
            self.net.action_mu_head[-1].weight.mul_(action_head_scale)
            self.net.action_mu_head[-1].bias.zero_()
        if original_input:
            # Advance the outer RNG exactly as the matched 823-input actor.
            # Keep a native fan-in=604 input projection; all other weights match.
            matched = self.net
            with torch.random.fork_rng(devices=[]):
                self.net = GroupedMoETransformerPolicy(obs_dim, 29, cfg)
            before = matched.state_dict()
            with torch.no_grad():
                for name, value in self.net.state_dict().items():
                    if name not in ("obs_embed.0.weight", "obs_embed.0.bias"):
                        value.copy_(before[name])
        if routed_cfg is not None:
            shared = self.net
            with torch.random.fork_rng(devices=[]):
                expert_rng = torch.get_rng_state()
                routed = _ReferenceRoutedTransformer(
                    obs_dim if original_input else obs_dim + goal_dim,
                    29,
                    routed_cfg,
                    reference_motion_indices(input_representation, obs_dim, goal_dim),
                )
                source = shared.state_dict()
                with torch.no_grad():
                    for name, value in routed.state_dict().items():
                        source_name = name.replace(".shared_experts.", ".mlp.")
                        if source_name in source:
                            value.copy_(source[source_name])
                    # Initialize each ordinary expert as a pair of matrices,
                    # independent of the size of the expert bank.
                    torch.set_rng_state(expert_rng)
                    for layer in routed.layers:
                        for gate_up, down in zip(
                            layer.gate_up_proj, layer.down_proj, strict=True
                        ):
                            nn.init.xavier_uniform_(gate_up)
                            nn.init.xavier_uniform_(down)
                        if routed_cfg["num_fine_experts"] == 1:
                            layer.router = _SingleExpertRouter()
            self.net = routed
        self.obs_norm, self.goal_norm = (
            RunningNorm(obs_dim),
            RunningNorm(goal_dim),
        )
        self._rollout = None
        self._imagined = None

    def _amp(self, x):
        return (
            torch.autocast("cuda", dtype=networks.AMP_DTYPE)
            if x.is_cuda and networks.AMP_DTYPE is not None
            else nullcontext()
        )

    def _token(self, obs, goal):
        if self.input_representation != "supermimic":
            return self.obs_norm(obs)
        return torch.cat((self.obs_norm(obs), self.goal_norm(goal)), -1)

    def _empty(self, token):
        net = self.net
        dtype = (
            networks.AMP_DTYPE
            if token.is_cuda and networks.AMP_DTYPE
            else token.dtype
        )
        cache = torch.zeros(
            net.n_layers,
            2,
            token.shape[0],
            net.max_ctx_len,
            net.n_kv_heads,
            net.head_dim,
            device=token.device,
            dtype=dtype,
        )
        pos = torch.zeros(
            token.shape[0], device=token.device, dtype=torch.long
        )
        return cache, pos

    def _step(self, token, state):
        cache, pos = state
        # A long table covers every complete evaluation clip without resets.
        with self._amp(token):
            action, cache = self.net._forward_inference_onnx(
                token, cache, pos, functional_cache=True
            )
        return action.float(), (cache, pos + 1)

    def set_routed_expert_output_scale(self, scale):
        layer, = self.net.layers
        if not hasattr(layer, "shared_experts") or not 0.0 <= scale <= 1.0:
            raise ValueError("Expected a routed actor and an expert output scale in [0, 1]")
        layer.routed_expert_output_scale = scale

    def begin_rollout(self):
        self._rollout = None

    def rollout_action(self, obs, goal, fresh=None):
        token = self._token(obs, goal)
        if self._rollout is None:
            self._rollout = self._empty(token)
        cache, pos = self._rollout
        if fresh is not None:
            cache = cache * (~fresh)[None, None, :, None, None, None]
            pos = torch.where(fresh, torch.zeros_like(pos), pos)
        action, self._rollout = self._step(token, (cache, pos))
        return action

    def begin_imagination(self, observations, goals):
        # Prefix excludes the current observation, which imagined_action adds.
        tokens = self._token(observations, goals)
        if self.kv_reuse:
            self._imagined = self.prefill_training(tokens[:, :-1])
        else:
            self._imagined = tokens[:, :-1]

    def imagined_action(self, obs, goal):
        token = self._token(obs, goal)
        if self.kv_reuse:
            action, self._imagined = self.training_step(token, self._imagined)
            return action
        tokens = torch.cat((self._imagined, token[:, None]), 1)
        tokens = tokens[:, -self.net.max_ctx_len :]
        self._imagined = tokens
        with self._amp(token):
            return self.net.sequence_mu(tokens)[:, -1].float()

    def prefill_training(self, tokens):
        """One-layer prefix K/V depends only on embedded historical inputs.

        Project the whole prefix once. No historical queries, attention,
        shared FFN or action heads are needed to build this state.
        """
        layer = self.net.layers[0]
        attn = layer.attn
        batch, length = tokens.shape[:2]
        with self._amp(tokens):
            h = self.net.obs_embed(tokens)
            kv = attn.kv_proj(layer.norm1(h)).view(
                batch, length, 2, attn.n_kv_heads, attn.head_dim
            )
            k, v = kv[:, :, 0], kv[:, :, 1]
            if attn.use_qk_norm:
                k = attn.k_norm(k)
            k, v = k.transpose(1, 2), v.transpose(1, 2)
            positions = torch.arange(length, device=tokens.device)[
                None
            ].expand(batch, -1)
            cos, sin = self.net.get_cos_sin(h, positions)
            k = k * cos[:, None] + rotate_half(k) * sin[:, None]
        return (
            k,
            v,
            torch.full(
                (batch,), length, device=tokens.device, dtype=torch.long
            ),
        )

    def training_step(self, token, state):
        """Functional valid-token cache keeps FlashAttention and temporal gradients.

        Imagination starts have the same prefix length. Every stored entry is
        valid, so single-query attention requires no padding/causal mask.
        Collection still owns the separate per-environment ring buffer.
        """
        k_past, v_past, position = state
        layer = self.net.layers[0]
        attn = layer.attn
        batch = token.shape[0]
        with self._amp(token):
            h = self.net.obs_embed(token)[:, None]
            normalized = layer.norm1(h)
            q = attn.q_proj(normalized).view(
                batch, 1, attn.n_heads, attn.head_dim
            )
            kv = attn.kv_proj(normalized).view(
                batch, 1, 2, attn.n_kv_heads, attn.head_dim
            )
            k, v = kv[:, :, 0], kv[:, :, 1]
            if attn.use_qk_norm:
                q, k = attn.q_norm(q), attn.k_norm(k)
            cos, sin = self.net.get_cos_sin(h, position[:, None])
            q, k = apply_rotary_pos_emb(
                q.transpose(1, 2), k.transpose(1, 2), cos, sin
            )
            k = torch.cat((k_past, k), 2)[:, :, -self.net.max_ctx_len :]
            v = torch.cat((v_past, v.transpose(1, 2)), 2)[
                :, :, -self.net.max_ctx_len :
            ]
            attended = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=False, enable_gqa=True
            )
            if attn.use_gated_attn and attn.gated_attn_type == "headwise":
                gate = torch.sigmoid(attn.gate_proj(normalized)).transpose(
                    1, 2
                )[..., None]
                attended = attended * gate
            attended = attended.transpose(1, 2).contiguous().view(batch, 1, -1)
            if attn.use_gated_attn and attn.gated_attn_type != "headwise":
                attended = attended * torch.sigmoid(attn.gate_proj(normalized))
            h = h + attn.o_proj(attended)
            normalized = layer.norm2(h)
            if isinstance(layer, GroupedMoEBlock):
                router_x = self.net._compute_router_hidden(token[:, None])
                h = h + layer.compute_moe_ffn(normalized, router_x=router_x)
            else:
                h = h + layer.mlp_dropout(layer.mlp(normalized))
            action = self.net.action_mu_head(self.net.norm_f(h)[:, 0]).float()
        return action, (k, v, position + 1)

    def end_imagination(self):
        self._imagined = None

    def forward(self, obs_hist, goal):
        # Stateless compatibility path; real collection/evaluation use the
        # explicit stream above, with actual time-specific reference goals.
        tokens = self._token(
            obs_hist, goal[:, None].expand(-1, obs_hist.shape[1], -1)
        )
        with self._amp(tokens):
            return self.net.sequence_mu(tokens)[:, -1].float()
