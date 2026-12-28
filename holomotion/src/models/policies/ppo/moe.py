# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.


import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import torch.nn as nn
from contextlib import nullcontext
import torch
from holomotion.src.models.layers.normalization import EmpiricalNormalization
from holomotion.src.models.layers.normalization import RMSNorm
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
from holomotion.src.models.layers.moe_layers import ModernTransformerBlock

class GroupedMoETransformerPolicy(nn.Module):
    """Hybrid Modern Transformer decoder policy with SOTA improvements.
    Structure:
        - Layer 0: Dense MLP (ModernTransformerBlock)
        - Optional final layer: Dense MLP when dense_layer_at_last=True
        - Intermediate layers: MoE MLP (GroupedMoEBlock)
    Features:
        - RealRoPE.
        - RMSNorm: Root Mean Square Normalization.
        - GQA: Grouped Query Attention (configurable n_kv_heads).
        - QK-Norm: RMSNorm on Queries and Keys.
        - Gated Attention: Qwen-style element-wise sigmoid gating.
        - SwiGLU MLP: DeepseekV3MLP for feed-forward.
        - Flash Attention: via F.scaled_dot_product_attention.
        - Gradient Checkpointing: optional for memory efficiency.

    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        module_config_dict: dict,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.module_config_dict = module_config_dict

        self.num_fine_experts = module_config_dict["num_fine_experts"]
        self.num_shared_experts = module_config_dict["num_shared_experts"]
        self.top_k = module_config_dict["top_k"]
        if self.num_fine_experts == 0:
            if self.top_k != 0 or self.num_shared_experts <= 0:
                raise ValueError(
                    "Shared-only training requires top_k=0 and at least "
                    "one shared expert when num_fine_experts=0."
                )
        self.use_dynamic_bias = module_config_dict.get(
            "use_dynamic_bias", False
        )
        self.bias_update_rate = module_config_dict.get(
            "bias_update_rate", 0.001
        )
        self.routing_score_fn = str(
            module_config_dict.get("routing_score_fn", "softmax")
        ).lower()
        self.freeze_router = bool(
            module_config_dict.get("freeze_router", False)
        )
        self.routing_scale = float(
            module_config_dict.get("routing_scale", 1.0)
        )
        self.expert_bias_clip = float(
            module_config_dict.get("expert_bias_clip", 0.0)
        )
        load_balance_cfg = module_config_dict.get("moe_load_balance", {})
        self.moe_load_balance_enabled = bool(
            load_balance_cfg.get("enabled", False)
        )
        self.routed_expert_usage_ema_decay = float(
            module_config_dict.get("routed_expert_usage_ema_decay", 0.99)
        )
        self.routed_expert_usage_ema_dead_threshold = float(
            module_config_dict.get(
                "routed_expert_usage_ema_dead_threshold", 1.0e-6
            )
        )
        inactive_margin_cfg = module_config_dict.get(
            "inactive_expert_margin_to_topk", {}
        )
        selected_margin_cfg = module_config_dict.get(
            "selected_expert_margin_to_unselected", {}
        )
        self.inactive_expert_margin_to_topk_enabled = bool(
            inactive_margin_cfg.get("enabled", False)
        )
        self.inactive_expert_margin_to_topk_ratio_floor = float(
            inactive_margin_cfg.get("ratio_floor", 0.0)
        )
        self.selected_expert_margin_to_unselected_enabled = bool(
            selected_margin_cfg.get("enabled", False)
        )
        self.selected_expert_margin_to_unselected_target = float(
            selected_margin_cfg.get("target", 0.0)
        )
        if self.routing_score_fn not in ("softmax", "sigmoid"):
            raise ValueError(
                f"routing_score_fn must be one of {{'softmax','sigmoid'}}, got {self.routing_score_fn}"
            )
        if self.routing_scale <= 0.0:
            raise ValueError(
                f"routing_scale must be > 0, got {self.routing_scale}"
            )
        if self.expert_bias_clip < 0.0:
            raise ValueError(
                f"expert_bias_clip must be >= 0, got {self.expert_bias_clip}"
            )
        if not (0.0 <= self.routed_expert_usage_ema_decay < 1.0):
            raise ValueError(
                "routed_expert_usage_ema_decay must be in [0, 1), got "
                f"{self.routed_expert_usage_ema_decay}"
            )
        if self.routed_expert_usage_ema_dead_threshold < 0.0:
            raise ValueError(
                "routed_expert_usage_ema_dead_threshold must be >= 0, got "
                f"{self.routed_expert_usage_ema_dead_threshold}"
            )
        if self.selected_expert_margin_to_unselected_target < 0.0:
            raise ValueError(
                "selected_expert_margin_to_unselected.target must be >= 0, "
                f"got {self.selected_expert_margin_to_unselected_target}"
            )
        if not (0.0 <= self.inactive_expert_margin_to_topk_ratio_floor <= 1.0):
            raise ValueError(
                "inactive_expert_margin_to_topk.ratio_floor must be in "
                f"[0, 1], got {self.inactive_expert_margin_to_topk_ratio_floor}"
            )

        _ov = module_config_dict.get("input_dim_override", None)
        self.obs_input_dim = (
            int(_ov) if isinstance(_ov, (int, float)) else None
        )

        self.obs_embed_mlp_hidden = int(
            module_config_dict.get("obs_embed_mlp_hidden", 1024)
        )

        self.d_model = int(module_config_dict.get("d_model", 256))
        self.n_layers = int(module_config_dict.get("n_layers", 4))
        self.dense_layer_at_first = bool(
            module_config_dict.get("dense_layer_at_first", True)
        )
        self.dense_layer_at_last = bool(
            module_config_dict.get("dense_layer_at_last", False)
        )
        self.n_heads = int(module_config_dict.get("n_heads", 4))
        self.n_kv_heads = int(
            module_config_dict.get("n_kv_heads", self.n_heads // 2)
        )
        self.ff_mult = float(module_config_dict.get("ff_mult", 4))
        self.ff_mult_dense = int(
            module_config_dict.get("ff_mult_dense", self.ff_mult * 3)
        )
        self.attn_dropout = float(module_config_dict.get("attn_dropout", 0.0))
        self.mlp_dropout = float(module_config_dict.get("mlp_dropout", 0.0))
        self.max_ctx_len = int(module_config_dict.get("max_ctx_len", 64))
        self.use_qk_norm = module_config_dict.get("use_qk_norm", True)
        self.use_gated_attn = module_config_dict.get("use_gated_attn", True)
        self.gated_attn_type = module_config_dict.get(
            "gated_attn_type", "headwise"
        )
        self.use_checkpointing = module_config_dict.get(
            "use_checkpointing", False
        )
        self.use_future_cross_attn = bool(
            module_config_dict.get("use_future_cross_attn", False)
        )
        self.state_obs_dim = int(
            module_config_dict.get(
                "state_obs_dim", self.obs_input_dim or self.input_dim
            )
        )
        self.future_seq_len = int(module_config_dict.get("future_seq_len", 0))
        self.future_token_dim = int(
            module_config_dict.get("future_token_dim", 0)
        )

        self.head_dim = self.d_model // self.n_heads
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim, got head_dim={self.head_dim}"
            )

        # RoPE configuration (used in both sequence and KV-cached single-step inference)
        self.rope_theta = float(module_config_dict.get("rope_theta", 10000.0))
        self.rope_max_seq_len = int(
            module_config_dict.get("rope_max_seq_len", 8192)
        )
        if self.rope_max_seq_len <= 0:
            raise ValueError(
                f"rope_max_seq_len must be positive, got {self.rope_max_seq_len}"
            )
        self.inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                / self.head_dim
            )
        )  # [head_dim//2]
        self.register_buffer("_rope_inv_freq", self.inv_freq, persistent=False)
        self._set_cos_sin_cache(seq_len=self.rope_max_seq_len)

        obs_in = self.obs_input_dim or self.input_dim
        if self.use_future_cross_attn:
            if self.future_seq_len <= 0:
                raise ValueError(
                    "future_seq_len must be positive when use_future_cross_attn=True"
                )
            if self.future_token_dim <= 0:
                raise ValueError(
                    "future_token_dim must be positive when use_future_cross_attn=True"
                )
            self.state_obs_embed = nn.Sequential(
                nn.Linear(self.state_obs_dim, self.obs_embed_mlp_hidden),
                nn.SiLU(),
                nn.Linear(self.obs_embed_mlp_hidden, self.d_model),
            )
            # Keep a single state embedding module so DDP doesn't see unused
            # parameters from an extra unused `obs_embed` in conditional mode.
            self.obs_embed = self.state_obs_embed
            self.future_obs_embed = nn.Sequential(
                nn.Linear(self.future_token_dim, self.obs_embed_mlp_hidden),
                nn.SiLU(),
                nn.Linear(self.obs_embed_mlp_hidden, self.d_model),
            )
            self.future_pos_embed = nn.Embedding(
                self.future_seq_len, self.d_model
            )
        else:
            self.obs_embed = nn.Sequential(
                nn.Linear(obs_in, self.obs_embed_mlp_hidden),
                nn.SiLU(),
                nn.Linear(self.obs_embed_mlp_hidden, self.d_model),
            )
            self.state_obs_embed = None
            self.future_obs_embed = None
            self.future_pos_embed = None
        # Stack of TransformerBlocks: the first/last layer can be configured
        # as dense, otherwise the layer uses the standard sparse MoE block.
        self.layers = nn.ModuleList()
        for i in range(self.n_layers):
            use_dense_layer = (self.dense_layer_at_first and i == 0) or (
                self.dense_layer_at_last and i == self.n_layers - 1
            )
            shared_only = self.num_fine_experts == 0
            if use_dense_layer or shared_only:
                layer = ModernTransformerBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    n_kv_heads=self.n_kv_heads,
                    ff_mult=(
                        self.ff_mult * self.num_shared_experts
                        if shared_only
                        else self.ff_mult_dense
                    ),
                    use_qk_norm=self.use_qk_norm,
                    use_gated_attn=self.use_gated_attn,
                    gated_attn_type=self.gated_attn_type,
                    attn_dropout=self.attn_dropout,
                    mlp_dropout=self.mlp_dropout,
                    use_cross_attn=self.use_future_cross_attn,
                )
            else:
                layer = GroupedMoEBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    n_kv_heads=self.n_kv_heads,
                    ff_mult=self.ff_mult,
                    use_qk_norm=self.use_qk_norm,
                    use_gated_attn=self.use_gated_attn,
                    gated_attn_type=self.gated_attn_type,
                    attn_dropout=self.attn_dropout,
                    mlp_dropout=self.mlp_dropout,
                    num_fine_experts=self.num_fine_experts,
                    num_shared_experts=self.num_shared_experts,
                    top_k=self.top_k,
                    use_dynamic_bias=self.use_dynamic_bias,
                    bias_update_rate=self.bias_update_rate,
                    routing_score_fn=self.routing_score_fn,
                    freeze_router=self.freeze_router,
                    routing_scale=self.routing_scale,
                    expert_bias_clip=self.expert_bias_clip,
                    moe_load_balance_enabled=self.moe_load_balance_enabled,
                    routed_expert_usage_ema_decay=(
                        self.routed_expert_usage_ema_decay
                    ),
                    routed_expert_usage_ema_dead_threshold=(
                        self.routed_expert_usage_ema_dead_threshold
                    ),
                    inactive_expert_margin_to_topk_enabled=(
                        self.inactive_expert_margin_to_topk_enabled
                    ),
                    inactive_expert_margin_to_topk_ratio_floor=(
                        self.inactive_expert_margin_to_topk_ratio_floor
                    ),
                    selected_expert_margin_to_unselected_enabled=(
                        self.selected_expert_margin_to_unselected_enabled
                    ),
                    selected_expert_margin_to_unselected_target=(
                        self.selected_expert_margin_to_unselected_target
                    ),
                    use_cross_attn=self.use_future_cross_attn,
                    sparse_expert_backend=module_config_dict.get(
                        "sparse_expert_backend", "grouped_mm"
                    ),
                )
            self.layers.append(layer)
        self._last_moe_layer_idx = None
        for layer_idx, layer in enumerate(self.layers):
            if isinstance(layer, GroupedMoEBlock):
                self._last_moe_layer_idx = layer_idx

        self.norm_f = RMSNorm(self.d_model)
        self.action_mu_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.output_dim),
        )
        aux_cfg = module_config_dict.get("aux_state_pred", {})
        self.aux_state_pred_enabled = bool(aux_cfg.get("enabled", False))
        self.aux_contact_dim = int(
            len(aux_cfg.get("keybody_contact_names", []))
        )
        self.aux_keybody_pos_dim = int(
            len(aux_cfg.get("keybody_rel_pos_names", []))
        )
        if self.aux_state_pred_enabled:
            self.aux_vel_head = nn.Linear(self.d_model, 6)
            self.aux_height_head = nn.Linear(self.d_model, 2)
            self.aux_contact_head = (
                nn.Linear(self.d_model, self.aux_contact_dim)
                if self.aux_contact_dim > 0
                else None
            )
            self.aux_ref_keybody_pos_head = (
                nn.Linear(self.d_model, self.aux_keybody_pos_dim * 3)
                if self.aux_keybody_pos_dim > 0
                else None
            )
            self.aux_robot_keybody_pos_head = (
                nn.Linear(self.d_model, self.aux_keybody_pos_dim * 3)
                if self.aux_keybody_pos_dim > 0
                else None
            )
        else:
            self.aux_vel_head = None
            self.aux_height_head = None
            self.aux_contact_head = None
            self.aux_ref_keybody_pos_head = None
            self.aux_robot_keybody_pos_head = None

        # True per-layer KV cache for single-step inference.
        # K/V shapes: [B, n_layers, max_ctx_len, n_kv_heads, head_dim]
        self._k_cache: torch.Tensor | None = None
        self._v_cache: torch.Tensor | None = None
        # Cache state per environment
        self._kv_cache_len: torch.Tensor | None = None  # [B]
        self._kv_cache_write_idx: torch.Tensor | None = None  # [B]
        self._kv_cache_abs_pos: torch.Tensor | None = None  # [B]
        self._prev_last_moe_router_p: torch.Tensor | None = None
        self._prev_last_moe_router_valid: torch.Tensor | None = None
        self._last_moe_router_js_sum: torch.Tensor | None = None
        self._last_moe_router_js_count: torch.Tensor | None = None
        self._last_moe_router_top1_switch_sum: torch.Tensor | None = None
        self._last_moe_router_top1_switch_count: torch.Tensor | None = None
        aux_cmd_cfg = module_config_dict.get("aux_router_command_recon", {})
        self.aux_router_command_recon_enabled = bool(
            aux_cmd_cfg.get("enabled", False)
        )
        self.aux_router_command_recon_output_dim = int(
            aux_cmd_cfg.get("output_dim", 0)
        )
        self.aux_router_command_recon_hidden_dim = int(
            aux_cmd_cfg.get("hidden_dim", self.d_model)
        )
        self._num_moe_layers = sum(
            1 for layer in self.layers if isinstance(layer, GroupedMoEBlock)
        )
        if self.aux_router_command_recon_enabled:
            if self._num_moe_layers <= 0:
                raise ValueError(
                    "aux_router_command_recon requires at least one GroupedMoEBlock."
                )
            if self.aux_router_command_recon_output_dim <= 0:
                raise ValueError(
                    "aux_router_command_recon.output_dim must be positive when enabled."
                )
            router_feature_dim = self._num_moe_layers * self.num_fine_experts
            self.aux_router_command_recon_head = nn.Sequential(
                nn.Linear(
                    router_feature_dim,
                    self.aux_router_command_recon_hidden_dim,
                ),
                nn.SiLU(),
                nn.Linear(
                    self.aux_router_command_recon_hidden_dim,
                    self.aux_router_command_recon_output_dim,
                ),
            )
        else:
            self.aux_router_command_recon_head = None
        aux_router_future_cfg = module_config_dict.get(
            "aux_router_future_recon", {}
        )
        self.aux_router_future_recon_enabled = bool(
            aux_router_future_cfg.get("enabled", False)
        )
        self.aux_router_future_recon_output_dim = int(
            aux_router_future_cfg.get("output_dim", 0)
        )
        self.aux_router_future_recon_hidden_dim = int(
            aux_router_future_cfg.get("hidden_dim", self.d_model)
        )
        aux_router_future_norm_cfg = aux_router_future_cfg.get(
            "target_norm", {}
        )
        self.aux_router_future_recon_norm_eps = float(
            aux_router_future_norm_cfg.get("epsilon", 1.0e-2)
        )
        self.aux_router_future_recon_norm_update_method = str(
            aux_router_future_norm_cfg.get("update_method", "cumulative")
        ).lower()
        aux_router_future_norm_ema = aux_router_future_norm_cfg.get(
            "ema_momentum", None
        )
        self.aux_router_future_recon_norm_ema_momentum = (
            float(aux_router_future_norm_ema)
            if aux_router_future_norm_ema is not None
            else None
        )
        if self.aux_router_future_recon_enabled:
            if self.aux_router_future_recon_output_dim <= 0:
                raise ValueError(
                    "aux_router_future_recon.output_dim must be positive when enabled."
                )
            self.aux_router_future_recon_head = nn.Sequential(
                nn.Linear(
                    self.d_model,
                    self.aux_router_future_recon_hidden_dim,
                ),
                nn.SiLU(),
                nn.Linear(
                    self.aux_router_future_recon_hidden_dim,
                    self.aux_router_future_recon_output_dim,
                ),
            )
            self.aux_router_future_recon_normalizer = EmpiricalNormalization(
                shape=self.aux_router_future_recon_output_dim,
                eps=self.aux_router_future_recon_norm_eps,
                update_method=self.aux_router_future_recon_norm_update_method,
                ema_momentum=self.aux_router_future_recon_norm_ema_momentum,
            )
        else:
            self.aux_router_future_recon_head = None
            self.aux_router_future_recon_normalizer = None
        self._apply_base_freeze_router_state()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if self.use_future_cross_attn:
            # In conditional mode, `obs_embed` is tied to `state_obs_embed`.
            # Older checkpoints may contain separate weights for both; ensure we
            # always load the trained state embedding weights.
            obs_prefix = prefix + "obs_embed."
            state_prefix = prefix + "state_obs_embed."
            for suffix in ("0.weight", "0.bias", "2.weight", "2.bias"):
                s_key = state_prefix + suffix
                o_key = obs_prefix + suffix
                if s_key in state_dict:
                    state_dict[o_key] = state_dict[s_key]

        legacy_aux_prefix = prefix + "aux_command_recon_head."
        current_aux_prefix = prefix + "aux_router_command_recon_head."
        legacy_aux_keys = [
            key
            for key in list(state_dict.keys())
            if key.startswith(legacy_aux_prefix)
        ]
        if legacy_aux_keys:
            if self.aux_router_command_recon_head is not None:
                for legacy_key in legacy_aux_keys:
                    suffix = legacy_key.removeprefix(legacy_aux_prefix)
                    current_key = current_aux_prefix + suffix
                    state_dict.setdefault(current_key, state_dict[legacy_key])
            for legacy_key in legacy_aux_keys:
                state_dict.pop(legacy_key, None)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._apply_freeze_router_state()

    def _router_no_grad_context(self):
        if self.freeze_router:
            return torch.no_grad()
        return nullcontext()

    def _apply_base_freeze_router_state(self) -> None:
        for layer in self.layers:
            if isinstance(layer, GroupedMoEBlock):
                layer._apply_freeze_router_state()

    def _apply_freeze_router_state(self) -> None:
        self._apply_base_freeze_router_state()
        if self.aux_router_future_recon_head is not None:
            self.aux_router_future_recon_head.requires_grad_(
                not self.freeze_router
            )

    def _set_cos_sin_cache(self, seq_len):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )

        # outer product: [seq_len, head_dim/2]
        freqs = torch.outer(t, self.inv_freq)

        # Concatenate to match rotate_half: [seq_len, head_dim]
        # Different from complex, here we just concat freqs to match the real-valued rotation logic
        emb = torch.cat((freqs, freqs), dim=-1)

        # [seq_len, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(self, x, position_ids):
        """Gather RoPE cos/sin embeddings for position_ids.
        x: [B, T, D]
        position_ids: [B, T]
        Returns: cos, sin -> [B, T, D] (broadcastable)
        """
        # cos_cached: [MaxLen, D]
        # F.embedding(pos, cache) -> [B, T, D]
        cos = F.embedding(position_ids, self.cos_cached)
        sin = F.embedding(position_ids, self.sin_cached)
        return cos.to(x.dtype), sin.to(x.dtype)

    def _init_last_moe_router_shift_state(self, num_envs: int, device) -> None:
        if self._last_moe_layer_idx is None:
            self._prev_last_moe_router_p = None
            self._prev_last_moe_router_valid = None
            self._last_moe_router_js_sum = None
            self._last_moe_router_js_count = None
            self._last_moe_router_top1_switch_sum = None
            self._last_moe_router_top1_switch_count = None
            return
        self._prev_last_moe_router_p = torch.zeros(
            num_envs,
            self.num_fine_experts,
            device=device,
            dtype=torch.float32,
        )
        self._prev_last_moe_router_valid = torch.zeros(
            num_envs, device=device, dtype=torch.bool
        )
        self._last_moe_router_js_sum = torch.zeros(
            (), device=device, dtype=torch.float32
        )
        self._last_moe_router_js_count = torch.zeros(
            (), device=device, dtype=torch.float32
        )
        self._last_moe_router_top1_switch_sum = torch.zeros(
            (), device=device, dtype=torch.float32
        )
        self._last_moe_router_top1_switch_count = torch.zeros(
            (), device=device, dtype=torch.float32
        )

    def _accumulate_last_moe_router_shift(
        self, router_distribution: torch.Tensor
    ) -> None:
        if (
            self._prev_last_moe_router_p is None
            or self._prev_last_moe_router_valid is None
            or self._last_moe_router_js_sum is None
            or self._last_moe_router_js_count is None
            or self._last_moe_router_top1_switch_sum is None
            or self._last_moe_router_top1_switch_count is None
        ):
            return
        if (
            router_distribution.ndim != 3
            or int(router_distribution.shape[1]) != 1
        ):
            return
        curr_p = router_distribution[:, 0, :].to(torch.float32)
        if int(curr_p.shape[0]) != int(self._prev_last_moe_router_p.shape[0]):
            return
        prev_valid = self._prev_last_moe_router_valid
        if torch.any(prev_valid):
            prev_p = self._prev_last_moe_router_p[prev_valid]
            curr_p_valid = curr_p[prev_valid]
            mix_p = 0.5 * (curr_p_valid + prev_p)
            eps = 1.0e-20
            curr_safe = curr_p_valid.clamp_min(eps)
            prev_safe = prev_p.clamp_min(eps)
            mix_safe = mix_p.clamp_min(eps)
            kl_curr = (
                curr_p_valid * (torch.log(curr_safe) - torch.log(mix_safe))
            ).sum(dim=-1)
            kl_prev = (
                prev_p * (torch.log(prev_safe) - torch.log(mix_safe))
            ).sum(dim=-1)
            js = 0.5 * (kl_curr + kl_prev)
            self._last_moe_router_js_sum.add_(js.sum())
            self._last_moe_router_js_count.add_(float(js.numel()))
            curr_top1 = curr_p_valid.argmax(dim=-1)
            prev_top1 = prev_p.argmax(dim=-1)
            switch = (curr_top1 != prev_top1).to(torch.float32)
            self._last_moe_router_top1_switch_sum.add_(switch.sum())
            self._last_moe_router_top1_switch_count.add_(float(switch.numel()))
        self._prev_last_moe_router_p.copy_(curr_p)
        self._prev_last_moe_router_valid.fill_(True)

    def get_last_moe_router_shift_stats(
        self,
    ) -> dict[str, torch.Tensor | None]:
        return {
            "js_sum": self._last_moe_router_js_sum,
            "js_count": self._last_moe_router_js_count,
            "top1_switch_sum": self._last_moe_router_top1_switch_sum,
            "top1_switch_count": self._last_moe_router_top1_switch_count,
        }

    def reset_kv_cache(self, num_envs: int, device):
        """Initialize per-environment KV cache for single-step inference."""
        cache_dtype = (
            torch.float16
            if torch.device(device).type == "cuda"
            else torch.float32
        )
        self._k_cache = torch.zeros(
            num_envs,
            self.n_layers,
            self.max_ctx_len,
            self.n_kv_heads,
            self.head_dim,
            device=device,
            dtype=cache_dtype,
        )
        self._v_cache = torch.zeros_like(self._k_cache)
        self._kv_cache_len = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self._kv_cache_write_idx = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self._kv_cache_abs_pos = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self._init_last_moe_router_shift_state(num_envs, device)

    def clear_env_cache(self, env_ids: torch.Tensor | None):
        """Reset KV cache state for specific environments."""
        if self._k_cache is None:
            return
        if env_ids is None:
            self._k_cache.zero_()
            self._v_cache.zero_()
            self._kv_cache_len.zero_()
            self._kv_cache_write_idx.zero_()
            self._kv_cache_abs_pos.zero_()
            if self._prev_last_moe_router_p is not None:
                self._prev_last_moe_router_p.zero_()
            if self._prev_last_moe_router_valid is not None:
                self._prev_last_moe_router_valid.zero_()
            if self._last_moe_router_js_sum is not None:
                self._last_moe_router_js_sum.zero_()
            if self._last_moe_router_js_count is not None:
                self._last_moe_router_js_count.zero_()
            if self._last_moe_router_top1_switch_sum is not None:
                self._last_moe_router_top1_switch_sum.zero_()
            if self._last_moe_router_top1_switch_count is not None:
                self._last_moe_router_top1_switch_count.zero_()
        else:
            self._k_cache[env_ids] = 0.0
            self._v_cache[env_ids] = 0.0
            self._kv_cache_len[env_ids] = 0
            self._kv_cache_write_idx[env_ids] = 0
            self._kv_cache_abs_pos[env_ids] = 0
            if self._prev_last_moe_router_valid is not None:
                self._prev_last_moe_router_valid[env_ids] = False
            if self._prev_last_moe_router_p is not None:
                self._prev_last_moe_router_p[env_ids] = 0.0

    def set_collect_routing_stats(self, collect: bool) -> None:
        collect_flag = bool(collect)
        for layer_idx, layer in enumerate(self.layers):
            if isinstance(layer, GroupedMoEBlock):
                layer.collect_routing_stats = collect_flag
                layer.collect_router_distribution = (
                    collect_flag and layer_idx == self._last_moe_layer_idx
                )

    def reset_routing_stats(self) -> None:
        for layer in self.layers:
            if isinstance(layer, GroupedMoEBlock):
                layer.reset_routing_stats()

    def clear_router_distribution_cache(self) -> None:
        for layer in self.layers:
            if isinstance(layer, GroupedMoEBlock):
                layer.last_router_distribution = None
                layer.last_router_logits = None
                layer.capture_router_distribution = False
                layer.capture_router_logits = False

    def _set_capture_router_distributions(self, capture: bool) -> None:
        self._set_capture_router_features(
            capture_distributions=capture,
            capture_logits=False,
        )

    def _set_capture_router_features(
        self,
        *,
        capture_distributions: bool,
        capture_logits: bool,
    ) -> None:
        capture_distribution_flag = bool(capture_distributions)
        capture_logits_flag = bool(capture_logits)
        for layer in self.layers:
            if isinstance(layer, GroupedMoEBlock):
                layer.capture_router_distribution = capture_distribution_flag
                layer.capture_router_logits = capture_logits_flag

    def apply_dynamic_bias_update_from_stats(self) -> None:
        for layer in self.layers:
            if isinstance(layer, GroupedMoEBlock):
                layer.apply_bias_update_from_counts()

    def _make_causal_mask(self, T: int, device) -> torch.Tensor:
        """Generate causal attention mask: shape [T, T], True where attend allowed."""
        return torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))

    def _forward_layers_range(
        self,
        h: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        mask: torch.Tensor | None,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        router_h: torch.Tensor | None = None,
        router_h_per_layer: list[torch.Tensor | None] | None = None,
        *,
        start_layer: int,
        end_layer: int,
        return_pre_moe_hidden: bool = False,
        return_router_features: bool = False,
        return_router_temporal_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Forward through a contiguous layer range with optional checkpointing."""
        if (
            start_layer < 0
            or end_layer < start_layer
            or end_layer > len(self.layers)
        ):
            raise ValueError(
                "Invalid layer range for _forward_layers_range: "
                f"start_layer={start_layer}, end_layer={end_layer}, "
                f"num_layers={len(self.layers)}."
            )
        pre_moe_hidden = None
        router_features = []
        router_temporal_features = []
        self._set_capture_router_features(
            capture_distributions=return_router_features,
            capture_logits=return_router_temporal_features,
        )
        try:
            for layer_idx in range(start_layer, end_layer):
                layer = self.layers[layer_idx]
                layer_router_h = router_h
                if router_h_per_layer is not None:
                    layer_router_h = router_h_per_layer[layer_idx]
                if self.use_checkpointing and self.training:
                    if isinstance(layer, GroupedMoEBlock):
                        h = checkpoint.checkpoint(
                            layer,
                            h,
                            cos,
                            sin,
                            mask,
                            memory,
                            memory_mask,
                            layer_router_h,
                            use_reentrant=False,
                        )
                    else:
                        h = checkpoint.checkpoint(
                            layer,
                            h,
                            cos,
                            sin,
                            mask,
                            memory,
                            memory_mask,
                            use_reentrant=False,
                        )
                else:
                    if isinstance(layer, GroupedMoEBlock):
                        h = layer(
                            h,
                            cos,
                            sin,
                            mask,
                            memory,
                            memory_mask,
                            router_x=layer_router_h,
                        )
                    else:
                        h = layer(h, cos, sin, mask, memory, memory_mask)
                if return_pre_moe_hidden and layer_idx == 0:
                    pre_moe_hidden = h
                if return_router_features and isinstance(
                    layer, GroupedMoEBlock
                ):
                    if layer.last_router_distribution is None:
                        raise ValueError(
                            f"Missing router distribution for MoE layer {layer_idx}."
                        )
                    router_features.append(layer.last_router_distribution)
                if return_router_temporal_features and isinstance(
                    layer, GroupedMoEBlock
                ):
                    if layer.last_router_logits is None:
                        raise ValueError(
                            f"Missing router logits for MoE layer {layer_idx}."
                        )
                    router_temporal_features.append(layer.last_router_logits)
        finally:
            self._set_capture_router_features(
                capture_distributions=False,
                capture_logits=False,
            )

        outputs: list[torch.Tensor] = [h]
        if return_pre_moe_hidden:
            if pre_moe_hidden is None:
                raise ValueError(
                    "Missing pre-MoE hidden state from the leading dense layer."
                )
            outputs.append(pre_moe_hidden)
        if return_router_features:
            if len(router_features) == 0:
                raise ValueError(
                    "Missing router features while return_router_features=True."
                )
            outputs.append(torch.cat(router_features, dim=-1))
        if return_router_temporal_features:
            if len(router_temporal_features) == 0:
                raise ValueError(
                    "Missing router temporal features while "
                    "return_router_temporal_features=True."
                )
            outputs.append(torch.cat(router_temporal_features, dim=-1))
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

    def _forward_layers(
        self,
        h: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        mask: torch.Tensor | None,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        router_h: torch.Tensor | None = None,
        router_h_per_layer: list[torch.Tensor | None] | None = None,
        return_pre_moe_hidden: bool = False,
        return_router_features: bool = False,
        return_router_temporal_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return self._forward_layers_range(
            h,
            cos,
            sin,
            mask,
            memory,
            memory_mask,
            router_h,
            router_h_per_layer,
            start_layer=0,
            end_layer=len(self.layers),
            return_pre_moe_hidden=return_pre_moe_hidden,
            return_router_features=return_router_features,
            return_router_temporal_features=return_router_temporal_features,
        )

    def _compute_router_hidden(self, x: torch.Tensor) -> torch.Tensor | None:
        return None

    def sequence_mu(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        return_pre_moe_hidden: bool = False,
        return_router_features: bool = False,
        return_router_temporal_features: bool = False,
        router_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Compute per-token action mean for sequences.

        Args:
            x: [B, T, D] flat obs per token.
            attn_mask: [B, T, T] boolean mask (True if attend allowed), or None for causal.
            return_hidden: If True, also return the hidden states.

        Returns:
            mu: [B, T, A]
            h: [B, T, d_model] (only if return_hidden=True)
        """
        B, T, _ = x.shape
        if getattr(self, 'checkpoint_obs_embed', False) and torch.is_grad_enabled():
            # Pure Linear/SiLU/Linear in the Flow Actor; eval mode is preserved.
            h = checkpoint.checkpoint(self.obs_embed, x, use_reentrant=False, preserve_rng_state=False)
        else:
            h = self.obs_embed(x)  # [B, T, d_model]
        router_h = self._compute_router_hidden(x) if router_hidden is None else router_hidden
        if router_hidden is not None and router_hidden.shape != (B, T, self.d_model):
            raise ValueError("Precomputed router encoding shape differs from sequence")

        # SDPA bool attention mask uses True = allowed (can attend).
        if attn_mask is not None:
            tgt_mask = attn_mask.unsqueeze(1)  # [B, 1, T, T]
            # Episode-aware positions: first attendable token is episode start.
            start_idx = attn_mask.to(torch.int64).argmax(dim=-1)  # [B, T]
            t_idx = torch.arange(T, device=x.device, dtype=torch.long)[
                None, :
            ].expand(B, T)
            pos = t_idx - start_idx  # [B, T]
        else:
            tgt_mask = None
            pos = torch.arange(T, device=x.device, dtype=torch.long)[
                None, :
            ].expand(B, T)

        cos, sin = self.get_cos_sin(h, pos)  # [B, T, head_dim//2]
        if return_hidden and return_pre_moe_hidden:
            raise ValueError(
                "return_hidden and return_pre_moe_hidden cannot both be True."
            )
        forward_out = self._forward_layers(
            h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h=router_h,
            return_pre_moe_hidden=return_pre_moe_hidden,
            return_router_features=return_router_features,
            return_router_temporal_features=return_router_temporal_features,
        )
        extras: list[torch.Tensor] = []
        if isinstance(forward_out, tuple):
            h = forward_out[0]
            extras = list(forward_out[1:])
        else:
            h = forward_out
        h = self.norm_f(h)
        mu = self.action_mu_head(h)
        outputs: list[torch.Tensor] = [mu]
        if return_pre_moe_hidden:
            outputs.append(extras.pop(0))
        if return_router_features:
            outputs.append(extras.pop(0))
        if return_router_temporal_features:
            outputs.append(extras.pop(0))
        if len(outputs) > 1:
            return tuple(outputs)
        if return_hidden:
            return mu, h
        return mu

    def sequence_hidden(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-token latent features for sequences.

        Args:
            x: [B, T, D] flat obs per token.
            attn_mask: [B, T, T] boolean mask (True if attend allowed).

        Returns:
            h_f: [B, T, d_model]
        """
        B, T, _ = x.shape
        h = self.obs_embed(x)  # [B, T, d_model]
        router_h = self._compute_router_hidden(x)

        if attn_mask is not None:
            tgt_mask = attn_mask.unsqueeze(1)  # [B, 1, T, T]
            start_idx = attn_mask.to(torch.int64).argmax(dim=-1)  # [B, T]
            t_idx = torch.arange(T, device=x.device, dtype=torch.long)[
                None, :
            ].expand(B, T)
            pos = t_idx - start_idx  # [B, T]
        else:
            tgt_mask = None
            pos = torch.arange(T, device=x.device, dtype=torch.long)[
                None, :
            ].expand(B, T)

        cos, sin = self.get_cos_sin(h, pos)
        h = self._forward_layers(
            h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h=router_h,
        )
        h = self.norm_f(h)
        return h

    def _embed_future_tokens(
        self, future_tokens: torch.Tensor
    ) -> torch.Tensor:
        if not self.use_future_cross_attn:
            raise ValueError(
                "_embed_future_tokens requires use_future_cross_attn=True"
            )
        if future_tokens.ndim == 3:
            b, n, d = future_tokens.shape
            if n != self.future_seq_len:
                raise ValueError(
                    f"future token length mismatch: expected {self.future_seq_len}, got {n}"
                )
            if d != self.future_token_dim:
                raise ValueError(
                    f"future token dim mismatch: expected {self.future_token_dim}, got {d}"
                )
            pos = torch.arange(
                n, device=future_tokens.device, dtype=torch.long
            )
            pos_emb = self.future_pos_embed(pos)[None, :, :]
            return self.future_obs_embed(future_tokens) + pos_emb
        if future_tokens.ndim == 4:
            b, t, n, d = future_tokens.shape
            if n != self.future_seq_len:
                raise ValueError(
                    f"future token length mismatch: expected {self.future_seq_len}, got {n}"
                )
            if d != self.future_token_dim:
                raise ValueError(
                    f"future token dim mismatch: expected {self.future_token_dim}, got {d}"
                )
            pos = torch.arange(
                n, device=future_tokens.device, dtype=torch.long
            )
            pos_emb = self.future_pos_embed(pos)[None, None, :, :]
            return self.future_obs_embed(future_tokens) + pos_emb
        raise ValueError(
            f"future_tokens must be 3D or 4D, got shape {tuple(future_tokens.shape)}"
        )

    def sequence_mu_cond(
        self,
        state_seq: torch.Tensor,
        future_seq: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        future_mask: torch.Tensor | None = None,
        router_x: torch.Tensor | None = None,
        return_pre_moe_hidden: bool = False,
        return_router_features: bool = False,
        return_router_temporal_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if not self.use_future_cross_attn:
            raise ValueError(
                "sequence_mu_cond requires use_future_cross_attn=True"
            )
        if state_seq.ndim != 3:
            raise ValueError(
                f"state_seq must have shape [B, T, D], got {tuple(state_seq.shape)}"
            )
        if future_seq.ndim != 4:
            raise ValueError(
                "future_seq must have shape [B, T, N_fut, D_fut], "
                f"got {tuple(future_seq.shape)}"
            )
        b, t, d_state = state_seq.shape
        bf, tf, n_fut, d_fut = future_seq.shape
        if bf != b or tf != t:
            raise ValueError(
                "state_seq and future_seq batch/time mismatch: "
                f"state={tuple(state_seq.shape)}, future={tuple(future_seq.shape)}"
            )
        if d_state != self.state_obs_dim:
            raise ValueError(
                f"state_seq dim mismatch: expected {self.state_obs_dim}, got {d_state}"
            )
        if n_fut != self.future_seq_len:
            raise ValueError(
                f"future_seq len mismatch: expected {self.future_seq_len}, got {n_fut}"
            )
        if d_fut != self.future_token_dim:
            raise ValueError(
                f"future_seq dim mismatch: expected {self.future_token_dim}, got {d_fut}"
            )

        h = self.state_obs_embed(state_seq)
        memory = self._embed_future_tokens(future_seq)
        if future_mask is None:
            future_mask = torch.ones(
                b,
                t,
                n_fut,
                dtype=torch.bool,
                device=state_seq.device,
            )
        if future_mask.shape != (b, t, n_fut):
            raise ValueError(
                "future_mask shape mismatch: expected "
                f"{(b, t, n_fut)}, got {tuple(future_mask.shape)}"
            )

        if attn_mask is not None:
            tgt_mask = attn_mask.unsqueeze(1)
            start_idx = attn_mask.to(torch.int64).argmax(dim=-1)
            t_idx = torch.arange(t, device=state_seq.device, dtype=torch.long)[
                None, :
            ].expand(b, t)
            pos = t_idx - start_idx
        else:
            tgt_mask = None
            pos = torch.arange(t, device=state_seq.device, dtype=torch.long)[
                None, :
            ].expand(b, t)

        router_source = state_seq if router_x is None else router_x
        router_h = self._compute_router_hidden(router_source)
        cos, sin = self.get_cos_sin(h, pos)
        forward_out = self._forward_layers(
            h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            memory=memory,
            memory_mask=future_mask,
            router_h=router_h,
            return_pre_moe_hidden=return_pre_moe_hidden,
            return_router_features=return_router_features,
            return_router_temporal_features=return_router_temporal_features,
        )
        extras: list[torch.Tensor] = []
        if isinstance(forward_out, tuple):
            h = forward_out[0]
            extras = list(forward_out[1:])
        else:
            h = forward_out
        h = self.norm_f(h)
        mu = self.action_mu_head(h)
        outputs: list[torch.Tensor] = [mu]
        if return_pre_moe_hidden:
            outputs.append(extras.pop(0))
        if return_router_features:
            outputs.append(extras.pop(0))
        if return_router_temporal_features:
            outputs.append(extras.pop(0))
        if len(outputs) > 1:
            return tuple(outputs)
        return mu

    def predict_aux_from_pre_moe(
        self,
        pre_moe_hidden: torch.Tensor,
        *,
        ref_aux_hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self.aux_state_pred_enabled:
            raise ValueError(
                "predict_aux_from_pre_moe requires aux_state_pred.enabled=True."
            )
        if pre_moe_hidden.ndim != 3:
            raise ValueError(
                f"Expected pre_moe_hidden with shape [B, T, D], got {tuple(pre_moe_hidden.shape)}"
            )
        vel_params = self.aux_vel_head(pre_moe_hidden)
        height_params = self.aux_height_head(pre_moe_hidden)
        vel_loc, vel_log_std = vel_params.chunk(2, dim=-1)
        height_loc, height_log_std = height_params.chunk(2, dim=-1)
        aux_outputs = {
            "base_lin_vel_loc": vel_loc,
            "base_lin_vel_log_std": vel_log_std,
            "root_height_loc": height_loc,
            "root_height_log_std": height_log_std,
        }
        if self.aux_contact_head is not None:
            aux_outputs["keybody_contact_logits"] = self.aux_contact_head(
                pre_moe_hidden
            )
        else:
            aux_outputs["keybody_contact_logits"] = pre_moe_hidden.new_zeros(
                pre_moe_hidden.shape[0],
                pre_moe_hidden.shape[1],
                0,
            )
        if self.aux_ref_keybody_pos_head is not None:
            aux_outputs["ref_keybody_rel_pos"] = self.aux_ref_keybody_pos_head(
                pre_moe_hidden
            ).reshape(
                pre_moe_hidden.shape[0],
                pre_moe_hidden.shape[1],
                self.aux_keybody_pos_dim,
                3,
            )
            aux_outputs["robot_keybody_rel_pos"] = (
                self.aux_robot_keybody_pos_head(pre_moe_hidden).reshape(
                    pre_moe_hidden.shape[0],
                    pre_moe_hidden.shape[1],
                    self.aux_keybody_pos_dim,
                    3,
                )
            )
        else:
            aux_outputs["ref_keybody_rel_pos"] = pre_moe_hidden.new_zeros(
                pre_moe_hidden.shape[0],
                pre_moe_hidden.shape[1],
                0,
                3,
            )
            aux_outputs["robot_keybody_rel_pos"] = pre_moe_hidden.new_zeros(
                pre_moe_hidden.shape[0],
                pre_moe_hidden.shape[1],
                0,
                3,
            )
        return aux_outputs

    def predict_aux_router_command_from_router_features(
        self, router_features: torch.Tensor
    ) -> torch.Tensor:
        if not self.aux_router_command_recon_enabled:
            raise ValueError(
                "predict_aux_router_command_from_router_features requires "
                "aux_router_command_recon.enabled=True."
            )
        if router_features.ndim != 3:
            raise ValueError(
                "Expected router_features with shape [B, T, D], got "
                f"{tuple(router_features.shape)}."
            )
        if self.aux_router_command_recon_head is None:
            raise ValueError(
                "aux_router_command_recon_head is not initialized."
            )
        return self.aux_router_command_recon_head(router_features)

    def update_aux_router_future_recon_normalizer(
        self, future_target: torch.Tensor
    ) -> None:
        if not self.aux_router_future_recon_enabled:
            raise ValueError(
                "update_aux_router_future_recon_normalizer requires "
                "aux_router_future_recon.enabled=True."
            )
        if self.aux_router_future_recon_normalizer is None:
            raise ValueError(
                "aux_router_future_recon_normalizer is not initialized."
            )
        if future_target.ndim < 2:
            raise ValueError(
                "Expected future_target with shape [B, D] or [B, T, D], got "
                f"{tuple(future_target.shape)}."
            )
        flat_target = future_target.reshape(
            -1, future_target.shape[-1]
        ).detach()
        self.aux_router_future_recon_normalizer.update(flat_target)

    def normalize_aux_router_future_recon_target(
        self, future_target: torch.Tensor
    ) -> torch.Tensor:
        if not self.aux_router_future_recon_enabled:
            raise ValueError(
                "normalize_aux_router_future_recon_target requires "
                "aux_router_future_recon.enabled=True."
            )
        if self.aux_router_future_recon_normalizer is None:
            raise ValueError(
                "aux_router_future_recon_normalizer is not initialized."
            )
        if future_target.ndim < 2:
            raise ValueError(
                "Expected future_target with shape [B, D] or [B, T, D], got "
                f"{tuple(future_target.shape)}."
            )
        flat_target = future_target.reshape(-1, future_target.shape[-1])
        norm_target = self.aux_router_future_recon_normalizer.normalize_only(
            flat_target
        )
        return norm_target.reshape_as(future_target)

    def predict_aux_router_future_recon_from_router_hidden(
        self, router_hidden: torch.Tensor
    ) -> torch.Tensor:
        if not self.aux_router_future_recon_enabled:
            raise ValueError(
                "predict_aux_router_future_recon_from_router_hidden requires "
                "aux_router_future_recon.enabled=True."
            )
        if router_hidden.ndim != 3:
            raise ValueError(
                "Expected router_hidden with shape [B, T, D], got "
                f"{tuple(router_hidden.shape)}."
            )
        if self.aux_router_future_recon_head is None:
            raise ValueError(
                "aux_router_future_recon_head is not initialized."
            )
        return self.aux_router_future_recon_head(router_hidden)

    def single_step_mu_cond(
        self,
        state_x: torch.Tensor,
        future_tokens: torch.Tensor,
        *,
        future_mask: torch.Tensor | None = None,
        router_x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.use_future_cross_attn:
            raise ValueError(
                "single_step_mu_cond requires use_future_cross_attn=True"
            )
        if state_x.ndim != 2:
            raise ValueError(f"Expected state_x [B, D], got {state_x.shape}")
        if future_tokens.ndim != 3:
            raise ValueError(
                "Expected future_tokens [B, N_fut, D_fut], "
                f"got {future_tokens.shape}"
            )
        b, d_state = state_x.shape
        bf, n_fut, d_fut = future_tokens.shape
        if bf != b:
            raise ValueError(
                f"Batch mismatch between state_x and future_tokens: {b} vs {bf}"
            )
        if d_state != self.state_obs_dim:
            raise ValueError(
                f"state_x dim mismatch: expected {self.state_obs_dim}, got {d_state}"
            )
        if n_fut != self.future_seq_len:
            raise ValueError(
                f"future len mismatch: expected {self.future_seq_len}, got {n_fut}"
            )
        if d_fut != self.future_token_dim:
            raise ValueError(
                f"future dim mismatch: expected {self.future_token_dim}, got {d_fut}"
            )

        if self._k_cache is None:
            state_seq = state_x[:, None, :]
            future_seq = future_tokens[:, None, :, :]
            if future_mask is not None:
                future_mask = future_mask[:, None, :]
            mu_seq = self.sequence_mu_cond(
                state_seq,
                future_seq,
                attn_mask=None,
                future_mask=future_mask,
                router_x=(router_x[:, None, :] if router_x is not None else None),
            )
            return mu_seq[:, 0, :]

        if self._k_cache.device != state_x.device:
            self._k_cache = self._k_cache.to(state_x.device)
            self._v_cache = self._v_cache.to(state_x.device)
            self._kv_cache_len = self._kv_cache_len.to(state_x.device)
            self._kv_cache_write_idx = self._kv_cache_write_idx.to(
                state_x.device
            )
            self._kv_cache_abs_pos = self._kv_cache_abs_pos.to(state_x.device)

        h = self.state_obs_embed(state_x)[:, None, :]
        memory = self._embed_future_tokens(future_tokens)
        router_source = state_x if router_x is None else router_x
        router_h = self._compute_router_hidden(router_source)
        if router_h is not None:
            router_h = router_h[:, None, :]

        if self._k_cache.dtype != h.dtype:
            self._k_cache = self._k_cache.to(h.dtype)
            self._v_cache = self._v_cache.to(h.dtype)

        cache_len = self._kv_cache_len
        insert_pos = self._kv_cache_write_idx
        max_len = int(self.max_ctx_len)
        new_len = torch.clamp(cache_len + 1, max=max_len)

        self._kv_cache_len = new_len
        self._kv_cache_write_idx = (insert_pos + 1) % max_len

        pos = self._kv_cache_abs_pos
        self._kv_cache_abs_pos = pos + 1
        pos_ids = pos.unsqueeze(1)
        cos, sin = self.get_cos_sin(h, pos_ids)

        memory_mask = None
        if future_mask is not None:
            if future_mask.shape != (b, n_fut):
                raise ValueError(
                    "future_mask shape mismatch for single-step path: expected "
                    f"{(b, n_fut)}, got {tuple(future_mask.shape)}"
                )
            memory_mask = future_mask[:, None, None, :]

        for layer_idx, layer in enumerate(self.layers):
            x_norm = layer.norm1(h)
            k_cache_l = self._k_cache[:, layer_idx]
            v_cache_l = self._v_cache[:, layer_idx]
            attn_out, _, _ = layer.attn.forward_single_token(
                x_norm,
                cos,
                sin,
                k_cache_l,
                v_cache_l,
                new_len,
                insert_pos,
            )
            h = h + attn_out
            if layer.use_cross_attn:
                h = h + layer.cross_attn(
                    layer.norm_cross(h), memory, memory_mask
                )
            h2 = layer.norm2(h)
            if isinstance(layer, GroupedMoEBlock):
                ffn = layer.compute_moe_ffn(h2, router_x=router_h)
                if (
                    layer_idx == self._last_moe_layer_idx
                    and layer.collect_routing_stats
                    and layer.last_router_distribution is not None
                ):
                    self._accumulate_last_moe_router_shift(
                        layer.last_router_distribution
                    )
            else:
                ffn = layer.mlp_dropout(layer.mlp(h2))
            h = h + ffn

        h = self.norm_f(h)
        return self.action_mu_head(h[:, 0, :])

    def forward(
        self,
        input: torch.Tensor,
        past_key_values: torch.Tensor | None = None,
        current_pos: torch.Tensor | None = None,
        *, router_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for single-step inference (no history)."""
        if past_key_values is not None:
            if router_hidden is not None:
                raise ValueError("Flow-local router encoding cannot be used with physical KV inference")
            return self._forward_inference_onnx(
                input, past_key_values, current_pos
            )
        if input.ndim != 2:
            raise ValueError(f"Expected [B, D], got {input.shape}")
        mu_seq = (self.sequence_mu(input[:, None, :], attn_mask=None) if router_hidden is None else
                  self.sequence_mu(input[:, None, :], attn_mask=None, router_hidden=router_hidden))
        return mu_seq[:, 0, :]

    def single_step_mu(self, x: torch.Tensor) -> torch.Tensor:
        """Compute action mean for a single step using per-layer KV cache.

        Uses a ring-buffer KV cache with per-env absolute positions for RoPE.
        """
        if x.ndim != 2:
            raise ValueError(f"Expected [B, D], got {x.shape}")
        B, _ = x.shape

        if self._k_cache is None:
            mu_seq = self.sequence_mu(x[:, None, :], attn_mask=None)
            return mu_seq[:, 0, :]

        # Ensure cache device matches
        if self._k_cache.device != x.device:
            self._k_cache = self._k_cache.to(x.device)
            self._v_cache = self._v_cache.to(x.device)
            self._kv_cache_len = self._kv_cache_len.to(x.device)
            self._kv_cache_write_idx = self._kv_cache_write_idx.to(x.device)
            self._kv_cache_abs_pos = self._kv_cache_abs_pos.to(x.device)

        h = self.obs_embed(x)[:, None, :]  # [B, 1, d_model]
        router_h = self._compute_router_hidden(x)
        if router_h is not None:
            router_h = router_h[:, None, :]

        # Ensure cache dtype matches compute dtype (convert once if needed)
        if self._k_cache.dtype != h.dtype:
            self._k_cache = self._k_cache.to(h.dtype)
            self._v_cache = self._v_cache.to(h.dtype)

        cache_len = self._kv_cache_len  # [B]
        insert_pos = self._kv_cache_write_idx  # [B]
        max_len = int(self.max_ctx_len)
        new_len = torch.clamp(cache_len + 1, max=max_len)  # [B]

        self._kv_cache_len = new_len
        self._kv_cache_write_idx = (insert_pos + 1) % max_len

        # RoPE frequencies for current absolute position
        pos = self._kv_cache_abs_pos  # [B]
        self._kv_cache_abs_pos = pos + 1
        pos_ids = pos.unsqueeze(1)  # [B, 1]
        cos, sin = self.get_cos_sin(h, pos_ids)

        for layer_idx, layer in enumerate(self.layers):
            x_norm = layer.norm1(h)
            k_cache_l = self._k_cache[
                :, layer_idx
            ]  # [B, L, n_kv_heads, head_dim]
            v_cache_l = self._v_cache[:, layer_idx]
            attn_out, _, _ = layer.attn.forward_single_token(
                x_norm,
                cos,
                sin,
                k_cache_l,
                v_cache_l,
                new_len,
                insert_pos,
            )
            h = h + attn_out
            # FFN/MoE path for single token (h: [B,1,D])
            h2 = layer.norm2(h)  # [B,1,D]
            if isinstance(layer, GroupedMoEBlock):
                ffn = layer.compute_moe_ffn(h2, router_x=router_h)
                if (
                    layer_idx == self._last_moe_layer_idx
                    and layer.collect_routing_stats
                    and layer.last_router_distribution is not None
                ):
                    self._accumulate_last_moe_router_shift(
                        layer.last_router_distribution
                    )

            else:
                ffn = layer.mlp_dropout(layer.mlp(h2))  # Preserve [B, 1, D]

            h = h + ffn

        h = self.norm_f(h)
        return self.action_mu_head(h[:, 0, :])

    def single_step_mu_chunked(
        self, x: torch.Tensor, chunk_size: int
    ) -> torch.Tensor:
        """Run the cached single-step path in contiguous environment chunks.

        The cache and per-environment router history remain one logical batch;
        only transient forward activations are chunked.  This is intended for
        large rollout batches where the environment count must stay unchanged.
        """
        if x.ndim != 2:
            raise ValueError(f"Expected [B, D], got {x.shape}")
        chunk_size = int(chunk_size)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        batch_size = int(x.shape[0])
        if batch_size <= chunk_size:
            return self.single_step_mu(x)
        if self._k_cache is None:
            return torch.cat(
                [
                    self.single_step_mu(x[start:end])
                    for start in range(0, batch_size, chunk_size)
                    for end in [min(start + chunk_size, batch_size)]
                ],
                dim=0,
            )
        if int(self._k_cache.shape[0]) != batch_size:
            raise ValueError(
                "KV cache batch size must match rollout batch size: "
                f"cache={int(self._k_cache.shape[0])}, input={batch_size}."
            )

        # Match the existing full-batch path's one-time cache promotion before
        # taking views.  Otherwise a chunk-local dtype conversion would detach
        # that chunk from the full cache.
        compute_dtype = next(self.obs_embed.parameters()).dtype
        if self._k_cache.dtype != compute_dtype:
            self._k_cache = self._k_cache.to(compute_dtype)
            self._v_cache = self._v_cache.to(compute_dtype)

        per_env_attrs = (
            "_k_cache",
            "_v_cache",
            "_kv_cache_len",
            "_kv_cache_write_idx",
            "_kv_cache_abs_pos",
            "_prev_last_moe_router_p",
            "_prev_last_moe_router_valid",
        )
        full_state = {
            name: getattr(self, name)
            for name in per_env_attrs
            if getattr(self, name) is not None
        }
        outputs: list[torch.Tensor] = []
        try:
            for start in range(0, batch_size, chunk_size):
                end = min(start + chunk_size, batch_size)
                for name, tensor in full_state.items():
                    setattr(self, name, tensor[start:end])
                outputs.append(self.single_step_mu(x[start:end]))

                # Cache K/V and router history update their sliced views
                # in-place.  The three integer cache-state tensors are rebound
                # by single_step_mu, so copy those values back explicitly.
                for name in (
                    "_kv_cache_len",
                    "_kv_cache_write_idx",
                    "_kv_cache_abs_pos",
                ):
                    full_state[name][start:end].copy_(getattr(self, name))
        finally:
            for name, tensor in full_state.items():
                setattr(self, name, tensor)
        return torch.cat(outputs, dim=0)

    def _forward_inference_onnx(
        self,
        x: torch.Tensor,
        past_key_values: torch.Tensor,
        current_pos: torch.Tensor,
        *,
        functional_cache: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Single-step inference compatible with ONNX export.
        Aligns strictly with `single_step_mu` logic using Real-valued RoPE.

        Args:
            x: [B, D] (Batch=1 for ONNX usually)
            past_key_values: [n_layers, 2, B, max_len, n_kv_heads, head_dim]
            current_pos: [B] or scalar, the absolute step index (0, 1, 2...)

        Returns:
            action: [B, A]
            present_key_values: Updated KV cache tensor
        """
        # Embedding [B, D] -> [B, 1, D]
        h = self.obs_embed(x)[:, None, :]  # [1, 1, 512]
        router_h = self._compute_router_hidden(x)
        if router_h is not None:
            router_h = router_h[:, None, :]
        B = h.shape[0]  # 1

        # Calculate Cache Indices (Ring Buffer Logic)
        # past_key_values shape: [L, 2, B, T, H, D] -> T is index 3
        max_len = past_key_values.shape[3]  # 32

        if current_pos.ndim == 0:
            current_pos = current_pos.view(1).expand(B)

        # insert_pos: [B]
        insert_pos = current_pos % max_len

        # new_len: [B]
        new_len = torch.clamp(current_pos + 1, max=max_len)

        # position_ids: [B, 1]
        position_ids = current_pos.unsqueeze(1)

        # cos, sin shape: [B, 1, head_dim]
        cos, sin = self.get_cos_sin(h, position_ids)

        present_key_values_list = []
        routing_debug_outputs: list[torch.Tensor] = []
        export_routing_debug = torch.onnx.is_in_onnx_export()

        for i, layer in enumerate(self.layers):
            # Unpack Cache: [2, B, T, H, D]
            layer_past = past_key_values[i]
            k_cache = layer_past[0]
            v_cache = layer_past[1]

            h_norm = layer.norm1(h)

            # Attention
            attn_out, new_k_cache, new_v_cache = (
                layer.attn.forward_single_token(
                    x=h_norm,
                    cos=cos,
                    sin=sin,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    new_len=new_len,
                    insert_pos=insert_pos,
                    functional_cache=functional_cache,
                )
            )

            h = h + attn_out

            # FFN / MoE
            h_norm2 = layer.norm2(h)

            if isinstance(layer, GroupedMoEBlock):
                if export_routing_debug:
                    ffn_out, topk_idx, router_logits = layer.compute_moe_ffn(
                        h_norm2,
                        router_x=router_h,
                        return_routing_debug=True,
                    )
                    routing_debug_outputs.extend([topk_idx, router_logits])
                else:
                    ffn_out = layer.compute_moe_ffn(h_norm2, router_x=router_h)
            else:
                # Dense MLP
                ffn_out = layer.mlp_dropout(layer.mlp(h_norm2))
            h = h + ffn_out
            current_layer_kv = torch.stack([new_k_cache, new_v_cache], dim=0)
            present_key_values_list.append(current_layer_kv)

        h = self.norm_f(h)
        action = self.action_mu_head(h[:, 0, :])
        present_key_values = torch.stack(present_key_values_list, dim=0)

        if export_routing_debug and routing_debug_outputs:
            return (action, present_key_values, *routing_debug_outputs)
        return action, present_key_values


    def _forward_inference_onnx_cond(
        self,
        state_x: torch.Tensor,
        future_tokens: torch.Tensor,
        past_key_values: torch.Tensor,
        current_pos: torch.Tensor,
        future_mask: torch.Tensor | None = None,
        router_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if not self.use_future_cross_attn:
            raise ValueError(
                "_forward_inference_onnx_cond requires use_future_cross_attn=True"
            )
        if state_x.ndim != 2:
            raise ValueError(
                f"state_x must have shape [B, D_state], got {tuple(state_x.shape)}"
            )
        if future_tokens.ndim != 3:
            raise ValueError(
                "future_tokens must have shape [B, N_fut, D_fut], "
                f"got {tuple(future_tokens.shape)}"
            )
        h = self.state_obs_embed(state_x)[:, None, :]
        memory = self._embed_future_tokens(future_tokens)
        router_source = state_x if router_x is None else router_x
        router_h = self._compute_router_hidden(router_source)
        if router_h is not None:
            router_h = router_h[:, None, :]
        memory_mask = None
        if future_mask is not None:
            memory_mask = future_mask[:, None, None, :]
        b = h.shape[0]
        max_len = past_key_values.shape[3]
        if current_pos.ndim == 0:
            current_pos = current_pos.view(1).expand(b)
        insert_pos = current_pos % max_len
        new_len = torch.clamp(current_pos + 1, max=max_len)
        position_ids = current_pos.unsqueeze(1)
        cos, sin = self.get_cos_sin(h, position_ids)

        present_key_values_list = []
        routing_debug_outputs: list[torch.Tensor] = []
        export_routing_debug = torch.onnx.is_in_onnx_export()
        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[i]
            k_cache = layer_past[0]
            v_cache = layer_past[1]

            h_norm = layer.norm1(h)
            attn_out, new_k_cache, new_v_cache = (
                layer.attn.forward_single_token(
                    x=h_norm,
                    cos=cos,
                    sin=sin,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    new_len=new_len,
                    insert_pos=insert_pos,
                )
            )
            h = h + attn_out

            if layer.use_cross_attn:
                h = h + layer.cross_attn(layer.norm_cross(h), memory, memory_mask)

            h_norm2 = layer.norm2(h)
            if isinstance(layer, GroupedMoEBlock):
                if export_routing_debug:
                    ffn_out, topk_idx, router_logits = layer.compute_moe_ffn(
                        h_norm2,
                        router_x=router_h,
                        return_routing_debug=True,
                    )
                    routing_debug_outputs.extend([topk_idx, router_logits])
                else:
                    ffn_out = layer.compute_moe_ffn(h_norm2, router_x=router_h)
            else:
                ffn_out = layer.mlp_dropout(layer.mlp(h_norm2))
            h = h + ffn_out
            current_layer_kv = torch.stack([new_k_cache, new_v_cache], dim=0)
            present_key_values_list.append(current_layer_kv)

        h = self.norm_f(h)
        action = self.action_mu_head(h[:, 0, :])
        present_key_values = torch.stack(present_key_values_list, dim=0)
        if export_routing_debug and routing_debug_outputs:
            return (action, present_key_values, *routing_debug_outputs)
        return action, present_key_values
