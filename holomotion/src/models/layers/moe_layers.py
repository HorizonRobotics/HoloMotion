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
import torch.distributed as dist
import torch.nn as nn
import torch
from holomotion.src.models.layers.normalization import RMSNorm
from holomotion.src.models.layers.mlp import DeepseekV3MLP
from holomotion.src.models.layers.attention import ModernAttention
from holomotion.src.models.layers.attention import ModernCrossAttention

class GroupedMoEBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        num_fine_experts: int,
        num_shared_experts: int,
        top_k: int,
        n_kv_heads: int | None = None,
        ff_mult: float = 2,
        use_qk_norm: bool = True,
        use_gated_attn: bool = True,
        gated_attn_type: str = "headwise",
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        use_dynamic_bias: bool = False,
        bias_update_rate: float = 0.001,
        routing_score_fn: str = "softmax",
        freeze_router: bool = False,
        routing_scale: float = 1.0,
        expert_bias_clip: float = 0.0,
        moe_load_balance_enabled: bool = False,
        inactive_expert_margin_to_topk_enabled: bool = False,
        inactive_expert_margin_to_topk_ratio_floor: float = 0.0,
        selected_expert_margin_to_unselected_enabled: bool = False,
        selected_expert_margin_to_unselected_target: float = 0.0,
        routed_expert_usage_ema_decay: float = 0.99,
        routed_expert_usage_ema_dead_threshold: float = 1.0e-6,
        use_cross_attn: bool = False,
        sparse_expert_backend: str = "grouped_mm",
    ):
        super().__init__()
        if sparse_expert_backend not in ("grouped_mm", "loop"):
            raise ValueError(
                "sparse_expert_backend must be grouped_mm or loop"
            )
        self.sparse_expert_backend = sparse_expert_backend
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_fine_experts = num_fine_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k
        self.use_dynamic_bias = use_dynamic_bias
        self.bias_update_rate = bias_update_rate
        self.routing_score_fn = str(routing_score_fn).lower()
        self.freeze_router = bool(freeze_router)
        self.routing_scale = float(routing_scale)
        self.expert_bias_clip = float(expert_bias_clip)
        self.moe_load_balance_enabled = bool(moe_load_balance_enabled)
        self.inactive_expert_margin_to_topk_enabled = bool(
            inactive_expert_margin_to_topk_enabled
        )
        self.inactive_expert_margin_to_topk_ratio_floor = float(
            inactive_expert_margin_to_topk_ratio_floor
        )
        self.selected_expert_margin_to_unselected_enabled = bool(
            selected_expert_margin_to_unselected_enabled
        )
        self.selected_expert_margin_to_unselected_target = float(
            selected_expert_margin_to_unselected_target
        )
        self.routed_expert_usage_ema_decay = float(
            routed_expert_usage_ema_decay
        )
        self.routed_expert_usage_ema_dead_threshold = float(
            routed_expert_usage_ema_dead_threshold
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
        if self.selected_expert_margin_to_unselected_target < 0.0:
            raise ValueError(
                "selected_expert_margin_to_unselected_target must be >= 0, "
                f"got {self.selected_expert_margin_to_unselected_target}"
            )
        if not (0.0 <= self.inactive_expert_margin_to_topk_ratio_floor <= 1.0):
            raise ValueError(
                "inactive_expert_margin_to_topk_ratio_floor must be in "
                f"[0, 1], got {self.inactive_expert_margin_to_topk_ratio_floor}"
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
        self.register_buffer("expert_bias", torch.zeros(num_fine_experts))
        self.register_buffer(
            "routing_counts_accum",
            torch.zeros(num_fine_experts, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "last_routed_expert_usage",
            torch.zeros(num_fine_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "last_routed_active_expert_count",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_routed_max_expert_frac",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_active_expert_ratio", torch.tensor(0.0), persistent=False
        )
        self.register_buffer(
            "last_max_expert_frac", torch.tensor(0.0), persistent=False
        )
        self.register_buffer(
            "last_expert_count_cv", torch.tensor(0.0), persistent=False
        )
        self.register_buffer(
            "last_min_expert_frac", torch.tensor(0.0), persistent=False
        )
        self.register_buffer(
            "last_dead_expert_ratio", torch.tensor(0.0), persistent=False
        )
        self.register_buffer(
            "ema_routed_expert_usage",
            torch.zeros(num_fine_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "ema_routed_expert_usage_initialized",
            torch.tensor(False),
            persistent=False,
        )
        self.register_buffer(
            "last_ema_dead_expert_ratio",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_ema_max_expert_frac",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_dense_expert_usage",
            torch.zeros(num_fine_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "last_inactive_expert_margin_to_topk_loss_value",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_inactive_expert_margin_to_topk_target",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_selected_expert_margin_to_unselected",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_selected_expert_margin_to_unselected_loss_value",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_moe_load_balance_loss_value",
            torch.tensor(0.0),
            persistent=False,
        )
        self.collect_routing_stats = False
        self.collect_router_distribution = False
        self.capture_router_distribution = False
        self.capture_router_logits = False
        self.last_router_distribution: torch.Tensor | None = None
        self.last_router_logits: torch.Tensor | None = None
        self.last_inactive_expert_margin_to_topk_loss: torch.Tensor | None = (
            None
        )
        self.last_selected_expert_margin_to_unselected_loss: (
            torch.Tensor | None
        ) = None
        self.last_moe_load_balance_loss: torch.Tensor | None = None
        self.use_cross_attn = bool(use_cross_attn)

        self.norm1 = RMSNorm(d_model)
        self.attn = ModernAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            use_qk_norm=use_qk_norm,
            use_gated_attn=use_gated_attn,
            gated_attn_type=gated_attn_type,
            attn_dropout=attn_dropout,
        )
        if self.use_cross_attn:
            self.norm_cross = RMSNorm(d_model)
            self.cross_attn = ModernCrossAttention(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                use_qk_norm=use_qk_norm,
                use_gated_attn=use_gated_attn,
                gated_attn_type=gated_attn_type,
                attn_dropout=attn_dropout,
            )
        else:
            self.norm_cross = None
            self.cross_attn = None

        self.norm2 = RMSNorm(d_model)
        self.intermediate_dim = int(d_model * ff_mult)

        self.router = nn.Linear(d_model, num_fine_experts, bias=False)
        self._apply_freeze_router_state()

        # Gate + Up (Combined)
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                num_fine_experts, self.d_model, 2 * self.intermediate_dim
            )
        )
        # Down
        self.down_proj = nn.Parameter(
            torch.empty(num_fine_experts, self.intermediate_dim, self.d_model)
        )

        self.shared_experts = DeepseekV3MLP(
            hidden_size=d_model,
            intermediate_size=int(d_model * ff_mult * num_shared_experts),
        )
        self.mlp_dropout = (
            nn.Dropout(mlp_dropout) if mlp_dropout > 0.0 else nn.Identity()
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.gate_up_proj)
        nn.init.xavier_uniform_(self.down_proj)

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
        gate_up_key = prefix + "gate_up_proj"
        current_gate_up_shape = tuple(self.gate_up_proj.shape)
        legacy_gate_up_shape = (
            self.num_fine_experts,
            2 * self.intermediate_dim,
            self.d_model,
        )

        down_key = prefix + "down_proj"
        current_down_shape = tuple(self.down_proj.shape)
        legacy_down_shape = (
            self.num_fine_experts,
            self.d_model,
            self.intermediate_dim,
        )

        is_legacy_layout = None
        if gate_up_key in state_dict:
            gate_up_shape = tuple(state_dict[gate_up_key].shape)
            gate_up_is_current = gate_up_shape == current_gate_up_shape
            gate_up_is_legacy = gate_up_shape == legacy_gate_up_shape
            if gate_up_is_current and not gate_up_is_legacy:
                is_legacy_layout = False
            elif gate_up_is_legacy and not gate_up_is_current:
                is_legacy_layout = True
        if is_legacy_layout is None and down_key in state_dict:
            down_shape = tuple(state_dict[down_key].shape)
            down_is_current = down_shape == current_down_shape
            down_is_legacy = down_shape == legacy_down_shape
            if down_is_current and not down_is_legacy:
                is_legacy_layout = False
            elif down_is_legacy and not down_is_current:
                is_legacy_layout = True

        if gate_up_key in state_dict:
            gate_up_w = state_dict[gate_up_key]
            gate_up_shape = tuple(gate_up_w.shape)
            gate_up_is_legacy_only = (
                gate_up_shape == legacy_gate_up_shape
                and gate_up_shape != current_gate_up_shape
            )
            gate_up_is_ambiguous = (
                gate_up_shape == legacy_gate_up_shape
                and gate_up_shape == current_gate_up_shape
            )
            if gate_up_is_legacy_only or (
                gate_up_is_ambiguous and is_legacy_layout
            ):
                state_dict[gate_up_key] = gate_up_w.transpose(
                    -2, -1
                ).contiguous()

        if down_key in state_dict:
            down_w = state_dict[down_key]
            down_shape = tuple(down_w.shape)
            down_is_legacy_only = (
                down_shape == legacy_down_shape
                and down_shape != current_down_shape
            )
            down_is_ambiguous = (
                down_shape == legacy_down_shape
                and down_shape == current_down_shape
            )
            if down_is_legacy_only or (down_is_ambiguous and is_legacy_layout):
                state_dict[down_key] = down_w.transpose(-2, -1).contiguous()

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

    def _apply_freeze_router_state(self) -> None:
        self.router.requires_grad_(not self.freeze_router)

    def reset_routing_stats(self) -> None:
        self.routing_counts_accum.zero_()
        self.last_router_distribution = None
        self.last_router_logits = None
        self.last_routed_expert_usage.zero_()
        self.last_routed_active_expert_count.zero_()
        self.last_routed_max_expert_frac.zero_()
        self.last_dense_expert_usage.zero_()
        self.last_inactive_expert_margin_to_topk_loss_value.zero_()
        self.last_inactive_expert_margin_to_topk_target.zero_()
        self.last_inactive_expert_margin_to_topk_loss = None
        self.last_selected_expert_margin_to_unselected.zero_()
        self.last_selected_expert_margin_to_unselected_loss_value.zero_()
        self.last_selected_expert_margin_to_unselected_loss = None
        self.last_moe_load_balance_loss_value.zero_()
        self.last_moe_load_balance_loss = None

    def accumulate_routing_stats(self, topk_idx: torch.Tensor) -> None:
        with torch.no_grad():
            counts = torch.bincount(
                topk_idx.reshape(-1), minlength=self.num_fine_experts
            )
            self.routing_counts_accum.add_(counts)

    def _apply_bias_update_from_counts(self, counts: torch.Tensor) -> None:
        with torch.no_grad():
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            total = counts.sum()
            if int(total.item()) == 0:
                self.last_active_expert_ratio.zero_()
                self.last_max_expert_frac.zero_()
                self.last_expert_count_cv.zero_()
                self.last_min_expert_frac.zero_()
                self.last_dead_expert_ratio.zero_()
                return
            if self.use_dynamic_bias:
                avg = counts.float().mean()
                error = avg - counts.float()
                self.expert_bias.add_(
                    self.bias_update_rate * torch.sign(error)
                )
            total = total.clamp_min(1)
            active_ratio = (counts > 0).to(torch.float32).mean()
            max_expert_frac = counts.max().to(torch.float32) / total.to(
                torch.float32
            )
            min_expert_frac = counts.min().to(torch.float32) / total.to(
                torch.float32
            )
            dead_expert_ratio = (counts == 0).to(torch.float32).mean()
            counts_f = counts.to(torch.float32)
            counts_mean = counts_f.mean().clamp_min(1.0e-6)
            counts_std = counts_f.std(unbiased=False)
            expert_count_cv = counts_std / counts_mean
            self.last_active_expert_ratio.copy_(active_ratio)
            self.last_max_expert_frac.copy_(max_expert_frac)
            self.last_expert_count_cv.copy_(expert_count_cv)
            self.last_min_expert_frac.copy_(min_expert_frac)
            self.last_dead_expert_ratio.copy_(dead_expert_ratio)
            usage = counts.to(torch.float32) / total.to(torch.float32)
            if bool(self.ema_routed_expert_usage_initialized.item()):
                self.ema_routed_expert_usage.mul_(
                    self.routed_expert_usage_ema_decay
                ).add_(
                    usage,
                    alpha=1.0 - self.routed_expert_usage_ema_decay,
                )
            else:
                self.ema_routed_expert_usage.copy_(usage)
                self.ema_routed_expert_usage_initialized.fill_(True)
            ema_usage = self.ema_routed_expert_usage
            ema_dead_ratio = (
                ema_usage <= self.routed_expert_usage_ema_dead_threshold
            ).to(torch.float32).mean()
            self.last_ema_dead_expert_ratio.copy_(ema_dead_ratio)
            self.last_ema_max_expert_frac.copy_(ema_usage.max())
            if self.use_dynamic_bias and self.expert_bias_clip > 0.0:
                self.expert_bias.clamp_(
                    min=-self.expert_bias_clip, max=self.expert_bias_clip
                )

    def apply_bias_update_from_counts(self) -> None:
        with torch.no_grad():
            counts = self.routing_counts_accum.clone()
            self.routing_counts_accum.zero_()
        self._apply_bias_update_from_counts(counts)

    def _update_routed_expert_stats_and_floor_loss(
        self,
        topk_idx: torch.Tensor,
        dense_distribution: torch.Tensor,
        choice_scores: torch.Tensor,
    ) -> torch.Tensor:
        counts = torch.bincount(
            topk_idx.reshape(-1), minlength=self.num_fine_experts
        ).to(torch.float32)
        total_assignments = max(int(topk_idx.numel()), 1)
        hard_usage = counts / float(total_assignments)
        active_count = (counts > 0).to(torch.float32).sum()
        max_frac = hard_usage.max() if hard_usage.numel() > 0 else counts.sum()
        with torch.no_grad():
            self.last_routed_expert_usage.copy_(
                hard_usage.to(self.last_routed_expert_usage.dtype)
            )
            self.last_routed_active_expert_count.copy_(
                active_count.to(self.last_routed_active_expert_count.dtype)
            )
            self.last_routed_max_expert_frac.copy_(
                max_frac.to(self.last_routed_max_expert_frac.dtype)
            )
        dense_usage = dense_distribution.to(torch.float32).mean(dim=(0, 1))
        with torch.no_grad():
            self.last_dense_expert_usage.copy_(
                dense_usage.detach().to(self.last_dense_expert_usage.dtype)
            )
        if self.moe_load_balance_enabled:
            load_balance_loss = (
                self.num_fine_experts
                * (hard_usage.detach() * dense_usage).sum()
            )
        else:
            load_balance_loss = dense_distribution.new_zeros(())
        with torch.no_grad():
            self.last_moe_load_balance_loss_value.copy_(
                load_balance_loss.detach().to(
                    self.last_moe_load_balance_loss_value.dtype
                )
            )
        self.last_moe_load_balance_loss = load_balance_loss
        kth_choice_score = choice_scores.gather(-1, topk_idx)[..., -1:]
        if self.top_k < self.num_fine_experts:
            selected_mask = F.one_hot(
                topk_idx, num_classes=self.num_fine_experts
            ).any(dim=-2)
            best_unselected_score = (
                choice_scores.masked_fill(
                    selected_mask, torch.finfo(choice_scores.dtype).min
                )
                .max(dim=-1, keepdim=True)
                .values
            )
            selected_margin_gap = kth_choice_score - best_unselected_score
            selected_margin = selected_margin_gap.mean()
        else:
            selected_margin_gap = choice_scores.new_zeros(
                choice_scores.shape[:2] + (1,)
            )
            selected_margin = choice_scores.new_zeros(())
        if self.selected_expert_margin_to_unselected_enabled:
            selected_margin_loss = torch.relu(
                self.selected_expert_margin_to_unselected_target
                - selected_margin_gap
            ).mean()
        else:
            selected_margin_loss = choice_scores.new_zeros(())
        with torch.no_grad():
            self.last_selected_expert_margin_to_unselected.copy_(
                selected_margin.detach().to(
                    self.last_selected_expert_margin_to_unselected.dtype
                )
            )
            self.last_selected_expert_margin_to_unselected_loss_value.copy_(
                selected_margin_loss.detach().to(
                    self.last_selected_expert_margin_to_unselected_loss_value.dtype
                )
            )
        self.last_selected_expert_margin_to_unselected_loss = (
            selected_margin_loss
        )

        if not self.inactive_expert_margin_to_topk_enabled:
            margin_loss = dense_distribution.new_zeros(())
            with torch.no_grad():
                self.last_inactive_expert_margin_to_topk_loss_value.zero_()
                self.last_inactive_expert_margin_to_topk_target.zero_()
            self.last_inactive_expert_margin_to_topk_loss = margin_loss
        else:
            inactive_usage_target = (
                hard_usage.max().clamp_min(1.0e-12)
                * self.inactive_expert_margin_to_topk_ratio_floor
            )
            inactive_mask = (hard_usage < inactive_usage_target).to(
                choice_scores.dtype
            )
            margin_gap = torch.relu(kth_choice_score - choice_scores)
            inactive_margin_sum = (
                margin_gap * inactive_mask.view(1, 1, self.num_fine_experts)
            ).sum()
            inactive_count = inactive_mask.sum()
            num_tokens = choice_scores.new_ones(
                choice_scores.shape[:2], dtype=choice_scores.dtype
            ).sum()
            normalizer = inactive_count.clamp_min(1.0) * num_tokens
            margin_loss = inactive_margin_sum / normalizer
            with torch.no_grad():
                self.last_inactive_expert_margin_to_topk_loss_value.copy_(
                    margin_loss.detach().to(
                        self.last_inactive_expert_margin_to_topk_loss_value.dtype
                    )
                )
                self.last_inactive_expert_margin_to_topk_target.copy_(
                    kth_choice_score.mean()
                    .detach()
                    .to(self.last_inactive_expert_margin_to_topk_target.dtype)
                )
            self.last_inactive_expert_margin_to_topk_loss = margin_loss

        return margin_loss

    @torch.compiler.disable
    def _compute_sparse_experts(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_scores: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.size()
        num_top_k = self.top_k

        is_exporting = torch.onnx.is_in_onnx_export()
        if is_exporting:
            # ONNX/runtime path: compute only selected experts (top_k),
            # avoiding O(num_experts) per-step overhead at bs=1.
            return self._compute_with_topk_selection(x, topk_idx, topk_scores)

        x_flat = x.view(-1, D)
        expert_ids = topk_idx.view(-1)
        scores = topk_scores.view(-1)

        raw_token_indices = (
            torch.arange(B * T, device=x.device)
            .unsqueeze(1)
            .expand(-1, num_top_k)
            .reshape(-1)
        )
        sorted_expert_ids, perm = torch.sort(expert_ids)
        sorted_token_indices = raw_token_indices[perm]
        x_sorted = x_flat[sorted_token_indices]
        scores_sorted = scores[perm]

        # Path B: High-Performance Grouped GEMM
        if self.sparse_expert_backend == "loop":
            output_sorted = self._compute_with_loop_fallback(
                x_sorted, sorted_expert_ids
            )
        else:
            output_sorted = self._compute_with_grouped_mm(
                x_sorted, sorted_expert_ids
            )

        output_sorted = output_sorted * scores_sorted.unsqueeze(-1)
        inv_perm = torch.argsort(perm)
        output_flat = output_sorted[inv_perm]
        output_final = output_flat.view(B * T, num_top_k, D).sum(dim=1)

        return output_final.view(B, T, D)

    def _compute_with_grouped_mm(
        self, x_sorted: torch.Tensor, sorted_expert_ids: torch.Tensor
    ) -> torch.Tensor:
        """Based on official implementation logic:
        - offsets must be Cumsum (End-Indices).
        - offsets length must be exactly Num_Experts (NOT N+1).
        - dtype must be int32.
        """
        tokens_per_expert = torch.bincount(
            sorted_expert_ids.long(), minlength=self.num_fine_experts
        )
        counts = tokens_per_expert[: self.num_fine_experts]

        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

        linear = _grouped_linear
        if getattr(self, 'expert_gemm_backend', 'torch') == 'cublas_fp32':
            from holomotion.src.models.layers.ops.fp32_grouped_mm import grouped_linear
            from holomotion.src.models.layers.ops.fp32_grouped_mm import make_group_plan
            plan = make_group_plan(offsets, experts=self.num_fine_experts, rows=x_sorted.shape[0])
            def linear(x, weight, offs=None):
                return grouped_linear(x, weight, plan=plan)
        gate_up_out = linear(x_sorted, self.gate_up_proj, offs=offsets)

        x1, x2 = gate_up_out.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2

        out = linear(hidden, self.down_proj, offs=offsets)

        return out

    def _compute_with_topk_selection(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_scores: torch.Tensor,
    ) -> torch.Tensor:
        """ONNX-friendly sparse expert compute that scales with top_k, not
        num_fine_experts.
        """
        B, T, D = x.shape
        N = B * T
        K = self.top_k
        orig_dtype = x.dtype

        x_tokens = x.reshape(N, D)
        idx = topk_idx.reshape(N, K)
        scores = topk_scores.reshape(N, K)

        x_rep = x_tokens[:, None, :].expand(N, K, D).reshape(N * K, D)
        idx_flat = idx.reshape(N * K)
        compute_dtype = self.gate_up_proj.dtype
        if x_rep.dtype != compute_dtype:
            x_rep = x_rep.to(compute_dtype)

        gate_up_w = self.gate_up_proj.index_select(0, idx_flat)
        gate_up_out = torch.bmm(x_rep.unsqueeze(1), gate_up_w).squeeze(1)

        x1, x2 = gate_up_out.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2

        down_w = self.down_proj.index_select(0, idx_flat)
        sparse_flat = torch.bmm(hidden.unsqueeze(1), down_w).squeeze(1)
        if sparse_flat.dtype != orig_dtype:
            sparse_flat = sparse_flat.to(orig_dtype)

        sparse = sparse_flat.view(N, K, D)
        weighted = sparse * scores.to(sparse.dtype).unsqueeze(-1)
        out = weighted.sum(dim=1)
        return out.view(B, T, D)

    def _compute_with_loop_fallback(
        self, x_sorted: torch.Tensor, sorted_expert_ids: torch.Tensor
    ) -> torch.Tensor:
        """Path A: Loop Fallback (Compatible with F.linear and 3D Weights)"""
        results = []
        for i in range(self.num_fine_experts):
            mask = sorted_expert_ids == i
            inp_i = x_sorted[mask]

            # Gate + Up
            w_gate_up = self.gate_up_proj[i].transpose(0, 1)
            gate_up_out = F.linear(inp_i, w_gate_up)

            x1, x2 = gate_up_out.chunk(2, dim=-1)
            hidden = F.silu(x1) * x2

            # Down
            w_down = self.down_proj[i].transpose(0, 1)
            out_i = F.linear(hidden, w_down)
            results.append(out_i)

        return torch.cat(results, dim=0)

    def compute_moe_ffn(
        self,
        x: torch.Tensor,
        router_x: torch.Tensor | None = None,
        *,
        return_routing_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.num_fine_experts == 1024 and getattr(self, "require_router_x", False):
            from holomotion.src.models.layers.ops.routing import torch_ffn

            return torch_ffn(self, x, router_x, return_routing_debug=return_routing_debug)
        B, T, D = x.shape
        should_cache_router_distribution = (
            self.collect_routing_stats and self.collect_router_distribution
        ) or self.capture_router_distribution
        should_cache_router_logits = self.capture_router_logits
        # 1. Shared Experts (Dense Path)
        shared_out = self.shared_experts(x)

        # 2. Router (Gating)
        if router_x is None and getattr(self, "require_router_x", False):
            raise ValueError("SuperMimic routing requires the reference motion input")
        router_input = x if router_x is None else router_x
        if router_input.shape[:-1] != x.shape[:-1]:
            raise ValueError(
                "router_x must have the same batch and token dimensions as x: "
                f"x={tuple(x.shape)}, router_x={tuple(router_input.shape)}"
            )
        if self.freeze_router:
            with torch.no_grad():
                logits = self.router(router_input)
        else:
            logits = self.router(router_input)
        logits_fp32 = logits.to(torch.float32)
        bias_fp32 = None
        if self.use_dynamic_bias:
            bias_fp32 = self.expert_bias.to(
                device=logits.device, dtype=torch.float32
            )

        if self.routing_score_fn == "softmax":
            choice_logits = logits_fp32
            if bias_fp32 is not None:
                # Keep dynamic bias as a selection correction, not a mixture-weight shaper.
                choice_logits = choice_logits + bias_fp32
            choice_scores = choice_logits
            _, topk_idx = torch.topk(choice_scores, self.top_k, dim=-1)
            dense_distribution = torch.softmax(logits_fp32, dim=-1)
            if torch.onnx.is_in_onnx_export():
                selected_probs = dense_distribution.gather(-1, topk_idx)
            else:
                selected_logits = logits_fp32.gather(-1, topk_idx)
                log_z = torch.logsumexp(logits_fp32, dim=-1, keepdim=True)
                selected_probs = torch.exp(selected_logits - log_z)
            topk_scores = selected_probs / selected_probs.sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0e-20)
            router_distribution = None
            if should_cache_router_distribution:
                router_distribution = dense_distribution
        else:  # sigmoid
            scores = torch.sigmoid(logits_fp32)
            dense_distribution = scores / scores.sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0e-20)
            scores_for_choice = scores
            if bias_fp32 is not None:
                # DeepSeek-style correction bias for expert choice.
                scores_for_choice = scores_for_choice + bias_fp32
            choice_scores = scores_for_choice
            _, topk_idx = torch.topk(choice_scores, self.top_k, dim=-1)
            selected_scores = scores.gather(-1, topk_idx)
            # Match DeepSeek-style routing: bias affects only expert choice,
            # while the expert mixing weights come from the original sigmoid
            # affinities normalized over the selected experts.
            topk_scores = selected_scores / selected_scores.sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0e-20)
            router_distribution = None
            if should_cache_router_distribution:
                router_distribution = dense_distribution

        if getattr(self, "stage2_entmax_target_k", 0):
            from holomotion.src.models.layers.ops.routing import torch_entmax_route

            dense_distribution = torch_entmax_route(
                logits_fp32, self.stage2_entmax_progress, self.stage2_entmax_target_k
            )
            topk_scores = dense_distribution.gather(-1, topk_idx)
            if should_cache_router_distribution:
                router_distribution = dense_distribution
        if getattr(self, "stage2_measure_routing", False):
            weights = topk_scores.detach().float()
            active = (weights > 0).sum(dim=-1).float().mean()
            top2 = weights.topk(2, dim=-1).values.sum(dim=-1)
            self.stage2_stats = {
                "router_active_nonshared_experts": active,
                "router_zero_weight_fraction": 1.0 - active / self.num_fine_experts,
                "router_top2_weight_mass": (top2 / weights.sum(dim=-1)).mean(),
            }
        if self.collect_routing_stats:
            self.accumulate_routing_stats(topk_idx)
        if (
            should_cache_router_distribution
            and router_distribution is not None
        ):
            self.last_router_distribution = router_distribution
        else:
            self.last_router_distribution = None
        if should_cache_router_logits:
            self.last_router_logits = logits_fp32
        else:
            self.last_router_logits = None
        self._update_routed_expert_stats_and_floor_loss(
            topk_idx=topk_idx,
            dense_distribution=dense_distribution,
            choice_scores=choice_scores,
        )
        if self.routing_scale != 1.0:
            topk_scores = topk_scores * self.routing_scale
        topk_scores = topk_scores.to(logits.dtype)

        # 3. Sparse Experts Computation (Grouped MM / ONNX Loop)
        sparse_out = self._compute_sparse_experts(x, topk_idx, topk_scores)

        # 4. Combine
        if getattr(self, "match_shared_dtype", False):
            sparse_out = sparse_out.to(shared_out.dtype)
        if (expert_scale := getattr(self, "routed_expert_output_scale", None)) is not None:
            sparse_out = sparse_out * expert_scale
        output = shared_out + sparse_out
        output = self.mlp_dropout(output)

        if return_routing_debug:
            return output, topk_idx, logits_fp32
        return output

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor = None,
        sin: torch.Tensor = None,
        mask: torch.Tensor | None = None,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        router_x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass compatible with ONNX and Attention/Norm."""
        norm_x = self.norm1(x)
        attn_out = self.attn(norm_x, cos, sin, mask)
        x = x + attn_out
        if self.use_cross_attn and memory is not None:
            x_cross = self.norm_cross(x)
            if memory.ndim == 4:
                b, t, d_model = x_cross.shape
                _, _, n_fut, _ = memory.shape
                q = x_cross.reshape(b * t, 1, d_model)
                mem = memory.reshape(b * t, n_fut, d_model)
                mem_mask = None
                if memory_mask is not None:
                    if memory_mask.ndim != 3:
                        raise ValueError(
                            "memory_mask for 4D memory must have shape [B, T, N_fut]"
                        )
                    mem_mask = memory_mask.reshape(b * t, 1, 1, n_fut)
                cross = self.cross_attn(q, mem, mem_mask).reshape(
                    b, t, d_model
                )
            else:
                cross = self.cross_attn(x_cross, memory, memory_mask)
            x = x + cross

        h = self.norm2(x)
        ffn_out = self.compute_moe_ffn(h, router_x=router_x)
        x = x + ffn_out

        return x


class ModernTransformerBlock(nn.Module):
    """Modern Transformer block with pre-norm, SwiGLU MLP, and modern attention.

    Features:
        - Pre-normalization with RMSNorm.
        - ModernAttention (GQA, QK-Norm, RealRoPE, Gated Attention).
        - DeepseekV3MLP (SwiGLU) for feed-forward.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        ff_mult: float = 4,
        use_qk_norm: bool = True,
        use_gated_attn: bool = True,
        gated_attn_type: str = "headwise",
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        use_cross_attn: bool = False,
    ):
        super().__init__()
        self.use_cross_attn = bool(use_cross_attn)
        self.norm1 = RMSNorm(d_model)
        self.attn = ModernAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            use_qk_norm=use_qk_norm,
            use_gated_attn=use_gated_attn,
            gated_attn_type=gated_attn_type,
            attn_dropout=attn_dropout,
        )
        if self.use_cross_attn:
            self.norm_cross = RMSNorm(d_model)
            self.cross_attn = ModernCrossAttention(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                use_qk_norm=use_qk_norm,
                use_gated_attn=use_gated_attn,
                gated_attn_type=gated_attn_type,
                attn_dropout=attn_dropout,
            )
        else:
            self.norm_cross = None
            self.cross_attn = None
        self.norm2 = RMSNorm(d_model)
        self.mlp = DeepseekV3MLP(
            hidden_size=d_model, intermediate_size=int(d_model * ff_mult)
        )
        self.mlp_dropout = (
            nn.Dropout(mlp_dropout) if mlp_dropout > 0.0 else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with pre-norm residual connections.

        Args:
            x: Input tensor [B, T, d_model].
            freqs_cis: RoPE frequencies [T, head_dim // 2].
            mask: Attention mask [T, T] or [B, T, T], True = allowed (can attend).

        Returns:
            out: Output tensor [B, T, d_model].
        """
        x = x + self.attn(self.norm1(x), cos, sin, mask)
        if self.use_cross_attn and memory is not None:
            x_cross = self.norm_cross(x)
            if memory.ndim == 4:
                b, t, d_model = x_cross.shape
                _, _, n_fut, _ = memory.shape
                q = x_cross.reshape(b * t, 1, d_model)
                mem = memory.reshape(b * t, n_fut, d_model)
                mem_mask = None
                if memory_mask is not None:
                    if memory_mask.ndim != 3:
                        raise ValueError(
                            "memory_mask for 4D memory must have shape [B, T, N_fut]"
                        )
                    mem_mask = memory_mask.reshape(b * t, 1, 1, n_fut)
                cross = self.cross_attn(q, mem, mem_mask).reshape(
                    b, t, d_model
                )
            else:
                cross = self.cross_attn(x_cross, memory, memory_mask)
            x = x + cross
        x = x + self.mlp_dropout(self.mlp(self.norm2(x)))
        return x


def _grouped_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """input: [Total_Tokens, In_Dim]
    weight: [Num_Experts, In_Dim, Out_Dim]
    """
    orig_dtype = input.dtype
    if input.dtype != weight.dtype:
        input = input.to(weight.dtype)
    out = torch._grouped_mm(input, weight, offs=offs)
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    if bias is not None:
        out = out + bias
    return out
