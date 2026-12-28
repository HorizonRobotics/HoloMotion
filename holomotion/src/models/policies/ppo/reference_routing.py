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


import math
import torch.nn as nn
import torch
from holomotion.src.models.layers.normalization import RMSNorm
from holomotion.src.models.layers.attention import ModernAttention
from holomotion.src.models.layers.attention import SingleQueryAttentionPool
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
from holomotion.src.models.policies.ppo.moe import GroupedMoETransformerPolicy

class ReferenceMotionConvRouterEncoder(nn.Module):
    """Conv1d encoder for reference-motion router sequences."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        conv_channels: int = 128,
        conv_layers: int = 2,
        conv_kernel_size: int = 3,
        pool_type: str = "avg",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.conv_channels = int(conv_channels)
        self.conv_layers = int(conv_layers)
        self.conv_kernel_size = int(conv_kernel_size)
        self.pool_type = str(pool_type).lower()
        if self.input_dim <= 0:
            raise ValueError(
                f"input_dim must be positive, got {self.input_dim}"
            )
        if self.output_dim <= 0:
            raise ValueError(
                f"output_dim must be positive, got {self.output_dim}"
            )
        if self.conv_channels <= 0:
            raise ValueError(
                f"conv_channels must be positive, got {self.conv_channels}"
            )
        if self.conv_layers <= 0:
            raise ValueError(
                f"conv_layers must be positive, got {self.conv_layers}"
            )
        if self.conv_kernel_size <= 0:
            raise ValueError(
                f"conv_kernel_size must be positive, got {self.conv_kernel_size}"
            )
        if self.pool_type not in {"avg", "max"}:
            raise ValueError(
                f"pool_type must be one of {{'avg','max'}}, got {self.pool_type}"
            )

        padding = self.conv_kernel_size // 2
        conv_modules: list[nn.Module] = []
        in_ch = self.input_dim
        for _ in range(self.conv_layers):
            conv_modules.append(
                nn.Conv1d(
                    in_channels=in_ch,
                    out_channels=self.conv_channels,
                    kernel_size=self.conv_kernel_size,
                    padding=padding,
                    bias=True,
                )
            )
            conv_modules.append(nn.SiLU())
            in_ch = self.conv_channels
        self.temporal_trunk = nn.Sequential(*conv_modules)
        if self.pool_type == "avg":
            self.pool = nn.AdaptiveAvgPool1d(1)
        else:
            self.pool = nn.AdaptiveMaxPool1d(1)
        self.out_proj = nn.Sequential(
            nn.Linear(self.conv_channels, self.output_dim),
            nn.SiLU(),
            nn.Linear(self.output_dim, self.output_dim),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        if seq.ndim != 3:
            raise ValueError(
                f"Expected router seq with shape [B, T, D], got {tuple(seq.shape)}."
            )
        if int(seq.shape[-1]) != self.input_dim:
            raise ValueError(
                "Router seq dim mismatch: expected "
                f"{self.input_dim}, got {int(seq.shape[-1])}."
            )
        x = seq.transpose(1, 2)
        x = self.temporal_trunk(x)
        x = self.pool(x).squeeze(-1)
        return self.out_proj(x)


class ReferenceRoutedGroupedMoETransformerPolicy(GroupedMoETransformerPolicy):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        module_config_dict: dict,
    ):
        module_config = dict(module_config_dict)
        router_input_dim = module_config.get("router_input_dim", None)
        router_feature_indices = module_config.get(
            "router_feature_indices", None
        )
        if router_input_dim is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicy requires router_input_dim."
            )
        if router_feature_indices is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicy requires "
                "router_feature_indices."
            )

        self.router_input_dim = int(router_input_dim)
        self.router_source_input_dim = int(
            module_config.get("router_source_input_dim", input_dim)
        )
        self.router_feature_indices = tuple(
            int(idx) for idx in router_feature_indices
        )
        if self.router_input_dim <= 0:
            raise ValueError(
                f"router_input_dim must be positive, got {self.router_input_dim}."
            )
        if len(self.router_feature_indices) != self.router_input_dim:
            raise ValueError(
                "router_input_dim must match len(router_feature_indices): "
                f"{self.router_input_dim} vs {len(self.router_feature_indices)}."
            )
        if any(idx < 0 for idx in self.router_feature_indices):
            raise ValueError(
                f"router_feature_indices must be non-negative, got {self.router_feature_indices}."
            )
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            module_config_dict=module_config,
        )
        if any(idx >= self.router_source_input_dim for idx in self.router_feature_indices):
            raise ValueError(
                "router_feature_indices exceed the flat actor obs dim "
                f"{self.router_source_input_dim}: {self.router_feature_indices}"
            )
        self.router_embed_mlp_hidden = int(
            module_config.get(
                "router_embed_mlp_hidden", self.obs_embed_mlp_hidden
            )
        )
        self.register_buffer(
            "_router_feature_indices",
            torch.tensor(self.router_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.router_obs_embed = nn.Sequential(
            nn.Linear(self.router_input_dim, self.router_embed_mlp_hidden),
            nn.SiLU(),
            nn.Linear(self.router_embed_mlp_hidden, self.d_model),
        )
        self._apply_freeze_router_state()

    def _apply_freeze_router_state(self) -> None:
        super()._apply_freeze_router_state()
        self.router_obs_embed.requires_grad_(not self.freeze_router)

    def _compute_router_hidden(self, x: torch.Tensor) -> torch.Tensor | None:
        expected = int(
            getattr(self, "router_source_input_dim", self.input_dim)
        )
        if x.shape[-1] != expected:
            raise ValueError(
                "Reference-routed policy expected router source dim "
                f"{expected}, got {x.shape[-1]}."
            )
        router_idx = self._router_feature_indices
        if router_idx.device != x.device:
            router_idx = router_idx.to(x.device)
        router_obs = torch.index_select(x, dim=x.ndim - 1, index=router_idx)
        return self.router_obs_embed(router_obs)


class ReferenceRoutedGroupedMoETransformerPolicyV2(
    GroupedMoETransformerPolicy
):
    supports_explicit_ref_aux_hidden = True

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        module_config_dict: dict,
    ):
        module_config = dict(module_config_dict)
        if bool(module_config.get("use_future_cross_attn", False)):
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 does not "
                "support use_future_cross_attn=True."
            )
        state_obs_input_dim = module_config.get("state_obs_input_dim", None)
        ref_cur_token_dim = module_config.get("ref_cur_token_dim", None)
        ref_fut_token_dim = module_config.get("ref_fut_token_dim", None)
        ref_fut_seq_len = module_config.get("ref_fut_seq_len", None)
        state_feature_indices = module_config.get(
            "state_feature_indices", None
        )
        ref_cur_feature_indices = module_config.get(
            "ref_cur_feature_indices", None
        )
        ref_fut_slices = module_config.get("ref_fut_slices", None)
        if state_obs_input_dim is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 requires "
                "state_obs_input_dim."
            )
        if ref_cur_token_dim is None or ref_fut_token_dim is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 requires "
                "ref_cur_token_dim and ref_fut_token_dim."
            )
        if ref_fut_seq_len is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 requires "
                "ref_fut_seq_len."
            )
        if state_feature_indices is None or ref_cur_feature_indices is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 requires "
                "state_feature_indices and ref_cur_feature_indices."
            )
        if ref_fut_slices is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 requires "
                "ref_fut_slices."
            )

        self.full_obs_input_dim = int(input_dim)
        self.state_obs_input_dim = int(state_obs_input_dim)
        self.ref_cur_token_dim = int(ref_cur_token_dim)
        self.ref_fut_token_dim = int(ref_fut_token_dim)
        self.ref_fut_seq_len = int(ref_fut_seq_len)
        self.state_feature_indices = tuple(
            int(idx) for idx in state_feature_indices
        )
        self.ref_cur_feature_indices = tuple(
            int(idx) for idx in ref_cur_feature_indices
        )
        self.ref_fut_slices = tuple(
            (int(start), int(end), int(dim))
            for start, end, dim in ref_fut_slices
        )
        if self.state_obs_input_dim <= 0:
            raise ValueError(
                "state_obs_input_dim must be positive, got "
                f"{self.state_obs_input_dim}."
            )
        if self.ref_cur_token_dim <= 0 or self.ref_fut_token_dim <= 0:
            raise ValueError(
                "ref token dims must be positive, got "
                f"{self.ref_cur_token_dim} and {self.ref_fut_token_dim}."
            )
        if self.ref_cur_token_dim != self.ref_fut_token_dim:
            raise ValueError(
                "current/future ref token dims must match, got "
                f"{self.ref_cur_token_dim} and {self.ref_fut_token_dim}."
            )
        if self.ref_fut_seq_len <= 0:
            raise ValueError(
                f"ref_fut_seq_len must be positive, got {self.ref_fut_seq_len}."
            )
        if len(self.state_feature_indices) != self.state_obs_input_dim:
            raise ValueError(
                "state_obs_input_dim must match len(state_feature_indices): "
                f"{self.state_obs_input_dim} vs {len(self.state_feature_indices)}."
            )
        if len(self.ref_cur_feature_indices) != self.ref_cur_token_dim:
            raise ValueError(
                "ref_cur_token_dim must match len(ref_cur_feature_indices): "
                f"{self.ref_cur_token_dim} vs {len(self.ref_cur_feature_indices)}."
            )
        fut_flat_dim = 0
        for start, end, dim in self.ref_fut_slices:
            if end <= start or dim <= 0:
                raise ValueError(
                    f"Invalid ref_fut_slices entry {(start, end, dim)}."
                )
            if (end - start) != self.ref_fut_seq_len * dim:
                raise ValueError(
                    "Future ref slice span must equal ref_fut_seq_len * dim, got "
                    f"{(start, end, dim)} with ref_fut_seq_len={self.ref_fut_seq_len}."
                )
            fut_flat_dim += end - start
        expected_full_input_dim = (
            self.state_obs_input_dim + self.ref_cur_token_dim + fut_flat_dim
        )
        if self.full_obs_input_dim != expected_full_input_dim:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 expected full "
                f"input dim {expected_full_input_dim}, got {self.full_obs_input_dim}."
            )

        self.ref_hist_n_layers = int(module_config.get("ref_hist_n_layers", 1))
        if self.ref_hist_n_layers != 1:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 currently supports "
                "exactly one ref history attention layer."
            )
        self.ref_future_conv_channels = int(
            module_config.get(
                "ref_future_conv_channels", self.ref_cur_token_dim
            )
        )
        self.ref_future_conv_layers = int(
            module_config.get("ref_future_conv_layers", 2)
        )
        self.ref_future_conv_kernel_size = int(
            module_config.get("ref_future_conv_kernel_size", 3)
        )
        self.ref_future_conv_stride = int(
            module_config.get("ref_future_conv_stride", 2)
        )
        if self.ref_future_conv_layers <= 0:
            raise ValueError(
                "ref_future_conv_layers must be positive, got "
                f"{self.ref_future_conv_layers}."
            )
        if self.ref_future_conv_kernel_size <= 0:
            raise ValueError(
                "ref_future_conv_kernel_size must be positive, got "
                f"{self.ref_future_conv_kernel_size}."
            )
        if self.ref_future_conv_stride <= 0:
            raise ValueError(
                "ref_future_conv_stride must be positive, got "
                f"{self.ref_future_conv_stride}."
            )

        module_config["input_dim_override"] = self.state_obs_input_dim
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            module_config_dict=module_config,
        )
        self.onnx_kv_layers = int(self.ref_hist_n_layers + self.n_layers)
        self.register_buffer(
            "_state_feature_indices",
            torch.tensor(self.state_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_ref_cur_feature_indices",
            torch.tensor(self.ref_cur_feature_indices, dtype=torch.long),
            persistent=False,
        )

        self.ref_frame_embed = nn.Sequential(
            nn.Linear(self.ref_cur_token_dim, self.obs_embed_mlp_hidden),
            nn.SiLU(),
            nn.Linear(self.obs_embed_mlp_hidden, self.d_model),
        )
        self.ref_hist_norm = RMSNorm(self.d_model)
        self.ref_hist_attn = ModernAttention(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            use_qk_norm=self.use_qk_norm,
            use_gated_attn=self.use_gated_attn,
            gated_attn_type=self.gated_attn_type,
            attn_dropout=self.attn_dropout,
        )
        self.ref_hist_out_norm = RMSNorm(self.d_model)

        padding = self.ref_future_conv_kernel_size // 2
        conv_modules: list[nn.Module] = []
        in_ch = self.d_model
        for layer_idx in range(self.ref_future_conv_layers):
            out_ch = (
                self.d_model
                if layer_idx == self.ref_future_conv_layers - 1
                else self.ref_future_conv_channels
            )
            conv_modules.append(
                nn.Conv1d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=self.ref_future_conv_kernel_size,
                    stride=self.ref_future_conv_stride,
                    padding=padding,
                    bias=True,
                )
            )
            conv_modules.append(nn.SiLU())
            in_ch = out_ch
        self.ref_future_conv = nn.Sequential(*conv_modules)

        self.actor_ref_pool = SingleQueryAttentionPool(self.d_model)
        self.router_ref_pool = SingleQueryAttentionPool(self.d_model)
        self.router_query = nn.Parameter(torch.zeros(self.d_model))
        self.actor_ref_ctx_norm = RMSNorm(self.d_model)
        self.actor_film_hidden_norm = RMSNorm(self.d_model)
        self.actor_ref_film = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 2 * self.d_model),
        )
        nn.init.zeros_(self.actor_ref_film[-1].weight)
        nn.init.zeros_(self.actor_ref_film[-1].bias)
        self.actor_film_gain_max = float(
            module_config.get("actor_film_gain_max", 1.0)
        )
        self.actor_film_gain_init = float(
            module_config.get("actor_film_gain_init", 0.05)
        )
        if self.actor_film_gain_max <= 0.0:
            raise ValueError(
                "actor_film_gain_max must be positive, got "
                f"{self.actor_film_gain_max}."
            )
        if not (0.0 < self.actor_film_gain_init < self.actor_film_gain_max):
            raise ValueError(
                "actor_film_gain_init must be in (0, actor_film_gain_max), "
                f"got {self.actor_film_gain_init} with max "
                f"{self.actor_film_gain_max}."
            )
        gain_init_ratio = self.actor_film_gain_init / self.actor_film_gain_max
        self.actor_film_gain_raw = nn.Parameter(
            torch.full(
                (self.d_model,),
                math.log(gain_init_ratio / (1.0 - gain_init_ratio)),
            )
        )
        self.actor_film_scale_max = 0.5
        self.actor_film_shift_max = 0.5
        self.actor_film_delta_rms_eps = float(
            module_config.get("actor_film_delta_rms_eps", 1.0e-6)
        )
        if self.actor_film_delta_rms_eps <= 0.0:
            raise ValueError(
                "actor_film_delta_rms_eps must be positive, got "
                f"{self.actor_film_delta_rms_eps}."
            )

        self._ref_hist_k_cache: torch.Tensor | None = None
        self._ref_hist_v_cache: torch.Tensor | None = None
        self._apply_freeze_router_state()

    def _apply_freeze_router_state(self) -> None:
        super()._apply_freeze_router_state()
        requires_grad = not self.freeze_router
        self.ref_frame_embed.requires_grad_(requires_grad)
        self.ref_hist_norm.requires_grad_(requires_grad)
        self.ref_hist_attn.requires_grad_(requires_grad)
        self.ref_hist_out_norm.requires_grad_(requires_grad)
        self.ref_future_conv.requires_grad_(requires_grad)
        self.router_ref_pool.requires_grad_(requires_grad)
        self.router_query.requires_grad_(requires_grad)

    def _build_shared_ref_tokens(
        self,
        ref_cur_x: torch.Tensor,
        ref_fut_x: torch.Tensor,
        pos: torch.Tensor,
        tgt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        with self._router_no_grad_context():
            ref_cur_h = self.ref_frame_embed(ref_cur_x)
            ref_hist_attn = self.ref_hist_attn(
                self.ref_hist_norm(ref_cur_h),
                *self.get_cos_sin(ref_cur_h, pos),
                mask=tgt_mask,
            )
            ref_hist_h = self.ref_hist_out_norm(ref_cur_h + ref_hist_attn)
            ref_fut_tokens = self._encode_future_tokens(ref_fut_x)
            return torch.cat([ref_hist_h.unsqueeze(2), ref_fut_tokens], dim=2)

    def _build_shared_ref_tokens_single_step(
        self,
        ref_cur_x: torch.Tensor,
        ref_fut_x: torch.Tensor,
        pos_ids: torch.Tensor,
        *,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        new_len: torch.Tensor,
        insert_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._router_no_grad_context():
            ref_cur_h = self.ref_frame_embed(ref_cur_x)[:, None, :]
            ref_cos, ref_sin = self.get_cos_sin(ref_cur_h, pos_ids)
            ref_hist_attn, ref_k_cache, ref_v_cache = (
                self.ref_hist_attn.forward_single_token(
                    self.ref_hist_norm(ref_cur_h),
                    ref_cos,
                    ref_sin,
                    k_cache,
                    v_cache,
                    new_len,
                    insert_pos,
                )
            )
            ref_hist_h = self.ref_hist_out_norm(ref_cur_h + ref_hist_attn)
            ref_fut_tokens = self._encode_future_tokens(ref_fut_x)
            shared_ref_tokens = torch.cat([ref_hist_h, ref_fut_tokens], dim=1)
        return shared_ref_tokens, ref_k_cache, ref_v_cache

    def _split_actor_ref_inputs(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim not in (2, 3):
            raise ValueError(
                f"Expected full obs tensor with ndim 2 or 3, got {x.ndim}."
            )
        if int(x.shape[-1]) != self.full_obs_input_dim:
            raise ValueError(
                "Full obs dim mismatch for reference router V2: expected "
                f"{self.full_obs_input_dim}, got {int(x.shape[-1])}."
            )
        state_idx = self._state_feature_indices.to(x.device)
        ref_cur_idx = self._ref_cur_feature_indices.to(x.device)
        state_x = torch.index_select(x, dim=x.ndim - 1, index=state_idx)
        ref_cur_x = torch.index_select(x, dim=x.ndim - 1, index=ref_cur_idx)
        fut_parts: list[torch.Tensor] = []
        for start, end, dim in self.ref_fut_slices:
            chunk = x[..., start:end]
            if x.ndim == 2:
                fut_parts.append(
                    chunk.reshape(int(x.shape[0]), self.ref_fut_seq_len, dim)
                )
            else:
                fut_parts.append(
                    chunk.reshape(
                        int(x.shape[0]),
                        int(x.shape[1]),
                        self.ref_fut_seq_len,
                        dim,
                    )
                )
        ref_fut_x = torch.cat(fut_parts, dim=-1)
        return state_x, ref_cur_x, ref_fut_x

    def _encode_future_tokens(self, ref_fut_x: torch.Tensor) -> torch.Tensor:
        if ref_fut_x.ndim == 3:
            fut = self.ref_frame_embed(ref_fut_x)
            return self.ref_future_conv(fut.transpose(1, 2)).transpose(1, 2)
        if ref_fut_x.ndim == 4:
            batch, time, seq_len, dim = ref_fut_x.shape
            fut = self.ref_frame_embed(
                ref_fut_x.reshape(batch * time, seq_len, dim)
            )
            fut = self.ref_future_conv(fut.transpose(1, 2)).transpose(1, 2)
            return fut.reshape(batch, time, fut.shape[1], self.d_model)
        raise ValueError(
            f"Expected ref_fut_x with ndim 3 or 4, got {ref_fut_x.ndim}."
        )

    def _pool_router_context(
        self, shared_ref_tokens: torch.Tensor
    ) -> torch.Tensor:
        with self._router_no_grad_context():
            if shared_ref_tokens.ndim == 3:
                query = self.router_query.to(
                    device=shared_ref_tokens.device,
                    dtype=shared_ref_tokens.dtype,
                )[None, :].expand(int(shared_ref_tokens.shape[0]), -1)
            elif shared_ref_tokens.ndim == 4:
                query = self.router_query.to(
                    device=shared_ref_tokens.device,
                    dtype=shared_ref_tokens.dtype,
                )[None, None, :].expand(
                    int(shared_ref_tokens.shape[0]),
                    int(shared_ref_tokens.shape[1]),
                    -1,
                )
            else:
                raise ValueError(
                    "shared_ref_tokens must have ndim 3 or 4, got "
                    f"{shared_ref_tokens.ndim}."
                )
            return self.router_ref_pool(query, shared_ref_tokens)

    def _apply_actor_ref_film(
        self, state_hidden: torch.Tensor, actor_ref_ctx: torch.Tensor
    ) -> torch.Tensor:
        ctx = self.actor_ref_ctx_norm(actor_ref_ctx)
        scale_raw, shift_raw = self.actor_ref_film(ctx).chunk(2, dim=-1)
        scale = self.actor_film_scale_max * torch.tanh(scale_raw)
        shift = self.actor_film_shift_max * torch.tanh(shift_raw)
        hidden_norm = self.actor_film_hidden_norm(state_hidden)
        delta = scale * hidden_norm + shift
        delta = self._normalize_actor_film_delta(delta)
        gain = self._actor_film_gain().to(
            device=state_hidden.device, dtype=state_hidden.dtype
        )
        expand_shape = [1] * (delta.ndim - 1) + [self.d_model]
        return state_hidden + delta * gain.view(*expand_shape)

    def _actor_film_gain(self) -> torch.Tensor:
        return self.actor_film_gain_max * torch.sigmoid(
            self.actor_film_gain_raw
        )

    def _normalize_actor_film_delta(self, delta: torch.Tensor) -> torch.Tensor:
        rms = delta.pow(2).mean(dim=-1, keepdim=True)
        return delta * torch.rsqrt(rms + self.actor_film_delta_rms_eps)

    def _ensure_internal_cache_device(
        self,
        device,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        if self._k_cache is not None and self._k_cache.device != device:
            self._k_cache = self._k_cache.to(device)
            self._v_cache = self._v_cache.to(device)
            self._ref_hist_k_cache = self._ref_hist_k_cache.to(device)
            self._ref_hist_v_cache = self._ref_hist_v_cache.to(device)
            self._kv_cache_len = self._kv_cache_len.to(device)
            self._kv_cache_write_idx = self._kv_cache_write_idx.to(device)
            self._kv_cache_abs_pos = self._kv_cache_abs_pos.to(device)
        if (
            dtype is not None
            and self._k_cache is not None
            and self._k_cache.dtype != dtype
        ):
            self._k_cache = self._k_cache.to(dtype)
            self._v_cache = self._v_cache.to(dtype)
            self._ref_hist_k_cache = self._ref_hist_k_cache.to(dtype)
            self._ref_hist_v_cache = self._ref_hist_v_cache.to(dtype)

    def reset_kv_cache(self, num_envs: int, device):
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
        self._ref_hist_k_cache = torch.zeros(
            num_envs,
            self.ref_hist_n_layers,
            self.max_ctx_len,
            self.n_kv_heads,
            self.head_dim,
            device=device,
            dtype=cache_dtype,
        )
        self._ref_hist_v_cache = torch.zeros_like(self._ref_hist_k_cache)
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
        if self._k_cache is None:
            return
        if env_ids is None:
            self._k_cache.zero_()
            self._v_cache.zero_()
            self._ref_hist_k_cache.zero_()
            self._ref_hist_v_cache.zero_()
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
            return
        self._k_cache[env_ids] = 0.0
        self._v_cache[env_ids] = 0.0
        self._ref_hist_k_cache[env_ids] = 0.0
        self._ref_hist_v_cache[env_ids] = 0.0
        self._kv_cache_len[env_ids] = 0
        self._kv_cache_write_idx[env_ids] = 0
        self._kv_cache_abs_pos[env_ids] = 0
        if self._prev_last_moe_router_valid is not None:
            self._prev_last_moe_router_valid[env_ids] = False
        if self._prev_last_moe_router_p is not None:
            self._prev_last_moe_router_p[env_ids] = 0.0

    def predict_aux_from_pre_moe(
        self,
        pre_moe_hidden: torch.Tensor,
        *,
        ref_aux_hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        aux_outputs = super().predict_aux_from_pre_moe(
            pre_moe_hidden, ref_aux_hidden=ref_aux_hidden
        )
        if self.aux_ref_keybody_pos_head is not None:
            if ref_aux_hidden is None:
                raise ValueError(
                    "Missing shared-ref auxiliary hidden state for "
                    "ref_keybody_rel_pos prediction."
                )
            aux_outputs["ref_keybody_rel_pos"] = self.aux_ref_keybody_pos_head(
                ref_aux_hidden
            ).reshape(
                ref_aux_hidden.shape[0],
                ref_aux_hidden.shape[1],
                self.aux_keybody_pos_dim,
                3,
            )
        return aux_outputs

    def sequence_mu(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        return_pre_moe_hidden: bool = False,
        return_ref_aux_hidden: bool = False,
        return_router_features: bool = False,
        return_router_temporal_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        _, time, _ = x.shape
        state_x, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        state_h = self.obs_embed(state_x)

        if attn_mask is not None:
            tgt_mask = attn_mask.unsqueeze(1)
            start_idx = attn_mask.to(torch.int64).argmax(dim=-1)
            t_idx = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(int(x.shape[0]), time)
            pos = t_idx - start_idx
        else:
            tgt_mask = None
            pos = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(int(x.shape[0]), time)

        shared_ref_tokens = self._build_shared_ref_tokens(
            ref_cur_x=ref_cur_x,
            ref_fut_x=ref_fut_x,
            pos=pos,
            tgt_mask=tgt_mask,
        )
        actor_ref_ctx = self.actor_ref_pool(state_h, shared_ref_tokens)
        router_h = self._pool_router_context(shared_ref_tokens)
        cos, sin = self.get_cos_sin(state_h, pos)
        if return_hidden and return_pre_moe_hidden:
            raise ValueError(
                "return_hidden and return_pre_moe_hidden cannot both be True."
            )
        block0_h = self._forward_layers_range(
            state_h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h=router_h,
            start_layer=0,
            end_layer=1,
        )
        h = self._apply_actor_ref_film(block0_h, actor_ref_ctx)
        forward_out = self._forward_layers_range(
            h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h=router_h,
            start_layer=1,
            end_layer=len(self.layers),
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
            outputs.append(block0_h)
        if return_ref_aux_hidden:
            outputs.append(router_h)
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
        _, time, _ = x.shape
        state_x, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        state_h = self.obs_embed(state_x)

        if attn_mask is not None:
            tgt_mask = attn_mask.unsqueeze(1)
            start_idx = attn_mask.to(torch.int64).argmax(dim=-1)
            t_idx = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(int(x.shape[0]), time)
            pos = t_idx - start_idx
        else:
            tgt_mask = None
            pos = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(int(x.shape[0]), time)

        shared_ref_tokens = self._build_shared_ref_tokens(
            ref_cur_x=ref_cur_x,
            ref_fut_x=ref_fut_x,
            pos=pos,
            tgt_mask=tgt_mask,
        )
        actor_ref_ctx = self.actor_ref_pool(state_h, shared_ref_tokens)
        router_h = self._pool_router_context(shared_ref_tokens)
        cos, sin = self.get_cos_sin(state_h, pos)
        h = self._forward_layers_range(
            state_h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h=router_h,
            start_layer=0,
            end_layer=1,
        )
        h = self._apply_actor_ref_film(h, actor_ref_ctx)
        h = self._forward_layers_range(
            h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h=router_h,
            start_layer=1,
            end_layer=len(self.layers),
        )
        h = self.norm_f(h)
        return h

    def forward(
        self,
        input: torch.Tensor,
        past_key_values: torch.Tensor | None = None,
        current_pos: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if past_key_values is not None:
            return self._forward_inference_onnx(
                input, past_key_values, current_pos
            )
        if input.ndim != 2:
            raise ValueError(f"Expected [B, D], got {input.shape}")
        mu_seq = self.sequence_mu(input[:, None, :], attn_mask=None)
        return mu_seq[:, 0, :]

    def single_step_mu(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"Expected [B, D], got {x.shape}")
        state_x, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        batch = int(state_x.shape[0])
        if self._k_cache is None:
            mu_seq = self.sequence_mu(x[:, None, :], attn_mask=None)
            return mu_seq[:, 0, :]

        state_h = self.obs_embed(state_x)
        self._ensure_internal_cache_device(x.device, dtype=state_h.dtype)

        cache_len = self._kv_cache_len
        insert_pos = self._kv_cache_write_idx
        max_len = int(self.max_ctx_len)
        new_len = torch.clamp(cache_len + 1, max=max_len)

        self._kv_cache_len = new_len
        self._kv_cache_write_idx = (insert_pos + 1) % max_len

        pos = self._kv_cache_abs_pos
        self._kv_cache_abs_pos = pos + 1
        pos_ids = pos.unsqueeze(1)
        shared_ref_tokens, _, _ = self._build_shared_ref_tokens_single_step(
            ref_cur_x=ref_cur_x,
            ref_fut_x=ref_fut_x,
            pos_ids=pos_ids,
            k_cache=self._ref_hist_k_cache[:, 0],
            v_cache=self._ref_hist_v_cache[:, 0],
            new_len=new_len,
            insert_pos=insert_pos,
        )
        actor_ref_ctx = self.actor_ref_pool(state_h, shared_ref_tokens)[
            :, None, :
        ]
        router_h = self._pool_router_context(shared_ref_tokens)[:, None, :]
        cos, sin = self.get_cos_sin(state_h[:, None, :], pos_ids)

        h = state_h[:, None, :]
        for layer_idx, layer in enumerate(self.layers[:1]):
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

        h = self._apply_actor_ref_film(h, actor_ref_ctx)

        for layer_idx, layer in enumerate(self.layers[1:], start=1):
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
        return self.action_mu_head(h[:, 0, :]).reshape(batch, -1)

    def _forward_inference_onnx(
        self,
        x: torch.Tensor,
        past_key_values: torch.Tensor,
        current_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        state_x, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        state_h = self.obs_embed(state_x)
        batch = state_h.shape[0]
        max_len = past_key_values.shape[3]

        if current_pos.ndim == 0:
            current_pos = current_pos.view(1).expand(batch)

        insert_pos = current_pos % max_len
        new_len = torch.clamp(current_pos + 1, max=max_len)
        position_ids = current_pos.unsqueeze(1)
        ref_layer_past = past_key_values[0]
        shared_ref_tokens, ref_k_cache, ref_v_cache = (
            self._build_shared_ref_tokens_single_step(
                ref_cur_x=ref_cur_x,
                ref_fut_x=ref_fut_x,
                pos_ids=position_ids,
                k_cache=ref_layer_past[0],
                v_cache=ref_layer_past[1],
                new_len=new_len,
                insert_pos=insert_pos,
            )
        )
        actor_ref_ctx = self.actor_ref_pool(state_h, shared_ref_tokens)[
            :, None, :
        ]
        router_h = self._pool_router_context(shared_ref_tokens)[:, None, :]
        cos, sin = self.get_cos_sin(state_h[:, None, :], position_ids)

        present_key_values_list = [
            torch.stack([ref_k_cache, ref_v_cache], dim=0)
        ]
        routing_debug_outputs: list[torch.Tensor] = []
        export_routing_debug = torch.onnx.is_in_onnx_export()

        h = state_h[:, None, :]
        for i, layer in enumerate(self.layers[:1]):
            layer_past = past_key_values[self.ref_hist_n_layers + i]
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

        h = self._apply_actor_ref_film(h, actor_ref_ctx)

        for i, layer in enumerate(self.layers[1:], start=1):
            layer_past = past_key_values[self.ref_hist_n_layers + i]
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


class ReferenceRoutedGroupedMoETransformerPolicyV3(
    ReferenceRoutedGroupedMoETransformerPolicyV2
):
    supports_explicit_ref_aux_hidden = True

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        module_config_dict: dict,
    ):
        module_config = dict(module_config_dict)
        if bool(module_config.get("use_future_cross_attn", False)):
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 does not "
                "support use_future_cross_attn=True."
            )
        state_obs_input_dim = module_config.get("state_obs_input_dim", None)
        ref_cur_token_dim = module_config.get("ref_cur_token_dim", None)
        ref_fut_token_dim = module_config.get("ref_fut_token_dim", None)
        ref_fut_seq_len = module_config.get("ref_fut_seq_len", None)
        state_feature_indices = module_config.get(
            "state_feature_indices", None
        )
        ref_cur_feature_indices = module_config.get(
            "ref_cur_feature_indices", None
        )
        ref_fut_slices = module_config.get("ref_fut_slices", None)
        if state_obs_input_dim is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 requires "
                "state_obs_input_dim."
            )
        if ref_cur_token_dim is None or ref_fut_token_dim is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 requires "
                "ref_cur_token_dim and ref_fut_token_dim."
            )
        if ref_fut_seq_len is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 requires "
                "ref_fut_seq_len."
            )
        if state_feature_indices is None or ref_cur_feature_indices is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 requires "
                "state_feature_indices and ref_cur_feature_indices."
            )
        if ref_fut_slices is None:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 requires "
                "ref_fut_slices."
            )

        self.full_obs_input_dim = int(input_dim)
        self.state_obs_input_dim = int(state_obs_input_dim)
        self.ref_cur_token_dim = int(ref_cur_token_dim)
        self.ref_fut_token_dim = int(ref_fut_token_dim)
        self.ref_fut_seq_len = int(ref_fut_seq_len)
        self.state_feature_indices = tuple(
            int(idx) for idx in state_feature_indices
        )
        self.ref_cur_feature_indices = tuple(
            int(idx) for idx in ref_cur_feature_indices
        )
        self.ref_fut_slices = tuple(
            (int(start), int(end), int(dim))
            for start, end, dim in ref_fut_slices
        )
        if self.state_obs_input_dim <= 0:
            raise ValueError(
                "state_obs_input_dim must be positive, got "
                f"{self.state_obs_input_dim}."
            )
        if self.ref_cur_token_dim <= 0 or self.ref_fut_token_dim <= 0:
            raise ValueError(
                "ref token dims must be positive, got "
                f"{self.ref_cur_token_dim} and {self.ref_fut_token_dim}."
            )
        if self.ref_cur_token_dim != self.ref_fut_token_dim:
            raise ValueError(
                "current/future ref token dims must match, got "
                f"{self.ref_cur_token_dim} and {self.ref_fut_token_dim}."
            )
        if self.ref_fut_seq_len <= 0:
            raise ValueError(
                f"ref_fut_seq_len must be positive, got {self.ref_fut_seq_len}."
            )
        if len(self.state_feature_indices) != self.state_obs_input_dim:
            raise ValueError(
                "state_obs_input_dim must match len(state_feature_indices): "
                f"{self.state_obs_input_dim} vs {len(self.state_feature_indices)}."
            )
        if len(self.ref_cur_feature_indices) != self.ref_cur_token_dim:
            raise ValueError(
                "ref_cur_token_dim must match len(ref_cur_feature_indices): "
                f"{self.ref_cur_token_dim} vs {len(self.ref_cur_feature_indices)}."
            )
        fut_flat_dim = 0
        for start, end, dim in self.ref_fut_slices:
            if end <= start or dim <= 0:
                raise ValueError(
                    f"Invalid ref_fut_slices entry {(start, end, dim)}."
                )
            if (end - start) != self.ref_fut_seq_len * dim:
                raise ValueError(
                    "Future ref slice span must equal ref_fut_seq_len * dim, got "
                    f"{(start, end, dim)} with ref_fut_seq_len={self.ref_fut_seq_len}."
                )
            fut_flat_dim += end - start
        expected_full_input_dim = (
            self.state_obs_input_dim + self.ref_cur_token_dim + fut_flat_dim
        )
        if self.full_obs_input_dim != expected_full_input_dim:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 expected full "
                f"input dim {expected_full_input_dim}, got {self.full_obs_input_dim}."
            )

        self.ref_hist_n_layers = int(module_config.get("ref_hist_n_layers", 1))
        if self.ref_hist_n_layers != 1:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 currently supports "
                "exactly one ref history attention layer."
            )

        layer_proj_hidden_default = int(
            module_config.get(
                "router_layer_proj_hidden_dim",
                module_config.get("d_model", 256),
            )
        )
        self.ref_motion_input_dim = int(
            self.ref_cur_token_dim
            + self.ref_fut_seq_len * self.ref_fut_token_dim
        )
        self.router_layer_proj_hidden_dim = int(layer_proj_hidden_default)
        if self.router_layer_proj_hidden_dim <= 0:
            raise ValueError(
                "router_layer_proj_hidden_dim must be positive, got "
                f"{self.router_layer_proj_hidden_dim}."
            )

        GroupedMoETransformerPolicy.__init__(
            self,
            input_dim=input_dim,
            output_dim=output_dim,
            module_config_dict=module_config,
        )
        self.onnx_kv_layers = int(self.ref_hist_n_layers + self.n_layers)
        self.register_buffer(
            "_state_feature_indices",
            torch.tensor(self.state_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_ref_cur_feature_indices",
            torch.tensor(self.ref_cur_feature_indices, dtype=torch.long),
            persistent=False,
        )

        self.ref_frame_embed = nn.Sequential(
            nn.Linear(self.ref_motion_input_dim, self.obs_embed_mlp_hidden),
            nn.SiLU(),
            nn.Linear(self.obs_embed_mlp_hidden, self.d_model),
        )
        self.ref_hist_norm = RMSNorm(self.d_model)
        self.ref_hist_attn = ModernAttention(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            use_qk_norm=self.use_qk_norm,
            use_gated_attn=self.use_gated_attn,
            gated_attn_type=self.gated_attn_type,
            attn_dropout=self.attn_dropout,
        )
        self.ref_hist_out_norm = RMSNorm(self.d_model)

        self._moe_layer_indices = tuple(
            i
            for i, layer in enumerate(self.layers)
            if isinstance(layer, GroupedMoEBlock)
        )
        self.router_layer_projections = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(self.d_model),
                    nn.Linear(self.d_model, self.router_layer_proj_hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.router_layer_proj_hidden_dim, self.d_model),
                )
                for _ in self._moe_layer_indices
            ]
        )

        self._ref_hist_k_cache: torch.Tensor | None = None
        self._ref_hist_v_cache: torch.Tensor | None = None
        self._apply_freeze_router_state()

    def _apply_freeze_router_state(self) -> None:
        GroupedMoETransformerPolicy._apply_freeze_router_state(self)
        requires_grad = not self.freeze_router
        self.ref_frame_embed.requires_grad_(requires_grad)
        self.ref_hist_norm.requires_grad_(requires_grad)
        self.ref_hist_attn.requires_grad_(requires_grad)
        self.ref_hist_out_norm.requires_grad_(requires_grad)
        self.router_layer_projections.requires_grad_(requires_grad)

    def _build_router_ref_motion(
        self,
        ref_cur_x: torch.Tensor,
        ref_fut_x: torch.Tensor,
    ) -> torch.Tensor:
        if ref_cur_x.ndim not in (2, 3):
            raise ValueError(
                f"Expected ref_cur_x with ndim 2 or 3, got {ref_cur_x.ndim}."
            )
        if ref_fut_x.ndim != ref_cur_x.ndim + 1:
            raise ValueError(
                "Expected ref_fut_x to add one future-seq axis relative to "
                f"ref_cur_x, got cur={tuple(ref_cur_x.shape)}, "
                f"fut={tuple(ref_fut_x.shape)}."
            )
        ref_fut_flat = torch.flatten(ref_fut_x, start_dim=-2)
        return torch.cat([ref_cur_x, ref_fut_flat], dim=-1)

    def _build_shared_router_summary(
        self,
        ref_hist_h: torch.Tensor,
    ) -> torch.Tensor:
        with self._router_no_grad_context():
            return ref_hist_h

    def _build_router_h_per_layer(
        self,
        shared_router_summary: torch.Tensor,
    ) -> list[torch.Tensor | None]:
        with self._router_no_grad_context():
            router_h_per_layer: list[torch.Tensor | None] = [
                None for _ in self.layers
            ]
            for proj, layer_idx in zip(
                self.router_layer_projections, self._moe_layer_indices
            ):
                router_h_per_layer[layer_idx] = proj(shared_router_summary)
            return router_h_per_layer

    def _build_ref_hist_hidden(
        self,
        ref_motion_x: torch.Tensor,
        pos: torch.Tensor,
        tgt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        with self._router_no_grad_context():
            ref_motion_h = self.ref_frame_embed(ref_motion_x)
            ref_hist_attn = self.ref_hist_attn(
                self.ref_hist_norm(ref_motion_h),
                *self.get_cos_sin(ref_motion_h, pos),
                mask=tgt_mask,
            )
            return self.ref_hist_out_norm(ref_motion_h + ref_hist_attn)

    def _build_ref_hist_hidden_single_step(
        self,
        ref_motion_x: torch.Tensor,
        pos_ids: torch.Tensor,
        *,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        new_len: torch.Tensor,
        insert_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._router_no_grad_context():
            ref_motion_h = self.ref_frame_embed(ref_motion_x)[:, None, :]
            ref_cos, ref_sin = self.get_cos_sin(ref_motion_h, pos_ids)
            ref_hist_attn, ref_k_cache, ref_v_cache = (
                self.ref_hist_attn.forward_single_token(
                    self.ref_hist_norm(ref_motion_h),
                    ref_cos,
                    ref_sin,
                    k_cache,
                    v_cache,
                    new_len,
                    insert_pos,
                )
            )
            ref_hist_h = self.ref_hist_out_norm(ref_motion_h + ref_hist_attn)
        return ref_hist_h, ref_k_cache, ref_v_cache

    def predict_aux_from_pre_moe(
        self,
        pre_moe_hidden: torch.Tensor,
        *,
        ref_aux_hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return GroupedMoETransformerPolicy.predict_aux_from_pre_moe(
            self,
            pre_moe_hidden,
            ref_aux_hidden=ref_aux_hidden,
        )

    def sequence_mu(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        return_pre_moe_hidden: bool = False,
        return_ref_aux_hidden: bool = False,
        return_router_features: bool = False,
        return_router_temporal_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        batch, time, _ = x.shape
        h = self.obs_embed(x)
        _, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        ref_motion_x = self._build_router_ref_motion(ref_cur_x, ref_fut_x)

        if attn_mask is not None:
            tgt_mask = attn_mask.unsqueeze(1)
            start_idx = attn_mask.to(torch.int64).argmax(dim=-1)
            t_idx = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(batch, time)
            pos = t_idx - start_idx
        else:
            tgt_mask = None
            pos = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(batch, time)

        ref_hist_h = self._build_ref_hist_hidden(
            ref_motion_x=ref_motion_x,
            pos=pos,
            tgt_mask=tgt_mask,
        )
        shared_router_summary = self._build_shared_router_summary(ref_hist_h)
        router_h_per_layer = self._build_router_h_per_layer(
            shared_router_summary
        )
        cos, sin = self.get_cos_sin(h, pos)
        if return_hidden and return_pre_moe_hidden:
            raise ValueError(
                "return_hidden and return_pre_moe_hidden cannot both be True."
            )
        forward_out = self._forward_layers(
            h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h_per_layer=router_h_per_layer,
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
        if return_ref_aux_hidden:
            outputs.append(shared_router_summary)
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
        batch, time, _ = x.shape
        h = self.obs_embed(x)
        _, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        ref_motion_x = self._build_router_ref_motion(ref_cur_x, ref_fut_x)

        if attn_mask is not None:
            tgt_mask = attn_mask.unsqueeze(1)
            start_idx = attn_mask.to(torch.int64).argmax(dim=-1)
            t_idx = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(batch, time)
            pos = t_idx - start_idx
        else:
            tgt_mask = None
            pos = torch.arange(time, device=x.device, dtype=torch.long)[
                None, :
            ].expand(batch, time)

        ref_hist_h = self._build_ref_hist_hidden(
            ref_motion_x=ref_motion_x,
            pos=pos,
            tgt_mask=tgt_mask,
        )
        shared_router_summary = self._build_shared_router_summary(ref_hist_h)
        router_h_per_layer = self._build_router_h_per_layer(
            shared_router_summary
        )
        cos, sin = self.get_cos_sin(h, pos)
        h = self._forward_layers(
            h,
            cos=cos,
            sin=sin,
            mask=tgt_mask,
            router_h_per_layer=router_h_per_layer,
        )
        h = self.norm_f(h)
        return h

    def forward(
        self,
        input: torch.Tensor,
        past_key_values: torch.Tensor | None = None,
        current_pos: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if past_key_values is not None:
            return self._forward_inference_onnx(
                input, past_key_values, current_pos
            )
        if input.ndim != 2:
            raise ValueError(f"Expected [B, D], got {input.shape}")
        mu_seq = self.sequence_mu(input[:, None, :], attn_mask=None)
        return mu_seq[:, 0, :]

    def single_step_mu(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"Expected [B, D], got {x.shape}")
        _, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        ref_motion_x = self._build_router_ref_motion(ref_cur_x, ref_fut_x)
        batch = int(x.shape[0])
        if self._k_cache is None:
            mu_seq = self.sequence_mu(x[:, None, :], attn_mask=None)
            return mu_seq[:, 0, :]

        h = self.obs_embed(x)[:, None, :]
        self._ensure_internal_cache_device(x.device, dtype=h.dtype)

        cache_len = self._kv_cache_len
        insert_pos = self._kv_cache_write_idx
        max_len = int(self.max_ctx_len)
        new_len = torch.clamp(cache_len + 1, max=max_len)

        self._kv_cache_len = new_len
        self._kv_cache_write_idx = (insert_pos + 1) % max_len

        pos = self._kv_cache_abs_pos
        self._kv_cache_abs_pos = pos + 1
        pos_ids = pos.unsqueeze(1)

        ref_hist_h, _, _ = self._build_ref_hist_hidden_single_step(
            ref_motion_x=ref_motion_x,
            pos_ids=pos_ids,
            k_cache=self._ref_hist_k_cache[:, 0],
            v_cache=self._ref_hist_v_cache[:, 0],
            new_len=new_len,
            insert_pos=insert_pos,
        )
        shared_router_summary = self._build_shared_router_summary(ref_hist_h)
        router_h_per_layer = self._build_router_h_per_layer(
            shared_router_summary
        )
        cos, sin = self.get_cos_sin(h, pos_ids)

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
            h2 = layer.norm2(h)
            if isinstance(layer, GroupedMoEBlock):
                ffn = layer.compute_moe_ffn(
                    h2, router_x=router_h_per_layer[layer_idx]
                )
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
        return self.action_mu_head(h[:, 0, :]).reshape(batch, -1)

    def _forward_inference_onnx(
        self,
        x: torch.Tensor,
        past_key_values: torch.Tensor,
        current_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        _, ref_cur_x, ref_fut_x = self._split_actor_ref_inputs(x)
        ref_motion_x = self._build_router_ref_motion(ref_cur_x, ref_fut_x)
        h = self.obs_embed(x)[:, None, :]
        batch = h.shape[0]
        max_len = past_key_values.shape[3]

        if current_pos.ndim == 0:
            current_pos = current_pos.view(1).expand(batch)

        insert_pos = current_pos % max_len
        new_len = torch.clamp(current_pos + 1, max=max_len)
        position_ids = current_pos.unsqueeze(1)

        ref_layer_past = past_key_values[0]
        ref_hist_h, ref_k_cache, ref_v_cache = (
            self._build_ref_hist_hidden_single_step(
                ref_motion_x=ref_motion_x,
                pos_ids=position_ids,
                k_cache=ref_layer_past[0],
                v_cache=ref_layer_past[1],
                new_len=new_len,
                insert_pos=insert_pos,
            )
        )
        shared_router_summary = self._build_shared_router_summary(ref_hist_h)
        router_h_per_layer = self._build_router_h_per_layer(
            shared_router_summary
        )
        cos, sin = self.get_cos_sin(h, position_ids)

        present_key_values_list = [
            torch.stack([ref_k_cache, ref_v_cache], dim=0)
        ]
        routing_debug_outputs: list[torch.Tensor] = []
        export_routing_debug = torch.onnx.is_in_onnx_export()

        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[self.ref_hist_n_layers + i]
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

            h_norm2 = layer.norm2(h)
            if isinstance(layer, GroupedMoEBlock):
                if export_routing_debug:
                    ffn_out, topk_idx, router_logits = layer.compute_moe_ffn(
                        h_norm2,
                        router_x=router_h_per_layer[i],
                        return_routing_debug=True,
                    )
                    routing_debug_outputs.extend([topk_idx, router_logits])
                else:
                    ffn_out = layer.compute_moe_ffn(
                        h_norm2, router_x=router_h_per_layer[i]
                    )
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
