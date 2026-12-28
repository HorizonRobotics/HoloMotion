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
import torch.nn as nn
import torch
from holomotion.src.models.layers.normalization import RMSNorm

class SingleQueryAttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.scale = float(self.d_model) ** -0.5
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        if query.ndim == 2:
            if tokens.ndim != 3:
                raise ValueError(
                    "SingleQueryAttentionPool expected [B, N, D] tokens for "
                    f"2D query, got {tuple(tokens.shape)}."
                )
            q = self.q_proj(query).unsqueeze(-2)
            k = self.k_proj(tokens)
            v = self.v_proj(tokens)
            attn = torch.softmax(
                (q * k).sum(dim=-1, keepdim=True) * self.scale,
                dim=-2,
            )
            return self.out_proj((attn * v).sum(dim=-2))
        if query.ndim == 3:
            if tokens.ndim != 4:
                raise ValueError(
                    "SingleQueryAttentionPool expected [B, T, N, D] tokens for "
                    f"3D query, got {tuple(tokens.shape)}."
                )
            q = self.q_proj(query).unsqueeze(-2)
            k = self.k_proj(tokens)
            v = self.v_proj(tokens)
            attn = torch.softmax(
                (q * k).sum(dim=-1, keepdim=True) * self.scale,
                dim=-2,
            )
            return self.out_proj((attn * v).sum(dim=-2))
        raise ValueError(
            f"SingleQueryAttentionPool query must be 2D or 3D, got {query.ndim}."
        )


class ModernAttention(nn.Module):
    """Modern attention with GQA, QK-Norm, RealRoPE, Flash Attention, and Gated Attention.

    Features:
        - GQA: Grouped Query Attention (n_kv_heads < n_heads).
        - QK-Norm: RMSNorm on queries and keys for stability.
        - RealRoPE: Real-valued Rotary Positional Embeddings.
        - Flash Attention: via F.scaled_dot_product_attention.
        - Gated Attention: Headwise or element-wise sigmoid gating (Qwen3-style).
        - Fused Projections: Q separate, KV fused for efficiency.

    Reference: https://github.com/qiuzh20/gated_attention
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
        use_gated_attn: bool = True,
        gated_attn_type: str = "headwise",
        attn_dropout: float = 0.0,
    ):
        """Initialize ModernAttention.

        Args:
            d_model: Model dimension.
            n_heads: Number of query heads.
            n_kv_heads: Number of key/value heads (for GQA). Defaults to n_heads.
            use_qk_norm: Apply RMSNorm to Q and K.
            use_gated_attn: Enable gated attention.
            gated_attn_type: "headwise" (Qwen3-style, one gate per head) or
                             "elementwise" (one gate per element).
            attn_dropout: Dropout probability for attention.
        """
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        self.head_dim = d_model // n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.use_qk_norm = use_qk_norm
        self.use_gated_attn = use_gated_attn
        self.gated_attn_type = gated_attn_type
        self.attn_dropout = attn_dropout

        # Fused projections: Q separate, KV fused (for GQA efficiency)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.kv_proj = nn.Linear(
            d_model, 2 * self.n_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        if self.use_gated_attn:
            if self.gated_attn_type == "headwise":
                # Qwen3-style: one gate scalar per head [B, T, n_heads]
                self.gate_proj = nn.Linear(d_model, n_heads, bias=False)
            else:
                # Element-wise: gate each element [B, T, d_model]
                self.gate_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,  # [B, T, D]
        sin: torch.Tensor,  # [B, T, D]
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [B, T, d_model].
            cos: RoPE cosine frequencies [B, T, head_dim].
            sin: RoPE sine frequencies [B, T, head_dim].
            mask: Attention mask [T, T] or [B, T, T], True = allowed (can attend).

        Returns:
            out: Output tensor [B, T, d_model].
        """
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        kv = self.kv_proj(x).view(B, T, 2, self.n_kv_heads, self.head_dim)
        k, v = kv[:, :, 0], kv[:, :, 1]  # each [B, T, n_kv_heads, head_dim]

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Transpose for SDPA: [B, n_heads, T, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Flash Attention via SDPA (handles GQA internally)
        dropout_p = self.attn_dropout if self.training else 0.0
        is_exporting = torch.onnx.is_in_onnx_export()

        if is_exporting:
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)
            enable_gqa = False
        else:
            enable_gqa = True
        attn_out = export_safe_scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=dropout_p,
            is_causal=(mask is None),
            enable_gqa=enable_gqa,
        )

        # attn_out: [B, n_heads, T, head_dim]

        # Gated Attention (Qwen3-style)
        if self.use_gated_attn:
            if self.gated_attn_type == "headwise":
                # Headwise gating: [B, T, n_heads] -> [B, n_heads, T, 1]
                g = torch.sigmoid(self.gate_proj(x))  # [B, T, n_heads]
                g = g.transpose(1, 2)[..., None]  # [B, n_heads, T, 1]
                attn_out = attn_out * g
            else:
                # Element-wise gating: apply after reshaping
                attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
                g = torch.sigmoid(self.gate_proj(x))  # [B, T, d_model]
                attn_out = attn_out * g
                return self.o_proj(attn_out)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(attn_out)

    def forward_single_token(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        new_len: torch.Tensor,
        insert_pos: torch.Tensor,
        *,
        functional_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward for single token with per-environment KV cache update.

        Args:
            x: Input tensor [B, 1, d_model].
            cos: RoPE cosine frequencies [B, 1, head_dim].
            sin: RoPE sine frequencies [B, 1, head_dim].
            k_cache: K cache for this layer [B, max_ctx_len, n_kv_heads, head_dim].
            v_cache: V cache for this layer [B, max_ctx_len, n_kv_heads, head_dim].
            new_len: New valid cache length per env AFTER inserting this token [B].
            insert_pos: Insert position per env [B].

        Returns:
            attn_out: [B, 1, d_model]
            k_cache: Updated K cache
            v_cache: Updated V cache
        """
        B = x.shape[0]
        q = self.q_proj(x).view(B, 1, self.n_heads, self.head_dim)
        kv = self.kv_proj(x).view(B, 1, 2, self.n_kv_heads, self.head_dim)
        k_new, v_new = kv[:, :, 0], kv[:, :, 1]  # [B, 1, n_kv_heads, head_dim]

        if self.use_qk_norm:
            q = self.q_norm(q)
            k_new = self.k_norm(k_new)

        # Apply RoPE with per-environment position
        q = q.transpose(1, 2)
        k_new = k_new.transpose(1, 2)
        q, k_new = apply_rotary_pos_emb(q, k_new, cos, sin)

        q = q.transpose(1, 2)
        k_new = k_new.transpose(1, 2)

        # Scatter K, V into cache at per-env insert positions
        # insert_pos: [B] -> [B, 1, 1, 1] for scatter
        idx = (
            insert_pos.view(B, 1, 1, 1)
            .expand(B, 1, self.n_kv_heads, self.head_dim)
            .to(torch.int64)
        )
        if functional_cache or torch.onnx.is_in_onnx_export():
            # Keep earlier recurrent states immutable during model rollouts.
            k_cache = k_cache.scatter(1, idx, k_new.to(k_cache.dtype))
            v_cache = v_cache.scatter(1, idx, v_new.to(v_cache.dtype))
        else:
            # === Rollout mode: in-place update ===
            k_cache.scatter_(1, idx, k_new.to(k_cache.dtype))
            v_cache.scatter_(1, idx, v_new.to(v_cache.dtype))

        # Compute attention over cached keys/values
        # Mask out positions >= new_len (after insert)
        max_len = k_cache.shape[1]
        new_len = new_len.clamp(max=max_len)  # [B]
        # Build per-env mask: [B, max_len] where True = valid (can attend)
        pos_idx = torch.arange(max_len, device=x.device, dtype=torch.int64)
        valid_mask = pos_idx[None, :] < new_len[:, None]  # [B, max_len]
        # For SDPA bool mask: True = allowed (can attend)
        attn_mask = valid_mask[:, None, None, :]  # [B, 1, 1, max_len]

        # GQA: Use native SDPA broadcasting (no repeat_interleave)
        k_attn = k_cache.to(q.dtype)
        v_attn = v_cache.to(q.dtype)

        # Transpose for SDPA: [B, n_heads, T, head_dim]
        q_t = q.transpose(1, 2)  # [B, n_heads, 1, head_dim]
        k_t = k_attn.transpose(1, 2)  # [B, n_kv_heads, max_len, head_dim]
        v_t = v_attn.transpose(1, 2)

        dropout_p = self.attn_dropout if self.training else 0.0
        is_exporting = torch.onnx.is_in_onnx_export()

        if is_exporting:
            k_t = repeat_kv(k_t, self.n_rep)
            v_t = repeat_kv(v_t, self.n_rep)
            enable_gqa = False
        else:
            enable_gqa = True
        attn_out = export_safe_scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
            enable_gqa=enable_gqa,
        )
        # attn_out: [B, n_heads, 1, head_dim]

        # Gated Attention
        if self.use_gated_attn:
            if self.gated_attn_type == "headwise":
                g = torch.sigmoid(self.gate_proj(x))  # [B, 1, n_heads]
                g = g.transpose(1, 2)[..., None]  # [B, n_heads, 1, 1]
                attn_out = attn_out * g
            else:
                attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, -1)
                g = torch.sigmoid(self.gate_proj(x))
                attn_out = attn_out * g
                return self.o_proj(attn_out), k_cache, v_cache

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, -1)
        return self.o_proj(attn_out), k_cache, v_cache


class ModernCrossAttention(nn.Module):
    """Cross-attention with GQA/QK-norm and optional gated attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        use_qk_norm: bool = True,
        use_gated_attn: bool = True,
        gated_attn_type: str = "headwise",
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = (
            int(n_kv_heads) if n_kv_heads is not None else int(n_heads)
        )
        self.head_dim = self.d_model // self.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.use_gated_attn = bool(use_gated_attn)
        self.gated_attn_type = str(gated_attn_type)
        self.attn_dropout = float(attn_dropout)

        self.q_proj = nn.Linear(
            self.d_model, self.n_heads * self.head_dim, bias=False
        )
        self.kv_proj = nn.Linear(
            self.d_model, 2 * self.n_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, self.d_model, bias=False
        )

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        if self.use_gated_attn:
            if self.gated_attn_type == "headwise":
                self.gate_proj = nn.Linear(
                    self.d_model, self.n_heads, bias=False
                )
            else:
                self.gate_proj = nn.Linear(
                    self.d_model, self.d_model, bias=False
                )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"x must be [B, T, D], got {tuple(x.shape)}")
        if memory.ndim != 3:
            raise ValueError(
                f"memory must be [B, N, D], got {tuple(memory.shape)}"
            )
        b, t, _ = x.shape
        bm, n, _ = memory.shape
        if bm != b:
            raise ValueError(
                f"batch mismatch between x and memory: {b} vs {bm}"
            )

        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim)
        kv = self.kv_proj(memory).view(b, n, 2, self.n_kv_heads, self.head_dim)
        k, v = kv[:, :, 0], kv[:, :, 1]

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dropout_p = self.attn_dropout if self.training else 0.0
        is_exporting = torch.onnx.is_in_onnx_export()
        if is_exporting:
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)
            enable_gqa = False
        else:
            enable_gqa = True
        attn_out = export_safe_scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=dropout_p,
            is_causal=False,
            enable_gqa=enable_gqa,
        )

        if self.use_gated_attn:
            if self.gated_attn_type == "headwise":
                g = torch.sigmoid(self.gate_proj(x))
                g = g.transpose(1, 2)[..., None]
                attn_out = attn_out * g
            else:
                attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, -1)
                g = torch.sigmoid(self.gate_proj(x))
                attn_out = attn_out * g
                return self.o_proj(attn_out)

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(attn_out)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Standard LLaMA GQA replication logic, optimized for ONNX export.
    Equivalent to torch.repeat_interleave(x, dim=1, repeats=n_rep).

    Input shape:  (batch, num_key_value_heads, seqlen, head_dim)
    Output shape: (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states

    # 1. Unsqueeze: [batch, n_kv, 1, seq, dim]
    # 2. Expand:    [batch, n_kv, n_rep, seq, dim]
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )

    # 3. Reshape:   [batch, n_kv * n_rep, seq, dim] -> [batch, n_head, seq, dim]
    return hidden_states.reshape(
        batch, num_key_value_heads * n_rep, slen, head_dim
    )


def export_safe_scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    dropout_p: float,
    is_causal: bool,
    enable_gqa: bool = False,
) -> torch.Tensor:
    if (
        not torch.onnx.is_in_onnx_export()
        or attn_mask is None
        or attn_mask.dtype != torch.bool
    ):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )

    # Use additive float bias during ONNX export so the legacy exporter
    # does not emit the bool-mask SDPA cleanup path with IsNaN.
    mask_bias = torch.zeros_like(attn_mask, dtype=q.dtype)
    mask_bias = mask_bias.masked_fill(~attn_mask, torch.finfo(q.dtype).min)
    attention = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask_bias,
        dropout_p=dropout_p,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )
    valid_rows = attn_mask.any(dim=-1, keepdim=True)
    return torch.where(valid_rows, attention, torch.zeros_like(attention))


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    orig_dtype = q.dtype

    # Compute in float32 for numerical stability
    q_fp32 = q.to(torch.float32)
    k_fp32 = k.to(torch.float32)
    cos_fp32 = cos.to(torch.float32)
    sin_fp32 = sin.to(torch.float32)

    q_embed = (q_fp32 * cos_fp32) + (rotate_half(q_fp32) * sin_fp32)
    k_embed = (k_fp32 * cos_fp32) + (rotate_half(k_fp32) * sin_fp32)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)
