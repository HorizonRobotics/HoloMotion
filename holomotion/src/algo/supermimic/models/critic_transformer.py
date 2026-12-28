"""Current privileged-state and reference-goal tokens predict one value."""

import torch
from torch import nn

from holomotion.src.models.layers.moe_layers import ModernTransformerBlock
from holomotion.src.models.layers.normalization import RMSNorm
from holomotion.src.algo.supermimic.models.networks import RunningNorm, run_mlp


class DenseTransformerCritic(nn.Module):
    """One dense actor-style block without adding history or changing targets."""

    def __init__(self, state_dim, goal_dim):
        super().__init__()
        self.feature_dims = (state_dim, goal_dim)
        self.norm = RunningNorm(state_dim + goal_dim)
        self.d_model, self.n_heads, self.n_kv_heads = 512, 8, 4
        self.embed_hidden = 512
        self.embeddings = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, self.embed_hidden),
                nn.SiLU(),
                nn.Linear(self.embed_hidden, self.d_model),
            )
            for width in self.feature_dims
        )
        self.token_types = nn.Parameter(torch.zeros(2, self.d_model))
        self.block = ModernTransformerBlock(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            ff_mult=0.5,
            use_qk_norm=True,
            use_gated_attn=True,
            attn_dropout=0.0,
            mlp_dropout=0.0,
        )
        self.final_norm = RMSNorm(self.d_model)
        self.head = nn.Linear(self.d_model, 1)
        head_dim = self.d_model // self.n_heads
        freq = 1.0 / (
            10000 ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        positions = torch.outer(torch.arange(2).float(), freq)
        positions = torch.cat((positions, positions), -1)[None]
        self.register_buffer("cos", positions.cos(), persistent=False)
        self.register_buffer("sin", positions.sin(), persistent=False)
        self.register_buffer(
            "attention_mask",
            torch.ones(2, 2, dtype=torch.bool),
            persistent=False,
        )

    def _value(self, x):
        leading = x.shape[:-1]
        features = x.reshape(-1, sum(self.feature_dims)).split(
            self.feature_dims, -1
        )
        tokens = torch.stack(
            [embed(v) for embed, v in zip(self.embeddings, features)], 1
        )
        tokens = self.block(
            tokens + self.token_types,
            self.cos,
            self.sin,
            mask=self.attention_mask,
        )
        return self.head(self.final_norm(tokens[:, 0])).reshape(*leading, 1)

    def forward(self, x):
        return run_mlp(self._value, self.norm(x)).squeeze(-1)
