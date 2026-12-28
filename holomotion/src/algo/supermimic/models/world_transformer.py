"""Dense attention over current state, action and dynamics context tokens.

This is a Markov dynamics architecture, not a temporal-history model. It
preserves WorldModel's normalized increments, integration and training loss.
"""

import torch
from torch import nn

from holomotion.src.env.reference_tracking.mdp import INV_DIM, NUM_J, XI_DIM
from holomotion.src.models.layers.moe_layers import ModernTransformerBlock
from holomotion.src.models.layers.normalization import RMSNorm

from holomotion.src.algo.supermimic.models.networks import WM_OUT, RunningNorm, WorldModel


class DenseDynamicsNetwork(nn.Module):
    """One actor-style dense block with three meaningful feature tokens."""

    def __init__(self):
        super().__init__()
        self.feature_dims = (INV_DIM, NUM_J, XI_DIM)
        self.d_model, self.n_heads, self.n_kv_heads = 512, 8, 4
        self.embed_hidden = 1536
        self.embeddings = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, self.embed_hidden),
                nn.SiLU(),
                nn.Linear(self.embed_hidden, self.d_model),
            )
            for width in self.feature_dims
        )
        self.token_types = nn.Parameter(torch.zeros(3, self.d_model))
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
        self.norm = RMSNorm(self.d_model)
        self.head = nn.Linear(self.d_model, WM_OUT)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        head_dim = self.d_model // self.n_heads
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        freqs = torch.outer(torch.arange(3).float(), inv_freq)
        positions = torch.cat((freqs, freqs), dim=-1).unsqueeze(0)
        self.register_buffer("cos", positions.cos(), persistent=False)
        self.register_buffer("sin", positions.sin(), persistent=False)
        # All three tokens describe the same instant. An absent mask would
        # select the block's causal default and hide actions from token zero.
        self.register_buffer(
            "attention_mask",
            torch.ones(3, 3, dtype=torch.bool),
            persistent=False,
        )

    def forward(self, inputs):
        leading = inputs.shape[:-1]
        features = inputs.reshape(-1, sum(self.feature_dims)).split(
            self.feature_dims, dim=-1
        )
        tokens = torch.stack(
            [embed(value) for embed, value in zip(self.embeddings, features)],
            dim=1,
        )
        tokens = tokens + self.token_types
        tokens = self.block(
            tokens, self.cos, self.sin, mask=self.attention_mask
        )
        return self.head(self.norm(tokens[:, 0])).reshape(*leading, WM_OUT)


class DenseTransformerWorldModel(WorldModel):
    """Drop-in single-step dynamics with the original FP32 state integration."""

    def __init__(self):
        nn.Module.__init__(self)
        self.in_dim = INV_DIM + NUM_J + XI_DIM
        self.net = DenseDynamicsNetwork()
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)
