"""Value network for differentiable motion tracking."""

import math
import torch
from torch import nn


class TrackingCritic(nn.Module):
    def __init__(
        self,
        feature_dim=1939,
        hidden_dims=(256, 256),
        *,
        input_normalization="none",
        minimum_scale=1e-3,
        hidden_layer_norm=False,
    ):
        super().__init__()
        if type(hidden_layer_norm) is not bool:
            raise ValueError("hidden_layer_norm must be boolean")
        self.hidden_layer_norm = hidden_layer_norm
        self.input_normalization = input_normalization
        self.minimum_scale = float(minimum_scale)
        if (
            input_normalization not in ("none", "replay_frozen")
            or not math.isfinite(self.minimum_scale)
            or self.minimum_scale <= 0
        ):
            raise ValueError("Invalid Critic normalization configuration")
        self.register_buffer("input_mean", torch.zeros(feature_dim))
        self.register_buffer("input_scale", torch.ones(feature_dim))
        self.register_buffer(
            "normalizer_count", torch.zeros((), dtype=torch.float64)
        )
        layers = []
        for width in hidden_dims:
            layers.extend((nn.Linear(feature_dim, width), nn.SiLU()))
            if self.hidden_layer_norm:
                # SHAC-style order: retain this Critic's SiLU, then normalize.
                layers.append(nn.LayerNorm(width))
            feature_dim = width
        layers.append(nn.Linear(feature_dim, 1))
        self.network = nn.Sequential(*layers)
        # Bootstrap begins at zero while still permitting early critic learning.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def normalization_spec(self):
        return dict(
            schema="critic_input_normalization_v1",
            mode=self.input_normalization,
            feature_dim=int(self.input_mean.numel()),
            minimum_scale=self.minimum_scale,
            constant_variance_threshold=1e-12,
            constant_scale=1.0,
            count=float(self.normalizer_count),
            frozen=True,
            feature_clipping=False,
            value_clipping=False,
        )

    def forward(self, features):
        if self.input_normalization == "replay_frozen":
            if not bool(self.normalizer_count > 0):
                raise ValueError(
                    "Critic replay_frozen statistics have not been fitted"
                )
            features = (features - self.input_mean) / self.input_scale
        return self.network(features).squeeze(-1)
