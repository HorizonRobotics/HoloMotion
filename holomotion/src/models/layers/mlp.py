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


import torch.utils.checkpoint as checkpoint
import torch.nn as nn
import torch
from holomotion.src.models.layers.normalization import RMSNorm

class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        module_config_dict: dict,
    ):
        super().__init__()
        self.module_config_dict = module_config_dict
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        if self.input_dim <= 0:
            raise ValueError(
                f"MLP input_dim must be positive, got {self.input_dim}"
            )
        if self.output_dim <= 0:
            raise ValueError(
                f"MLP output_dim must be positive, got {self.output_dim}"
            )

        def _make_norm(
            norm_type: str,
            dim: int,
            *,
            eps: float,
        ) -> nn.Module:
            t = str(norm_type).lower()
            if t in ("none", "identity", "null"):
                return nn.Identity()
            if t in ("layernorm", "ln"):
                return nn.LayerNorm(dim, eps=eps)
            if t in ("rmsnorm", "rms"):
                return RMSNorm(dim, eps=eps)
            raise ValueError(
                f"Unknown norm '{t}'. Expected one of {'none', 'layernorm', 'rmsnorm'}."
            )

        self.hidden_norm_type = module_config_dict.get("hidden_norm", "none")
        self.hidden_norm_eps = float(
            module_config_dict.get("hidden_norm_eps", 1.0e-6)
        )
        self.use_checkpointing = bool(
            module_config_dict.get("use_checkpointing", False)
        )

        layer_config = self.module_config_dict["layer_config"]
        hidden_dims: list[int] = list(layer_config.get("hidden_dims", []))
        activation = getattr(nn, str(layer_config["activation"]))()

        layers: list[nn.Module] = []
        prev = self.input_dim
        for h in hidden_dims:
            h_i = int(h)
            layers.append(nn.Linear(prev, h_i))
            layers.append(
                _make_norm(
                    self.hidden_norm_type,
                    h_i,
                    eps=self.hidden_norm_eps,
                )
            )
            layers.append(activation)
            prev = h_i
        self.trunk = nn.Sequential(*layers) if layers else nn.Identity()
        self.output_head = nn.Linear(prev, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward.

        Args:
            x: [..., input_dim] assembled tensor observations.

        Returns:
            y: [..., output_dim]
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"MLP expects torch.Tensor input, got {type(x)}")
        if self.use_checkpointing and self.training and torch.is_grad_enabled():
            h = checkpoint.checkpoint(
                self.trunk,
                x,
                use_reentrant=False,
            )
        else:
            h = self.trunk(x)
        return self.output_head(h)


class ConvMLP(nn.Module):
    """Conv1d + pooling history encoder with an MLP head."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        module_config_dict: dict,
    ):
        super().__init__()
        self.module_config_dict = module_config_dict
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)

        layer_cfg = dict(module_config_dict.get("layer_config", {}))
        activation = str(layer_cfg.get("activation", "SiLU"))

        self.conv_channels = int(module_config_dict.get("conv_channels", 128))
        self.conv_layers = int(module_config_dict.get("conv_layers", 2))
        self.conv_kernel_size = int(
            module_config_dict.get("conv_kernel_size", 3)
        )
        self.pool_type = str(
            module_config_dict.get("pool_type", "avg")
        ).lower()

        conv_modules: list[nn.Module] = []
        padding = self.conv_kernel_size // 2
        in_ch = int(self.input_dim)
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
            conv_modules.append(getattr(nn, activation)())
            in_ch = self.conv_channels

        conv_modules.append(nn.AdaptiveAvgPool1d(1))

        self.hist_encoder = nn.Sequential(*conv_modules)

        fused_dim = int(self.conv_channels + self.input_dim)
        self.mlp_head = MLP(
            input_dim=fused_dim,
            output_dim=int(self.output_dim),
            module_config_dict=module_config_dict,
        )

    def forward(self, hist_seq: torch.Tensor) -> torch.Tensor:
        ctx = self.hist_encoder(hist_seq.transpose(1, 2)).squeeze(-1)
        latest = hist_seq[:, -1, :]
        fused = torch.cat([ctx, latest], dim=-1)
        return self.mlp_head(fused)


class DeepseekV3MLP(nn.Module):
    """SwiGLU MLP with fused gate+up projection for efficiency."""

    def __init__(self, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        # Fused gate and up projection: outputs [gate, up] concatenated
        self.gate_up_proj = nn.Linear(
            self.hidden_size,
            2 * self.intermediate_size,
            bias=True,
        )
        self.down_proj = nn.Linear(
            self.intermediate_size,
            self.hidden_size,
            bias=True,
        )
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., hidden_size]
        gate_up = self.gate_up_proj(x)  # [..., 2 * intermediate_size]
        if self.intermediate_size == 0:
            return self.down_proj(gate_up)
        gate, up = gate_up.split(self.intermediate_size, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)
