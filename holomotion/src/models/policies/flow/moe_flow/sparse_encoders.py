# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""G1 METATRON encoder topology, adapted to HoloMotion H/C/D observations.

Source: ProtoMotions 13de0ccc, examples/experiments/metatron/g1_student.py,
agents/common/{mlp,transformer,common}.py and agents/utils/normalization.py.
Only the approved observation streams are retained; no privileged input.
"""

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F


def mlp(input_dim, hidden, output_dim):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.SiLU()))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


def initialize_metatron_transformer(transformer):
    """Match source Transformer initialization; leave eager MLP defaults intact."""

    def initialize(module):
        if not any(p.requires_grad for p in module.parameters(recurse=False)):
            return
        if isinstance(module, nn.Linear):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif hasattr(module, "reset_parameters"):
            module.reset_parameters()

    transformer.apply(initialize)


class EncoderNormalizer(nn.Module):
    """Source EMA moments, with shared frames and synchronized DDP updates."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width, dtype=torch.float64))
        self.register_buffer("var", torch.ones(width, dtype=torch.float64))
        self.register_buffer("count", torch.ones((), dtype=torch.long))

    def forward(self, values):
        normalized = ((values - self.mean.float()) / (self.var.float() + 1e-5).sqrt()).clamp(-5, 5)
        if self.training:
            with torch.no_grad():
                flat = values.detach().reshape(-1, values.shape[-1])
                mean = flat.mean(0)
                var = flat.var(0, unbiased=False)
                count = mean.new_full((), len(flat))
                if dist.is_initialized() and dist.get_world_size() > 1:
                    moments = torch.cat((mean, var, count[None]))
                    gathered = [torch.empty_like(moments) for _ in range(dist.get_world_size())]
                    dist.all_gather(gathered, moments)
                    # Match the source's pairwise population-moment reduction.
                    widths = (len(mean), len(mean), 1)
                    groups = [x.split(widths) for x in gathered]
                    while len(groups) > 1:
                        pairs, remainder = divmod(len(groups), 2)
                        combined = [_merge_moments(*groups[2*i:2*i+2]) for i in range(pairs)]
                        groups = combined + (groups[-1:] if remainder else [])
                    mean, var, _ = groups[0]
                    var = var.clamp_min(0)
                self.mean.copy_(0.999 * self.mean + (1 - 0.999) * mean)
                self.var.copy_(0.999 * self.var + (1 - 0.999) * var)
        return normalized


def _merge_moments(left, right):
    a, av, an = left
    b, bv, bn = right
    n = an + bn
    delta = b - a
    return a + delta * (bn / n), (av * an + bv * bn + delta.square() * (an * bn / n)) / n, n


class GaussianHeads(nn.Module):
    def __init__(self, width, hidden, latent_dim):
        super().__init__()
        self.mu = mlp(width, hidden, latent_dim)
        self.logvar = mlp(width, hidden, latent_dim)

    def forward(self, features):
        return torch.cat((self.mu(features), self.logvar(features)), -1)


class G1PriorEncoder(nn.Module):
    def __init__(self, contract, config):
        super().__init__()
        width = config.encoder_token_dim
        hidden = config.encoder_hidden_widths
        history_width = contract.proprio_dim + 1
        ages = torch.arange(contract.history_steps - 1, -1, -1, dtype=torch.float32) / contract.policy_hz
        self.register_buffer("history_ages", ages, persistent=False)
        self.current_norm = EncoderNormalizer(contract.proprio_dim)
        self.history_norm = EncoderNormalizer(history_width)
        self.goal_norm = EncoderNormalizer(contract.num_links * 9)
        self.current = mlp(contract.proprio_dim, hidden, width)
        self.history = mlp(history_width, hidden, width)
        goal_width = contract.num_links * 10 + 2
        self.goals = mlp(goal_width, hidden, width)
        layer = nn.TransformerEncoderLayer(width, config.encoder_num_heads, config.encoder_ff_size,
                                           dropout=0.0, activation=F.silu, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, config.encoder_num_layers, enable_nested_tensor=False)
        self.heads = GaussianHeads(width, config.encoder_head_widths, config.latent_dim)

    checkpoint_activations = False

    def forward(self, history, goals):
        if self.checkpoint_activations and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._encode, history, goals, use_reentrant=False)
        return self._encode(history, goals)

    def _encode(self, history, goals):
        pose_dim = self.goal_norm.mean.numel()
        ages = self.history_ages.to(dtype=history.dtype)[None, :, None].expand(history.shape[0], -1, -1)
        historical = torch.cat((history, ages), -1)
        goal_values = torch.cat((self.goal_norm(goals[..., :pose_dim]), goals[..., pose_dim:]), -1)
        tokens = torch.cat((self.current(self.current_norm(history[:, -1]))[:, None],
                            self.history(self.history_norm(historical)), self.goals(goal_values)), 1)
        mask_end = pose_dim + (pose_dim // 9)
        visible = goals[..., pose_dim:mask_end].gt(0).any(-1) & goals[..., mask_end + 1].gt(0)
        prefix = visible.new_zeros((history.shape[0], history.shape[1] + 1))
        padding = torch.cat((prefix, ~visible), -1)
        features = F.silu(self.transformer(tokens, src_key_padding_mask=padding)[:, 0])
        return self.heads(features)


class G1PosteriorEncoder(nn.Module):
    def __init__(self, contract, config):
        super().__init__()
        width = contract.history_steps * contract.proprio_dim
        goal_width = contract.num_links * 10 + 2
        width += contract.command_frames * goal_width
        self.norm = EncoderNormalizer(width)
        self.trunk = mlp(width, config.encoder_hidden_widths, config.encoder_token_dim)
        self.heads = GaussianHeads(config.encoder_token_dim, config.encoder_head_widths, config.latent_dim)

    def forward(self, history, dense):
        values = torch.cat((history.flatten(1), dense.flatten(1)), -1)
        return self.heads(self.trunk(self.norm(values)))
