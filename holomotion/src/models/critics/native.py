"""Wrap a PPO critic with a tensor-valued inference interface."""

import torch
from torch import nn


class NativeCriticAdapter(nn.Module):
    """Original PPOCritic weights and EMA; tensor-valued differentiable forward."""

    input_normalization = "native_ema"

    def __init__(self, observation):
        super().__init__()
        from tensordict import TensorDict
        from holomotion.src.models.critics.ppo import PPOCritic

        example = observation.example()
        self.native = PPOCritic(
            obs_schema=observation.config["obs_schema"],
            module_config_dict=observation.config,
            obs_example=TensorDict(example, batch_size=[1]),
        )
        norm = self.native.obs_normalizer
        if not self.native.obs_norm_enabled or norm.update_method != "ema":
            raise ValueError(
                "Native initialized Critic requires its saved EMA normalizer"
            )
        self.sync_interval = int(
            observation.config["obs_norm"].get("sync_interval_steps", 1)
        )
        if self.sync_interval < 1:
            raise ValueError(
                "Native normalization sync interval must be positive"
            )
        self.register_buffer(
            "normalizer_updates", torch.zeros((), dtype=torch.long)
        )
        observation.assembler = self.native.assembler
        observation.feature_dim = self.native.assembler.output_dim

    @property
    def normalizer_count(self):
        return self.native.obs_normalizer.count

    def normalization_spec(self):
        norm = self.native.obs_normalizer
        return dict(
            schema="native_ppo_critic_normalization_v1",
            mode=self.input_normalization,
            feature_dim=int(norm._mean.numel()),
            minimum_scale=None,
            constant_variance_threshold=None,
            constant_scale=None,
            count=float(norm.count),
            update_method=norm.update_method,
            ema_momentum=norm.ema_momentum,
            epsilon=norm.eps,
            clip_range=self.native.obs_norm_clip,
            update_source="real native collection only",
            frozen_during_imagination=True,
            sync_interval_steps=self.sync_interval,
        )

    def forward(self, features):
        # Neither Critic fitting nor imagined Actor rollouts mutate running state.
        return self.native.critic_module(
            self.native._normalize_critic_obs(features, update=False)
        ).squeeze(-1)
