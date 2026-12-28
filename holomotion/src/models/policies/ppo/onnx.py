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


from __future__ import annotations

import torch.nn as nn
import torch

class PPOActorOnnxModule(nn.Module):
    def __init__(
        self,
        actor_module: nn.Module,
        obs_normalizer: nn.Module,
        obs_norm_enabled: bool,
        obs_norm_clip: float,
    ):
        super().__init__()
        self.actor_module = actor_module
        self.obs_normalizer = obs_normalizer
        self.obs_norm_enabled = bool(obs_norm_enabled)
        self.obs_norm_clip = float(obs_norm_clip)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        actor_obs = obs
        if self.obs_norm_enabled:
            actor_obs = self.obs_normalizer.normalize_only(actor_obs)
            if self.obs_norm_clip > 0.0:
                actor_obs = torch.clamp(
                    actor_obs, -self.obs_norm_clip, self.obs_norm_clip
                )
        return self.actor_module(actor_obs)


class PPOTFActorOnnxModule(nn.Module):
    def __init__(
        self,
        actor_module: nn.Module,
        obs_normalizer: nn.Module,
        obs_norm_enabled: bool,
        obs_norm_clip: float,
    ):
        super().__init__()
        self.actor_module = actor_module
        self.obs_normalizer = obs_normalizer
        self.obs_norm_enabled = bool(obs_norm_enabled)
        self.obs_norm_clip = float(obs_norm_clip)

    def forward(
        self,
        obs: torch.Tensor,
        past_key_values: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        actor_obs = obs
        if self.obs_norm_enabled:
            actor_obs = self.obs_normalizer.normalize_only(actor_obs)
            if self.obs_norm_clip > 0.0:
                actor_obs = torch.clamp(
                    actor_obs, -self.obs_norm_clip, self.obs_norm_clip
                )
        return self.actor_module(
            actor_obs,
            past_key_values=past_key_values,
            current_pos=step_idx,
        )


class PPOTFWoKVCacheActorOnnxModule(nn.Module):
    def __init__(
        self,
        actor_module: nn.Module,
        obs_normalizer: nn.Module,
        obs_norm_enabled: bool,
        obs_norm_clip: float,
    ):
        super().__init__()
        self.actor_module = actor_module
        self.obs_normalizer = obs_normalizer
        self.obs_norm_enabled = bool(obs_norm_enabled)
        self.obs_norm_clip = float(obs_norm_clip)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 3:
            raise ValueError(
                f"Expected obs [B, 32, D] for no-kv ONNX path, got {obs.shape}"
            )
        if obs.shape[1] != 32:
            raise ValueError(
                f"Expected fixed token length 32, got {int(obs.shape[1])}"
            )
        actor_obs = obs
        if self.obs_norm_enabled:
            actor_obs = self.obs_normalizer.normalize_only(actor_obs)
            if self.obs_norm_clip > 0.0:
                actor_obs = torch.clamp(
                    actor_obs, -self.obs_norm_clip, self.obs_norm_clip
                )
        action_seq = self.actor_module.sequence_mu(actor_obs, attn_mask=None)
        return action_seq[:, -1, :]


class PPOCondTFActorOnnxModule(nn.Module):
    def __init__(
        self,
        actor_module: nn.Module,
        state_obs_normalizer: nn.Module,
        future_obs_normalizer: nn.Module,
        obs_norm_enabled: bool,
        obs_norm_clip: float,
        state_dim: int,
        future_seq_len: int,
        future_token_dim: int,
        future_term_dims: list[int],
        future_mask_slice: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.actor_module = actor_module
        self.state_obs_normalizer = state_obs_normalizer
        self.future_obs_normalizer = future_obs_normalizer
        self.obs_norm_enabled = bool(obs_norm_enabled)
        self.obs_norm_clip = float(obs_norm_clip)
        self.state_dim = int(state_dim)
        self.future_seq_len = int(future_seq_len)
        self.future_token_dim = int(future_token_dim)
        self.future_term_dims = [int(x) for x in future_term_dims]
        self.future_mask_slice = future_mask_slice
        if any(d <= 0 for d in self.future_term_dims):
            raise ValueError(
                f"future_term_dims must be all positive, got {self.future_term_dims}"
            )
        if sum(self.future_term_dims) != self.future_token_dim:
            raise ValueError(
                "future_term_dims sum mismatch: expected "
                f"{self.future_token_dim}, got {sum(self.future_term_dims)}"
            )

    def _flatten_state_future(
        self, state_obs: torch.Tensor, future_obs: torch.Tensor
    ) -> torch.Tensor:
        parts = []
        cursor = 0
        for width in self.future_term_dims:
            part = future_obs[..., cursor : cursor + width]
            parts.append(part.reshape(future_obs.shape[0], -1))
            cursor += width
        return torch.cat((state_obs, *parts), dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        past_key_values: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if obs.ndim != 2:
            raise ValueError(f"Expected obs [B, D], got {obs.shape}")
        state_obs = obs[:, : self.state_dim]
        future_flat = obs[:, self.state_dim :]
        expected_future_dim = self.future_seq_len * self.future_token_dim
        if future_flat.shape[-1] != expected_future_dim:
            raise ValueError(
                "Future obs dim mismatch for ONNX path: expected "
                f"{expected_future_dim}, got {future_flat.shape[-1]}"
            )
        if self.obs_norm_enabled:
            state_obs = self.state_obs_normalizer.normalize_only(state_obs)
            if self.obs_norm_clip > 0.0:
                state_obs = torch.clamp(
                    state_obs, -self.obs_norm_clip, self.obs_norm_clip
                )
        # Reconstruct [B, N_fut, D_fut] from term-major flattened layout:
        # [term1 (N_fut*d1), term2 (N_fut*d2), ...] -> per-step concat along last dim.
        b = int(obs.shape[0])
        offset = 0
        future_parts = []
        for d_term in self.future_term_dims:
            span = int(self.future_seq_len * d_term)
            chunk = future_flat[:, offset : offset + span]
            future_parts.append(chunk.reshape(b, self.future_seq_len, d_term))
            offset += span
        if offset != int(future_flat.shape[-1]):
            raise ValueError(
                "Future flat slicing mismatch in ONNX path: "
                f"consumed={offset}, total={int(future_flat.shape[-1])}"
            )
        future_obs = torch.cat(future_parts, dim=-1)
        future_mask = None
        if self.future_mask_slice is not None:
            start, end = self.future_mask_slice
            future_mask = torch.any(
                future_obs[..., start:end] > 0.5, dim=-1
            )
        if self.obs_norm_enabled:
            future_shape = future_obs.shape
            future_obs = self.future_obs_normalizer.normalize_only(
                future_obs.reshape(-1, self.future_token_dim)
            ).reshape(future_shape)
            if self.obs_norm_clip > 0.0:
                future_obs = torch.clamp(
                    future_obs, -self.obs_norm_clip, self.obs_norm_clip
                )
        router_x = self._flatten_state_future(state_obs, future_obs)
        return self.actor_module._forward_inference_onnx_cond(
            state_obs,
            future_obs,
            past_key_values,
            step_idx,
            future_mask=future_mask,
            router_x=router_x,
        )
