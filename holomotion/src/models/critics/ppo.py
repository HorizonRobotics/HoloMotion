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

import torch
from torch import nn
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from holomotion.src.models.layers.mlp import ConvMLP, MLP
from holomotion.src.models.registry import resolve_network_class
from holomotion.src.models.layers.normalization import EmpiricalNormalization
from holomotion.src.models.layers.assembly import TensorDictAssembler

class PPOCritic(TensorDictModuleBase):
    def __init__(
        self,
        obs_schema: dict | None,
        module_config_dict,
        *,
        obs_example: dict | None = None,
    ):
        super(PPOCritic, self).__init__()
        self.critic_net_type = module_config_dict.get("type", "MLP")
        obs_norm_cfg = module_config_dict.get("obs_norm", {})
        self.obs_norm_enabled = bool(obs_norm_cfg.get("enabled", False))

        if self.obs_norm_enabled:
            self.obs_norm_clip = float(obs_norm_cfg.get("clip_range", 0.0))
            self.obs_norm_eps = float(obs_norm_cfg.get("epsilon", 1.0e-8))

            self.obs_norm_update_method = str(
                obs_norm_cfg.get(
                    "update_method", obs_norm_cfg.get("method", "cumulative")
                )
            ).lower()
            self.obs_norm_ema_momentum = float(
                obs_norm_cfg.get("ema_momentum")
            )

        critic_net_class = resolve_network_class(self.critic_net_type)

        if critic_net_class is MLP and obs_schema is None:
            raise ValueError(
                "PPOCritic(MLP) requires obs_schema so the agent module can assemble "
                "TensorDict observations into a flat tensor."
            )

        # Build assembler for flat-tensor networks only
        # Schema-based networks (e.g., MultiTaskCritic) don't need it
        if obs_schema is not None:
            output_mode = "seq" if critic_net_class is ConvMLP else "flat"
            self.assembler = TensorDictAssembler(
                obs_schema, output_mode=output_mode
            )
            if obs_example is not None:
                self.assembler.infer_output_dim(obs_example)
            if self.assembler.output_dim is None:
                raise ValueError(
                    "TensorDictAssembler could not infer output_dim; provide obs_example."
                )
            input_dim_for_net = int(self.assembler.output_dim)
        else:
            # Schema-based modules don't use wrapper's assembler
            self.assembler = None
            input_dim_for_net = 0

        critic_in_keys: list[str] = []
        if obs_schema is not None:
            for _, seq_cfg in obs_schema.items():
                if not isinstance(seq_cfg, dict):
                    continue
                for term in seq_cfg.get("terms", []):
                    critic_in_keys.append(str(term))
        self.in_keys = critic_in_keys
        self.out_keys = ["values"]

        if self.obs_norm_enabled and self.assembler is not None:
            self.obs_normalizer = EmpiricalNormalization(
                shape=self.assembler.output_dim,
                eps=self.obs_norm_eps,
                update_method=self.obs_norm_update_method,
                ema_momentum=self.obs_norm_ema_momentum,
            )
        else:
            self.obs_normalizer = nn.Identity()

        # Always pass obs_example if available
        if obs_example is not None:
            self.critic_module = critic_net_class(
                input_dim=input_dim_for_net,
                output_dim=int(module_config_dict["output_dim"]),
                module_config_dict=module_config_dict,
            )

        else:
            raise ValueError("obs_schema can't be None!")
        self._critic_schema_module = bool(
            getattr(self.critic_module, "proprio_assembler", None)
        )
        self.critic_obs_transforms: list[callable] = []
        if self.obs_norm_enabled:
            self.critic_obs_transforms.append(self._normalize_critic_obs)

    def _normalize_critic_obs(
        self, obs: torch.Tensor, update: bool
    ) -> torch.Tensor:
        if not self.obs_norm_enabled:
            return obs
        clip = float(self.obs_norm_clip)
        if obs.ndim == 3:
            b, seq_len, d = obs.shape
            flat_obs = obs.reshape(b * seq_len, d)
            if update:
                self.obs_normalizer.update(flat_obs)
            flat_obs = self.obs_normalizer.normalize_only(flat_obs)
            obs = flat_obs.reshape(b, seq_len, d)
        else:
            if update:
                self.obs_normalizer.update(obs)
            obs = self.obs_normalizer.normalize_only(obs)
        if clip > 0.0:
            obs = torch.clamp(obs, -clip, clip)
        return obs

    def forward(
        self,
        obs_td: TensorDict,
        update_obs_norm: bool = True,
        forward_chunk_size: int = 0,
        **kwargs,
    ) -> TensorDict:
        """TensorDict-first forward for PPOCritic.

        Args:
            obs_td: TensorDict observations keyed by obs terms.
            update_obs_norm: If False, skip updating running stats.

        Returns:
            TensorDict with key:
                - "values": [B, 1]
        """
        if not isinstance(obs_td, TensorDict):
            raise ValueError("PPOCritic.forward expects TensorDict input.")

        td = obs_td.clone(recurse=False)
        if self._critic_schema_module:
            values = self.critic_module(obs_td)
            if values.ndim == 1:
                values = values[..., None]
            td.set("values", values)
            return td

        if self.assembler is None:
            raise ValueError(
                "Flat-tensor critic module requires obs_schema in PPOCritic init."
            )
        critic_obs = self.assembler(obs_td)
        update = bool(update_obs_norm)
        for fn in self.critic_obs_transforms:
            critic_obs = fn(critic_obs, update)
        chunk_size = int(forward_chunk_size)
        if chunk_size > 0 and int(critic_obs.shape[0]) > chunk_size:
            values = torch.cat(
                [
                    self.critic_module(critic_obs[start:end])
                    for start in range(0, int(critic_obs.shape[0]), chunk_size)
                    for end in [
                        min(start + chunk_size, int(critic_obs.shape[0]))
                    ]
                ],
                dim=0,
            )
        else:
            values = self.critic_module(critic_obs)
        if values.ndim == 1:
            values = values[..., None]
        td.set("values", values)
        return td
