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

from holomotion.src.models.layers.normalization import EmpiricalNormalization
from torch.distributions import Normal
from pathlib import Path
from tensordict import TensorDict
import copy
import math
import torch.nn as nn
import torch
from holomotion.src.models.layers.assembly import TensorDictAssembler
from holomotion.src.models.layers.assembly import _clone_module_for_cpu_export
from holomotion.src.models.policies.ppo.onnx import PPOCondTFActorOnnxModule
from holomotion.src.models.policies.ppo.transformer import PPOTFActor
from holomotion.src.models.policies.ppo.transformer import PPOTFRefRouterActor

class PPOCondTFActor(PPOTFActor):
    """Transformer actor with flat state obs and seq future-token conditioning."""

    def __init__(
        self,
        obs_schema: dict | None,
        module_config_dict: dict,
        num_actions: int,
        init_noise_std: float,
        *,
        obs_example: dict | None = None,
    ):
        module_config_dict = copy.deepcopy(module_config_dict)
        if (
            module_config_dict.get("type")
            == "ReferenceRoutedGroupedMoETransformerPolicy"
        ):
            router_indices = PPOTFRefRouterActor.infer_router_feature_indices(
                obs_schema,
                obs_example,
                router_obs_terms=module_config_dict.get(
                    "router_obs_terms", None
                ),
            )
            full_dim = int(
                TensorDictAssembler(
                    obs_schema, output_mode="flat"
                ).infer_output_dim(obs_example)
            )
            module_config_dict["router_input_dim"] = len(router_indices)
            module_config_dict["router_feature_indices"] = router_indices
            module_config_dict["router_source_input_dim"] = full_dim
        super().__init__(
            obs_schema=obs_schema,
            module_config_dict=module_config_dict,
            num_actions=num_actions,
            init_noise_std=init_noise_std,
            obs_example=obs_example,
        )
        if obs_schema is None:
            raise ValueError("PPOCondTFActor requires non-empty obs_schema.")
        if "flattened_obs" not in obs_schema:
            raise ValueError("obs_schema must contain 'flattened_obs'.")
        if "flattened_obs_fut" not in obs_schema:
            raise ValueError("obs_schema must contain 'flattened_obs_fut'.")
        if obs_example is None:
            raise ValueError("PPOCondTFActor requires obs_example.")

        self.state_schema = {"flattened_obs": obs_schema["flattened_obs"]}
        self.future_schema = {
            "flattened_obs_fut": obs_schema["flattened_obs_fut"]
        }
        self.state_assembler = TensorDictAssembler(
            self.state_schema, output_mode="flat"
        )
        self.future_assembler = TensorDictAssembler(
            self.future_schema, output_mode="seq"
        )
        self.state_dim = int(
            self.state_assembler.infer_output_dim(obs_example)
        )
        self.future_token_dim = int(
            self.future_assembler.infer_output_dim(obs_example)
        )
        self.future_seq_len = int(self.future_assembler.seq_len)
        self.future_term_dims = self._infer_future_term_dims(obs_example)
        self.future_mask_term = module_config_dict.get(
            "future_link_mask_term", None
        )
        self.future_mask_slice = None
        if self.future_mask_term is not None:
            future_terms = list(
                self.future_schema["flattened_obs_fut"].get("terms", [])
            )
            if self.future_mask_term not in future_terms:
                raise ValueError(
                    "future_link_mask_term must appear in flattened_obs_fut"
                )
            cursor = 0
            for term, width in zip(future_terms, self.future_term_dims):
                if term == self.future_mask_term:
                    self.future_mask_slice = (cursor, cursor + width)
                    break
                cursor += width
        self.full_obs_dim = int(self.flat_obs_dim)
        expected_full = self.state_dim + (
            self.future_seq_len * self.future_token_dim
        )
        if self.full_obs_dim != expected_full:
            raise ValueError(
                "Assembled obs dim mismatch in PPOCondTFActor: "
                f"full={self.full_obs_dim}, expected={expected_full}"
            )
        if self.obs_norm_enabled:
            normalizer_kwargs = {
                "eps": self.obs_norm_eps,
                "update_method": self.obs_norm_update_method,
                "ema_momentum": self.obs_norm_ema_momentum,
            }
            self.state_obs_normalizer = EmpiricalNormalization(
                shape=self.state_dim,
                **normalizer_kwargs,
            )
            # One feature-wise EMA is shared by every future frame. Flattening
            # all leading axes makes batch, rollout-time, and future-offset
            # samples contribute to the same [D_future] statistics.
            self.future_obs_normalizer = EmpiricalNormalization(
                shape=self.future_token_dim,
                **normalizer_kwargs,
            )
        else:
            self.state_obs_normalizer = nn.Identity()
            self.future_obs_normalizer = nn.Identity()

    def _infer_future_term_dims(self, obs_example: TensorDict) -> list[int]:
        if not isinstance(obs_example, TensorDict):
            raise ValueError("PPOCondTFActor requires TensorDict obs_example.")
        fut_cfg = self.future_schema.get("flattened_obs_fut", None)
        if fut_cfg is None:
            raise ValueError(
                "Missing future schema group 'flattened_obs_fut'."
            )
        terms = fut_cfg.get("terms", [])
        if not isinstance(terms, list) or len(terms) == 0:
            raise ValueError("Future schema terms must be a non-empty list.")
        dims: list[int] = []
        for term in terms:
            tensor = TensorDictAssembler._get_from_data(obs_example, str(term))
            if tensor is None:
                raise KeyError(
                    f"Missing future term '{term}' in obs_example TensorDict."
                )
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Future term '{term}' must be a torch.Tensor, got {type(tensor)}"
                )
            if tensor.ndim == 2:
                dims.append(int(tensor.shape[-1]))
            elif tensor.ndim == 3:
                dims.append(int(tensor.shape[-1]))
            else:
                raise ValueError(
                    f"Future term '{term}' tensor ndim must be 2 or 3, got {tensor.ndim}"
                )
        if sum(dims) != int(self.future_token_dim):
            raise ValueError(
                "Inferred future_term_dims sum mismatch: expected "
                f"{int(self.future_token_dim)}, got {sum(dims)} (dims={dims})"
            )
        return dims

    @property
    def flat_obs_dim(self) -> int:
        if self.assembler is None:
            raise ValueError(
                "PPOCondTFActor requires the base flat assembler for ONNX."
            )
        if self.assembler.output_dim is None:
            raise ValueError("Base assembler output_dim is not initialized.")
        return int(self.assembler.output_dim)

    def _flatten_state_future(
        self, state_obs: torch.Tensor, future_obs: torch.Tensor
    ) -> torch.Tensor:
        parts = []
        cursor = 0
        prefix = future_obs.shape[:-2]
        for width in self.future_term_dims:
            part = future_obs[..., cursor : cursor + width]
            parts.append(part.reshape(*prefix, self.future_seq_len * width))
            cursor += width
        return torch.cat((state_obs, *parts), dim=-1)

    def _future_valid_mask(
        self, future_obs: torch.Tensor
    ) -> torch.Tensor | None:
        if self.future_mask_slice is None:
            return None
        start, end = self.future_mask_slice
        return torch.any(future_obs[..., start:end] > 0.5, dim=-1)

    def _normalize_state_obs(
        self, state_obs: torch.Tensor, update: bool
    ) -> torch.Tensor:
        if not self.obs_norm_enabled:
            return state_obs
        if state_obs.ndim != 2:
            raise ValueError(
                f"state_obs must be [B, D_state], got {tuple(state_obs.shape)}"
            )
        if update:
            self.state_obs_normalizer.update(state_obs)
        state_obs = self.state_obs_normalizer.normalize_only(state_obs)
        if self.obs_norm_clip > 0.0:
            state_obs = torch.clamp(
                state_obs, -self.obs_norm_clip, self.obs_norm_clip
            )
        return state_obs

    def _normalize_future_obs(
        self, future_obs: torch.Tensor, update: bool
    ) -> torch.Tensor:
        if not self.obs_norm_enabled:
            return future_obs
        if future_obs.ndim not in (3, 4):
            raise ValueError(
                "future_obs must be [B,F,D] or [B,T,F,D], got "
                f"{tuple(future_obs.shape)}"
            )
        if future_obs.shape[-1] != self.future_token_dim:
            raise ValueError(
                "future_obs feature dim mismatch: expected "
                f"{self.future_token_dim}, got {future_obs.shape[-1]}"
            )
        shape = future_obs.shape
        flat = future_obs.reshape(-1, self.future_token_dim)
        if update:
            self.future_obs_normalizer.update(flat)
        flat = self.future_obs_normalizer.normalize_only(flat)
        if self.obs_norm_clip > 0.0:
            flat = torch.clamp(flat, -self.obs_norm_clip, self.obs_norm_clip)
        return flat.reshape(shape)

    def _assemble_state_future(
        self, obs_td: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(obs_td, TensorDict):
            raise ValueError(
                "PPOCondTFActor._assemble_state_future expects TensorDict input."
            )
        state_obs = self.state_assembler(obs_td)
        future_obs = self.future_assembler(obs_td)
        return state_obs, future_obs

    def _split_flat_obs(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.ndim != 2:
            raise ValueError(f"Expected [B, D], got {obs.shape}")
        state_obs = obs[:, : self.state_dim]
        future_flat = obs[:, self.state_dim :]
        expected_dim = self.future_seq_len * self.future_token_dim
        if future_flat.shape[-1] != expected_dim:
            raise ValueError(
                "Future flat obs dim mismatch: expected "
                f"{expected_dim}, got {future_flat.shape[-1]}"
            )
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
                "Future flat slicing mismatch: "
                f"consumed={offset}, total={int(future_flat.shape[-1])}"
            )
        future_obs = torch.cat(future_parts, dim=-1)
        return state_obs, future_obs

    def export_onnx(
        self,
        onnx_path: str | Path,
        *,
        opset_version: int = 17,
    ) -> str:
        export_path = Path(onnx_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)

        if hasattr(self.actor_module, "clear_router_distribution_cache"):
            self.actor_module.clear_router_distribution_cache()
        actor_module = _clone_module_for_cpu_export(self.actor_module)
        if self.obs_norm_enabled:
            state_obs_normalizer = _clone_module_for_cpu_export(
                self.state_obs_normalizer
            )
            future_obs_normalizer = _clone_module_for_cpu_export(
                self.future_obs_normalizer
            )
        else:
            state_obs_normalizer = nn.Identity()
            future_obs_normalizer = nn.Identity()

        exporter = PPOCondTFActorOnnxModule(
            actor_module=actor_module,
            state_obs_normalizer=state_obs_normalizer,
            future_obs_normalizer=future_obs_normalizer,
            obs_norm_enabled=self.obs_norm_enabled,
            obs_norm_clip=self.obs_norm_clip if self.obs_norm_enabled else 0.0,
            state_dim=self.state_dim,
            future_seq_len=self.future_seq_len,
            future_token_dim=self.future_token_dim,
            future_term_dims=self.future_term_dims,
            future_mask_slice=self.future_mask_slice,
        ).to("cpu")
        exporter.eval()

        cache_shape = self.onnx_past_key_values_shape(batch_size=1)
        obs = torch.zeros(
            1, self.flat_obs_dim, device="cpu", dtype=torch.float32
        )
        past_key_values = torch.zeros(
            *cache_shape, device="cpu", dtype=torch.float32
        )
        step_idx = torch.tensor([0], dtype=torch.long, device="cpu")
        output_names = [
            "actions",
            "present_key_values",
            *self.onnx_routing_output_names(),
        ]

        torch.onnx.export(
            exporter,
            (obs, past_key_values, step_idx),
            str(export_path),
            export_params=True,
            opset_version=opset_version,
            verbose=False,
            dynamo=False,
            input_names=["obs", "past_key_values", "step_idx"],
            output_names=output_names,
        )
        return str(export_path)

    def update_distribution(self, actor_obs):
        if not isinstance(actor_obs, tuple) or len(actor_obs) != 2:
            raise ValueError(
                "PPOCondTFActor.update_distribution expects tuple(state_obs, future_obs)."
            )
        state_obs, future_obs = actor_obs
        future_mask = self._future_valid_mask(future_obs)
        router_x = self._flatten_state_future(state_obs, future_obs)
        mu = self.actor_module.single_step_mu_cond(
            state_obs,
            future_obs,
            future_mask=future_mask,
            router_x=router_x,
        )
        std = self._sigma_from_params()
        std = torch.clamp(std, min=self.min_sigma, max=self.max_sigma)
        self.distribution = Normal(mu, std)

    def forward(
        self,
        obs_td: TensorDict | torch.Tensor,
        actions: torch.Tensor | None = None,
        mode: str = "sampling",
        attn_mask: torch.Tensor | None = None,
        *,
        update_obs_norm: bool = True,
        past_key_values: torch.Tensor | None = None,
        current_pos: torch.Tensor | None = None,
    ) -> TensorDict | tuple[torch.Tensor, torch.Tensor]:
        if past_key_values is not None:
            if isinstance(obs_td, TensorDict):
                state_obs, future_obs = self._assemble_state_future(obs_td)
            else:
                state_obs, future_obs = self._split_flat_obs(obs_td)
            future_mask = self._future_valid_mask(future_obs)
            state_obs = self._normalize_state_obs(state_obs, update=False)
            future_obs = self._normalize_future_obs(future_obs, update=False)
            router_x = self._flatten_state_future(state_obs, future_obs)
            return self.actor_module._forward_inference_onnx_cond(
                state_obs, future_obs, past_key_values, current_pos,
                future_mask=future_mask, router_x=router_x,
            )

        if mode == "sequence_logp":
            if not isinstance(obs_td, TensorDict):
                raise ValueError(
                    "PPOCondTFActor.forward(mode='sequence_logp') expects TensorDict input."
                )
            if obs_td.batch_dims != 2:
                raise ValueError(
                    "PPOCondTFActor.forward(mode='sequence_logp') expects batch_dims=2 [B, T], "
                    f"got batch_size={tuple(obs_td.batch_size)}"
                )
            if actions is None:
                raise ValueError(
                    "actions must be provided when mode='sequence_logp'"
                )

            b, t = int(obs_td.batch_size[0]), int(obs_td.batch_size[1])
            future_mask = None
            if "future_mask" in obs_td.keys():
                future_mask = obs_td.get("future_mask")
                if future_mask.shape != (b, t, self.future_seq_len):
                    raise ValueError(
                        "future_mask shape mismatch in sequence_logp: expected "
                        f"{(b, t, self.future_seq_len)}, got {tuple(future_mask.shape)}"
                    )
                future_mask = future_mask.to(torch.bool)
            flat_td = obs_td.flatten(0, 1)
            state_flat, future_flat = self._assemble_state_future(flat_td)
            data_future_mask = self._future_valid_mask(future_flat)
            if data_future_mask is not None:
                data_future_mask = data_future_mask.reshape(b, t, self.future_seq_len)
                future_mask = data_future_mask if future_mask is None else future_mask & data_future_mask
            update = bool(update_obs_norm)
            state_flat = self._normalize_state_obs(state_flat, update=update)
            future_flat = self._normalize_future_obs(future_flat, update=update)
            router_seq = self._flatten_state_future(state_flat, future_flat).reshape(b, t, -1)
            state_seq = state_flat.reshape(b, t, -1)
            future_seq = future_flat.reshape(
                b, t, self.future_seq_len, self.future_token_dim
            )

            (
                mu,
                sigma,
                logp,
                entropy,
                aux_preds,
            ) = self.sequence_forward_logp_cond(
                state_seq,
                future_seq,
                actions,
                attn_mask,
                future_mask,
                router_seq,
            )
            td = obs_td.clone(recurse=False)
            td.set("mu", mu)
            td.set("sigma", sigma)
            td.set("actions", actions)
            td.set("actions_log_prob", logp)
            td.set("entropy", entropy)
            if aux_preds is not None:
                if "base_lin_vel_loc" in aux_preds:
                    td.set(
                        "aux_base_lin_vel_loc", aux_preds["base_lin_vel_loc"]
                    )
                    td.set(
                        "aux_base_lin_vel_log_std",
                        aux_preds["base_lin_vel_log_std"],
                    )
                    td.set("aux_root_height_loc", aux_preds["root_height_loc"])
                    td.set(
                        "aux_root_height_log_std",
                        aux_preds["root_height_log_std"],
                    )
                    td.set(
                        "aux_keybody_contact_logits",
                        aux_preds["keybody_contact_logits"],
                    )
                    td.set(
                        "aux_ref_keybody_rel_pos",
                        aux_preds["ref_keybody_rel_pos"],
                    )
                    td.set(
                        "aux_robot_keybody_rel_pos",
                        aux_preds["robot_keybody_rel_pos"],
                    )
                if "router_command_recon" in aux_preds:
                    td.set(
                        "aux_router_command_recon",
                        aux_preds["router_command_recon"],
                    )
                if "router_features" in aux_preds:
                    td.set("router_features", aux_preds["router_features"])
                if "router_temporal_features" in aux_preds:
                    td.set(
                        "router_temporal_features",
                        aux_preds["router_temporal_features"],
                    )
            return td

        if mode not in ("sampling", "logp", "inference"):
            raise ValueError(f"Unsupported mode: {mode}")
        if not isinstance(obs_td, TensorDict):
            raise ValueError(
                "PPOCondTFActor.forward expects TensorDict input."
            )

        td = obs_td.clone(recurse=False)
        state_obs, future_obs = self._assemble_state_future(obs_td)
        data_future_mask = self._future_valid_mask(future_obs)
        update = bool(update_obs_norm)
        state_obs = self._normalize_state_obs(state_obs, update=update)
        future_obs = self._normalize_future_obs(future_obs, update=update)
        router_x = self._flatten_state_future(state_obs, future_obs)
        future_mask = data_future_mask
        if "future_mask" in td.keys():
            future_mask = td.get("future_mask")
            if future_mask.shape != (state_obs.shape[0], self.future_seq_len):
                raise ValueError(
                    "future_mask shape mismatch in single-step forward: expected "
                    f"{(state_obs.shape[0], self.future_seq_len)}, got {tuple(future_mask.shape)}"
                )
            future_mask = future_mask.to(torch.bool)
            if data_future_mask is not None:
                future_mask = future_mask & data_future_mask
        mu = self.actor_module.single_step_mu_cond(
            state_obs,
            future_obs,
            future_mask=future_mask,
            router_x=router_x,
        )
        sigma = self._sigma_like(mu)
        td.set("mu", mu)
        td.set("sigma", sigma)

        if mode == "inference":
            td.set("actions", mu)
            return td

        self.distribution = Normal(mu, sigma)
        if mode == "sampling":
            actions_out = self.distribution.sample()
        else:
            if actions is None:
                raise ValueError("actions must be provided when mode='logp'")
            actions_out = actions
        td.set("actions", actions_out)
        td.set(
            "actions_log_prob",
            self.distribution.log_prob(actions_out).sum(dim=-1),
        )
        td.set("entropy", self.distribution.entropy().sum(dim=-1))
        return td

    def sequence_forward_logp_cond(
        self,
        state_seq: torch.Tensor,
        future_seq: torch.Tensor,
        actions: torch.Tensor,
        attn_mask: torch.Tensor | None,
        future_mask: torch.Tensor | None,
        router_seq: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor] | None,
    ]:
        aux_preds = None
        need_pre_moe_aux = self.aux_state_pred_enabled
        need_router_aux = (
            self.aux_router_command_recon_enabled
            or self.aux_router_switch_penalty_enabled
        )
        if need_pre_moe_aux and need_router_aux:
            actor_outputs = self.actor_module.sequence_mu_cond(
                state_seq,
                future_seq,
                attn_mask=attn_mask,
                future_mask=future_mask,
                router_x=router_seq,
                return_pre_moe_hidden=True,
                return_router_features=True,
                return_router_temporal_features=self.aux_router_switch_penalty_enabled,
            )
            if self.aux_router_switch_penalty_enabled:
                (
                    mu,
                    pre_moe_hidden,
                    router_features,
                    router_temporal_features,
                ) = actor_outputs
            else:
                mu, pre_moe_hidden, router_features = actor_outputs
            aux_preds = self.actor_module.predict_aux_from_pre_moe(
                pre_moe_hidden
            )
            aux_preds["router_features"] = router_features
            if self.aux_router_switch_penalty_enabled:
                aux_preds["router_temporal_features"] = (
                    router_temporal_features
                )
            if self.aux_router_command_recon_enabled:
                aux_preds["router_command_recon"] = (
                    self.actor_module.predict_aux_router_command_from_router_features(
                        router_features
                    )
                )
        elif need_pre_moe_aux:
            mu, pre_moe_hidden = self.actor_module.sequence_mu_cond(
                state_seq,
                future_seq,
                attn_mask=attn_mask,
                future_mask=future_mask,
                router_x=router_seq,
                return_pre_moe_hidden=True,
            )
            aux_preds = self.actor_module.predict_aux_from_pre_moe(
                pre_moe_hidden
            )
        elif need_router_aux:
            actor_outputs = self.actor_module.sequence_mu_cond(
                state_seq,
                future_seq,
                attn_mask=attn_mask,
                future_mask=future_mask,
                router_x=router_seq,
                return_router_features=True,
                return_router_temporal_features=self.aux_router_switch_penalty_enabled,
            )
            if self.aux_router_switch_penalty_enabled:
                (
                    mu,
                    router_features,
                    router_temporal_features,
                ) = actor_outputs
            else:
                mu, router_features = actor_outputs
            aux_preds = {"router_features": router_features}
            if self.aux_router_switch_penalty_enabled:
                aux_preds["router_temporal_features"] = (
                    router_temporal_features
                )
            if self.aux_router_command_recon_enabled:
                aux_preds["router_command_recon"] = (
                    self.actor_module.predict_aux_router_command_from_router_features(
                        router_features
                    )
                )
        else:
            mu = self.actor_module.sequence_mu_cond(
                state_seq,
                future_seq,
                attn_mask=attn_mask,
                future_mask=future_mask,
                router_x=router_seq,
            )
        sigma_vec = self._sigma_from_params().clamp(
            self.min_sigma, self.max_sigma
        )
        sigma = sigma_vec[None, None, :].expand_as(mu)
        var = sigma * sigma
        logp = -0.5 * (
            ((actions - mu) ** 2) / (var + 1.0e-8)
            + 2.0 * torch.log(sigma + 1.0e-8)
            + math.log(2.0 * math.pi)
        ).sum(dim=-1, keepdim=True)
        entropy = (
            0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sigma + 1.0e-8)
        ).sum(dim=-1, keepdim=True)
        return mu, sigma, logp, entropy, aux_preds
