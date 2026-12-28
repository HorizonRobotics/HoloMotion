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

import torch.nn.functional as F
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
from torch.distributions import Normal
from pathlib import Path
from tensordict import TensorDict
import copy
import math
import torch.nn as nn
import torch
from holomotion.src.models.layers.assembly import TensorDictAssembler
from holomotion.src.models.layers.assembly import _clone_module_for_cpu_export
from holomotion.src.models.policies.ppo.onnx import PPOTFActorOnnxModule
from holomotion.src.models.policies.ppo.onnx import PPOTFWoKVCacheActorOnnxModule
from holomotion.src.models.policies.ppo.actors import PPOActor

class PPOTFActor(PPOActor):
    """Transformer-based PPO actor wrapper compatible with PPOActor interface.

    - Uses a registered Transformer/MoE backbone as actor_module
    - Provides KV-cache controls
    - Uses model-predicted diagonal std for distribution
    """

    def __init__(
        self,
        obs_schema: dict | None,
        module_config_dict: dict,
        num_actions: int,
        init_noise_std: float,
        *,
        obs_example: dict | None = None,
    ):
        super().__init__(
            obs_schema=obs_schema,
            module_config_dict=module_config_dict,
            num_actions=num_actions,
            init_noise_std=init_noise_std,
            obs_example=obs_example,
        )
        # Ensure initial std is strictly inside [min_sigma, max_sigma] to avoid boundary saturation
        init_std_val = float(init_noise_std)
        if not (self.min_sigma < init_std_val < self.max_sigma):
            # Expand bounds conservatively if needed
            if init_std_val >= self.max_sigma:
                self.max_sigma = max(self.max_sigma, init_std_val * 2.0)
            if init_std_val <= self.min_sigma:
                self.min_sigma = min(self.min_sigma, init_std_val * 0.1)
        aux_cfg = module_config_dict.get("aux_state_pred", {})
        self.aux_state_pred_enabled = bool(aux_cfg.get("enabled", False))
        aux_cmd_cfg = module_config_dict.get("aux_router_command_recon", {})
        self.aux_router_command_recon_enabled = bool(
            aux_cmd_cfg.get("enabled", False)
        )
        aux_switch_cfg = module_config_dict.get(
            "aux_router_switch_penalty", {}
        )
        self.aux_router_switch_penalty_enabled = bool(
            aux_switch_cfg.get("enabled", False)
        )
        aux_router_future_cfg = module_config_dict.get(
            "aux_router_future_recon", {}
        )
        self.aux_router_future_recon_enabled = bool(
            aux_router_future_cfg.get("enabled", False)
        )
        self.aux_router_future_recon_assembler: TensorDictAssembler | None = (
            None
        )

    def _sigma_from_params(self) -> torch.Tensor:
        # Prefer log-std if present; otherwise use softplus(linear) for positivity
        if hasattr(self, "log_std"):
            return torch.exp(self.log_std)
        return F.softplus(self.std)

    def reset_kv_cache(self, num_envs: int, device):
        if hasattr(self.actor_module, "reset_kv_cache"):
            self.actor_module.reset_kv_cache(num_envs, device)

    def clear_env_cache(self, env_ids: torch.Tensor):
        if hasattr(self.actor_module, "clear_env_cache"):
            self.actor_module.clear_env_cache(env_ids)

    def onnx_past_key_values_shape(
        self, *, batch_size: int = 1
    ) -> tuple[int, int, int, int, int, int]:
        num_kv_layers = int(
            getattr(
                self.actor_module, "onnx_kv_layers", self.actor_module.n_layers
            )
        )
        return (
            num_kv_layers,
            2,
            int(batch_size),
            int(self.actor_module.max_ctx_len),
            int(self.actor_module.n_kv_heads),
            int(self.actor_module.head_dim),
        )

    def onnx_moe_layer_indices(self) -> list[int]:
        layers = getattr(self.actor_module, "layers", None)
        if layers is None:
            return []
        return [
            layer_idx
            for layer_idx, layer in enumerate(layers)
            if isinstance(layer, GroupedMoEBlock)
        ]

    def onnx_routing_output_names(self) -> list[str]:
        output_names: list[str] = []
        for layer_idx in self.onnx_moe_layer_indices():
            output_names.extend(
                [
                    f"moe_layer_{layer_idx}_expert_indices",
                    f"moe_layer_{layer_idx}_expert_logits",
                ]
            )
        return output_names

    def _maybe_update_aux_router_future_recon_norm(
        self,
        obs_td: TensorDict,
        *,
        update: bool,
    ) -> None:
        if (
            not update
            or not self.aux_router_future_recon_enabled
            or self.aux_router_future_recon_assembler is None
        ):
            return
        future_target = self.aux_router_future_recon_assembler(obs_td)
        self.actor_module.update_aux_router_future_recon_normalizer(
            future_target
        )

    def export_onnx(
        self,
        onnx_path: str | Path,
        *,
        opset_version: int = 17,
        use_kv_cache: bool = True,
    ) -> str:
        export_path = Path(onnx_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)

        if hasattr(self.actor_module, "clear_router_distribution_cache"):
            self.actor_module.clear_router_distribution_cache()
        actor_module = _clone_module_for_cpu_export(self.actor_module)
        if self.obs_norm_enabled:
            obs_normalizer = _clone_module_for_cpu_export(self.obs_normalizer)
        else:
            obs_normalizer = nn.Identity()

        obs = torch.zeros(
            1, self.flat_obs_dim, device="cpu", dtype=torch.float32
        )
        if use_kv_cache:
            exporter = PPOTFActorOnnxModule(
                actor_module=actor_module,
                obs_normalizer=obs_normalizer,
                obs_norm_enabled=self.obs_norm_enabled,
                obs_norm_clip=self.obs_norm_clip
                if self.obs_norm_enabled
                else 0.0,
            ).to("cpu")
            exporter.eval()

            cache_shape = self.onnx_past_key_values_shape(batch_size=1)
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
        else:
            exporter = PPOTFWoKVCacheActorOnnxModule(
                actor_module=actor_module,
                obs_normalizer=obs_normalizer,
                obs_norm_enabled=self.obs_norm_enabled,
                obs_norm_clip=self.obs_norm_clip
                if self.obs_norm_enabled
                else 0.0,
            ).to("cpu")
            exporter.eval()
            obs = torch.zeros(
                1, 32, self.flat_obs_dim, device="cpu", dtype=torch.float32
            )

            torch.onnx.export(
                exporter,
                (obs,),
                str(export_path),
                export_params=True,
                opset_version=opset_version,
                verbose=False,
                dynamo=False,
                input_names=["obs"],
                output_names=["actions"],
            )
        return str(export_path)

    def update_distribution(self, actor_obs):
        """Distribution using TransformerDecoderPolicy single-step mu + learnable log-std.

        Args:
            actor_obs: [B, D] normalized obs
        """
        mu = self.actor_module.single_step_mu(actor_obs)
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
        forward_chunk_size: int = 0,
        past_key_values: torch.Tensor | None = None,
        current_pos: torch.Tensor | None = None,
    ) -> TensorDict | tuple[torch.Tensor, torch.Tensor]:
        """TensorDict-first forward for PPOTFActor.

        Modes:
        - "sampling" / "logp" / "inference": single-step policy with KV-cache-aware
          mean prediction via `actor_module.single_step_mu`.
        - "sequence_logp": sequence log-prob evaluation with attention mask support.
        """
        if past_key_values is not None:
            if isinstance(obs_td, TensorDict):
                if self.assembler is None:
                    raise ValueError(
                        "PPOTFActor requires obs_schema/assembler for ONNX cache path."
                    )
                actor_obs = self.assembler(obs_td)
            else:
                actor_obs = obs_td
            return self.actor_module(
                actor_obs,
                past_key_values=past_key_values,
                current_pos=current_pos,
            )
        if mode == "sequence_logp":
            if not isinstance(obs_td, TensorDict):
                raise ValueError(
                    "PPOTFActor.forward(mode='sequence_logp') expects TensorDict input."
                )
            if obs_td.batch_dims != 2:
                raise ValueError(
                    "PPOTFActor.forward(mode='sequence_logp') expects TensorDict with "
                    f"batch_dims=2 [B, T], got batch_size={tuple(obs_td.batch_size)}"
                )
            if self.assembler is None:
                raise ValueError(
                    "PPOTFActor requires obs_schema to assemble sequence observations."
                )
            if actions is None:
                raise ValueError(
                    "actions must be provided when mode='sequence_logp'"
                )

            b, t = int(obs_td.batch_size[0]), int(obs_td.batch_size[1])
            flat_td = obs_td.flatten(0, 1)
            actor_obs_flat = self.assembler(flat_td)
            update = bool(update_obs_norm)
            for fn in self.actor_obs_transforms:
                actor_obs_flat = fn(actor_obs_flat, update)
            self._maybe_update_aux_router_future_recon_norm(
                flat_td, update=update
            )
            actor_obs_seq = actor_obs_flat.reshape(b, t, -1)

            if actor_obs_seq.ndim != 3:
                raise ValueError(
                    "PPOTFActor forward(mode='sequence_logp') expects actor_obs "
                    f"with shape [B, T, D], got {actor_obs_seq.shape}"
                )
            mu, sigma, logp, entropy, aux_preds = self.sequence_forward_logp(
                actor_obs_seq, actions, attn_mask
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
                if "router_future_recon" in aux_preds:
                    td.set(
                        "aux_router_future_recon",
                        aux_preds["router_future_recon"],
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
            raise ValueError("PPOTFActor.forward expects TensorDict input.")
        if self.assembler is None:
            raise ValueError(
                "Flat-tensor actor module requires obs_schema in PPOTFActor init."
            )

        td = obs_td.clone(recurse=False)
        actor_obs = self.assembler(obs_td)
        update = bool(update_obs_norm)
        for fn in self.actor_obs_transforms:
            actor_obs = fn(actor_obs, update)
        self._maybe_update_aux_router_future_recon_norm(obs_td, update=update)

        if (
            int(forward_chunk_size) > 0
            and int(actor_obs.shape[0]) > int(forward_chunk_size)
            and hasattr(self.actor_module, "single_step_mu_chunked")
        ):
            mu = self.actor_module.single_step_mu_chunked(
                actor_obs, int(forward_chunk_size)
            )
        elif hasattr(self.actor_module, "single_step_mu"):
            mu = self.actor_module.single_step_mu(actor_obs)
        else:
            mu = self.actor_module(actor_obs)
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

    def sequence_forward_logp(
        self,
        obs_seq: torch.Tensor,
        actions: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor] | None,
    ]:
        """Sequence log-prob path with learnable per-action log-std.

        Args:
            obs_seq: [B, T, D]
            actions: [B, T, A]
            attn_mask: [B, T, T] boolean (True if attend allowed)

        Returns:
            mu: [B, T, A], sigma: [B, T, A], logp: [B, T, 1], entropy: [B, T, 1]
        """
        aux_preds = None
        aux_router_future_recon_enabled = bool(
            getattr(self, "aux_router_future_recon_enabled", False)
        )
        need_pre_moe_aux = self.aux_state_pred_enabled
        need_router_features = (
            self.aux_router_command_recon_enabled
            or self.aux_router_switch_penalty_enabled
        )
        need_router_aux = (
            need_router_features or aux_router_future_recon_enabled
        )
        need_ref_aux_hidden = bool(
            (need_pre_moe_aux or aux_router_future_recon_enabled)
            and getattr(
                self.actor_module, "supports_explicit_ref_aux_hidden", False
            )
        )
        if need_pre_moe_aux and need_router_aux:
            sequence_mu_kwargs = {
                "attn_mask": attn_mask,
                "return_pre_moe_hidden": True,
                "return_router_features": need_router_features,
                "return_router_temporal_features": self.aux_router_switch_penalty_enabled,
            }
            if need_ref_aux_hidden:
                sequence_mu_kwargs["return_ref_aux_hidden"] = True
            actor_outputs = self.actor_module.sequence_mu(
                obs_seq,
                **sequence_mu_kwargs,
            )
            output_parts = list(actor_outputs)
            mu = output_parts.pop(0)
            pre_moe_hidden = output_parts.pop(0)
            ref_aux_hidden = (
                output_parts.pop(0) if need_ref_aux_hidden else None
            )
            router_features = (
                output_parts.pop(0) if need_router_features else None
            )
            router_temporal_features = (
                output_parts.pop(0)
                if self.aux_router_switch_penalty_enabled
                else None
            )
            aux_preds = self.actor_module.predict_aux_from_pre_moe(
                pre_moe_hidden,
                ref_aux_hidden=ref_aux_hidden if need_ref_aux_hidden else None,
            )
            if router_features is not None:
                aux_preds["router_features"] = router_features
            if router_temporal_features is not None:
                aux_preds["router_temporal_features"] = (
                    router_temporal_features
                )
            if self.aux_router_command_recon_enabled:
                aux_preds["router_command_recon"] = (
                    self.actor_module.predict_aux_router_command_from_router_features(
                        router_features
                    )
                )
            if aux_router_future_recon_enabled:
                aux_preds["router_future_recon"] = (
                    self.actor_module.predict_aux_router_future_recon_from_router_hidden(
                        ref_aux_hidden
                    )
                )
        elif need_pre_moe_aux:
            sequence_mu_kwargs = {
                "attn_mask": attn_mask,
                "return_pre_moe_hidden": True,
            }
            if need_ref_aux_hidden:
                sequence_mu_kwargs["return_ref_aux_hidden"] = True
            actor_outputs = self.actor_module.sequence_mu(
                obs_seq,
                **sequence_mu_kwargs,
            )
            if need_ref_aux_hidden:
                mu, pre_moe_hidden, ref_aux_hidden = actor_outputs
            else:
                mu, pre_moe_hidden = actor_outputs
            aux_preds = self.actor_module.predict_aux_from_pre_moe(
                pre_moe_hidden,
                ref_aux_hidden=ref_aux_hidden if need_ref_aux_hidden else None,
            )
        elif need_router_aux:
            sequence_mu_kwargs = {
                "attn_mask": attn_mask,
                "return_router_features": need_router_features,
                "return_router_temporal_features": self.aux_router_switch_penalty_enabled,
            }
            if need_ref_aux_hidden:
                sequence_mu_kwargs["return_ref_aux_hidden"] = True
            actor_outputs = self.actor_module.sequence_mu(
                obs_seq,
                **sequence_mu_kwargs,
            )
            output_parts = list(actor_outputs)
            mu = output_parts.pop(0)
            ref_aux_hidden = (
                output_parts.pop(0) if need_ref_aux_hidden else None
            )
            router_features = (
                output_parts.pop(0) if need_router_features else None
            )
            router_temporal_features = (
                output_parts.pop(0)
                if self.aux_router_switch_penalty_enabled
                else None
            )
            aux_preds = {}
            if router_features is not None:
                aux_preds["router_features"] = router_features
            if router_temporal_features is not None:
                aux_preds["router_temporal_features"] = (
                    router_temporal_features
                )
            if self.aux_router_command_recon_enabled:
                aux_preds["router_command_recon"] = (
                    self.actor_module.predict_aux_router_command_from_router_features(
                        router_features
                    )
                )
            if aux_router_future_recon_enabled:
                aux_preds["router_future_recon"] = (
                    self.actor_module.predict_aux_router_future_recon_from_router_hidden(
                        ref_aux_hidden
                    )
                )
        else:
            mu = self.actor_module.sequence_mu(obs_seq, attn_mask=attn_mask)
        # Match sampling-time clamping for stability and consistent KL/log-prob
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


class PPOTFRefRouterActor(PPOTFActor):
    @staticmethod
    def _leaf_obs_name(term: str) -> str:
        return str(term).rsplit("/", maxsplit=1)[-1]

    @classmethod
    def _infer_flat_term_dim(
        cls,
        *,
        obs_example: TensorDict,
        term: str,
        seq_len: int,
    ) -> int:
        tensor = TensorDictAssembler._get_from_data(obs_example, str(term))
        if tensor is None:
            raise KeyError(
                f"Missing obs term '{term}' in obs_example while inferring "
                "reference-router feature indices."
            )
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"Obs term '{term}' must be a torch.Tensor, got {type(tensor)}."
            )
        if tensor.ndim == 2:
            if seq_len != 1:
                raise ValueError(
                    f"Obs term '{term}' expected seq_len={seq_len} but tensor "
                    f"is 2D with shape {tuple(tensor.shape)}."
                )
            return int(tensor.shape[-1])
        if tensor.ndim == 3:
            if int(tensor.shape[1]) != seq_len:
                raise ValueError(
                    f"Obs term '{term}' seq_len mismatch: expected {seq_len}, "
                    f"got {int(tensor.shape[1])}."
                )
            return int(tensor.shape[1] * tensor.shape[-1])
        raise ValueError(
            f"Obs term '{term}' tensor ndim must be 2 or 3, got {tensor.ndim}."
        )

    @classmethod
    def infer_router_feature_indices(
        cls,
        obs_schema: dict,
        obs_example: TensorDict,
        router_obs_terms=None,
    ) -> list[int]:
        if not isinstance(obs_example, TensorDict):
            raise ValueError(
                "PPOTFRefRouterActor requires TensorDict obs_example."
            )

        router_term_names = None
        requested_router_terms: list[str] = []
        if router_obs_terms is not None:
            requested_router_terms = [str(term) for term in router_obs_terms]
            if len(requested_router_terms) == 0:
                raise ValueError(
                    "PPOTFRefRouterActor received an empty router_obs_terms "
                    "whitelist."
                )
            router_term_names = set(requested_router_terms)
            router_term_names.update(
                cls._leaf_obs_name(term) for term in requested_router_terms
            )
        router_feature_indices: list[int] = []
        offset = 0
        for _, seq_cfg in obs_schema.items():
            if not isinstance(seq_cfg, dict):
                continue
            seq_len = int(seq_cfg.get("seq_len", 1))
            for term in seq_cfg.get("terms", []):
                term_str = str(term)
                flat_dim = cls._infer_flat_term_dim(
                    obs_example=obs_example,
                    term=term_str,
                    seq_len=seq_len,
                )
                leaf_name = cls._leaf_obs_name(term_str)
                if router_term_names is None:
                    include_router_term = leaf_name.startswith("actor_ref_")
                else:
                    include_router_term = (
                        term_str in router_term_names
                        or leaf_name in router_term_names
                    )
                if include_router_term:
                    router_feature_indices.extend(
                        range(offset, offset + flat_dim)
                    )
                offset += flat_dim

        if len(router_feature_indices) == 0:
            if router_term_names is None:
                raise ValueError(
                    "PPOTFRefRouterActor could not infer any actor_ref_* "
                    "features from obs_schema."
                )
            raise ValueError(
                "PPOTFRefRouterActor could not match any configured "
                f"router_obs_terms in obs_schema: {requested_router_terms}"
            )
        return router_feature_indices

    def __init__(
        self,
        obs_schema: dict | None,
        module_config_dict: dict,
        num_actions: int,
        init_noise_std: float,
        *,
        obs_example: dict | None = None,
    ):
        if obs_schema is None:
            raise ValueError(
                "PPOTFRefRouterActor requires non-empty obs_schema."
            )
        if obs_example is None:
            raise ValueError("PPOTFRefRouterActor requires obs_example.")
        if bool(module_config_dict.get("use_future_cross_attn", False)):
            raise ValueError(
                "PPOTFRefRouterActor does not support use_future_cross_attn=True."
            )

        actor_module_cfg = copy.deepcopy(module_config_dict)
        aux_future_cfg = actor_module_cfg.get("aux_router_future_recon", {})
        if bool(aux_future_cfg.get("enabled", False)):
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicy does not support "
                "aux_router_future_recon."
            )
        router_feature_indices = self.infer_router_feature_indices(
            obs_schema,
            obs_example,
            router_obs_terms=actor_module_cfg.get("router_obs_terms", None),
        )
        actor_module_cfg["router_input_dim"] = int(len(router_feature_indices))
        actor_module_cfg["router_feature_indices"] = list(
            router_feature_indices
        )
        if "router_embed_mlp_hidden" not in actor_module_cfg:
            actor_module_cfg["router_embed_mlp_hidden"] = int(
                actor_module_cfg.get("obs_embed_mlp_hidden", 1024)
            )

        super().__init__(
            obs_schema=obs_schema,
            module_config_dict=actor_module_cfg,
            num_actions=num_actions,
            init_noise_std=init_noise_std,
            obs_example=obs_example,
        )
        self.router_feature_indices = list(router_feature_indices)


class PPOTFRefRouterSeqActor(PPOTFActor):
    REQUIRED_CURRENT_REF_TERMS = (
        "actor_ref_gravity_projection_cur",
        "actor_ref_base_linvel_cur",
        "actor_ref_base_angvel_cur",
        "actor_ref_dof_pos_cur",
        "actor_ref_root_height_cur",
    )
    REQUIRED_FUTURE_REF_TERMS = (
        "actor_ref_gravity_projection_fut",
        "actor_ref_base_linvel_fut",
        "actor_ref_base_angvel_fut",
        "actor_ref_dof_pos_fut",
        "actor_ref_root_height_fut",
    )
    SUPPORTED_AUX_WEIGHT_NAMES = {
        "w_base_lin_vel",
        "w_keybody_contact",
        "w_ref_keybody_rel_pos",
        "w_robot_keybody_rel_pos",
    }

    @staticmethod
    def _leaf_obs_name(term: str) -> str:
        return str(term).rsplit("/", maxsplit=1)[-1]

    @classmethod
    def _infer_flat_term_dim(
        cls,
        *,
        obs_example: TensorDict,
        term: str,
        seq_len: int,
    ) -> int:
        tensor = TensorDictAssembler._get_from_data(obs_example, str(term))
        if tensor is None:
            raise KeyError(
                f"Missing obs term '{term}' in obs_example while inferring shared ref partitions."
            )
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"Obs term '{term}' must be a torch.Tensor, got {type(tensor)}."
            )
        if tensor.ndim == 2:
            if seq_len != 1:
                raise ValueError(
                    f"Obs term '{term}' expected seq_len={seq_len} but tensor "
                    f"is 2D with shape {tuple(tensor.shape)}."
                )
            return int(tensor.shape[-1])
        if tensor.ndim == 3:
            if int(tensor.shape[1]) != seq_len:
                raise ValueError(
                    f"Obs term '{term}' seq_len mismatch: expected {seq_len}, "
                    f"got {int(tensor.shape[1])}."
                )
            return int(tensor.shape[-1])
        raise ValueError(
            f"Obs term '{term}' tensor ndim must be 2 or 3, got {tensor.ndim}."
        )

    @classmethod
    def _validate_v2_aux_config(cls, module_config_dict: dict) -> None:
        aux_cmd_cfg = module_config_dict.get("aux_router_command_recon", {})
        if bool(aux_cmd_cfg.get("enabled", False)):
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 does not support "
                "aux_router_command_recon."
            )
        aux_cfg = module_config_dict.get("aux_state_pred", {})
        if not bool(aux_cfg.get("enabled", False)):
            return
        for key, value in aux_cfg.items():
            if not str(key).startswith("w_"):
                continue
            if float(value) <= 0.0:
                continue
            if str(key) not in cls.SUPPORTED_AUX_WEIGHT_NAMES:
                raise ValueError(
                    "ReferenceRoutedGroupedMoETransformerPolicyV2 only supports "
                    "aux_state_pred weights for "
                    "base_lin_vel, keybody_contact, ref_keybody_rel_pos, and "
                    "robot_keybody_rel_pos. Unsupported weight: "
                    f"{key}."
                )

    @classmethod
    def _build_aux_router_future_recon_schema(
        cls, obs_schema: dict
    ) -> dict[str, dict]:
        required_terms = set(cls.REQUIRED_FUTURE_REF_TERMS)
        matched_terms: set[str] = set()
        future_schema: dict[str, dict] = {}

        for group_name, seq_cfg in obs_schema.items():
            if not isinstance(seq_cfg, dict):
                continue
            terms = [
                str(term)
                for term in seq_cfg.get("terms", [])
                if cls._leaf_obs_name(str(term)) in required_terms
            ]
            if len(terms) == 0:
                continue
            next_seq_cfg = dict(seq_cfg)
            next_seq_cfg["terms"] = terms
            future_schema[str(group_name)] = next_seq_cfg
            matched_terms.update(cls._leaf_obs_name(term) for term in terms)

        missing_terms = sorted(required_terms.difference(matched_terms))
        if missing_terms:
            raise ValueError(
                "PPOTFRefRouterSeqActor could not infer all future ref terms "
                "for aux_router_future_recon. Missing: "
                + ", ".join(missing_terms)
            )
        return future_schema

    @classmethod
    def _prepare_aux_router_future_recon(
        cls,
        *,
        actor_module_cfg: dict,
        obs_schema: dict,
        obs_example: TensorDict,
    ) -> TensorDictAssembler | None:
        aux_future_cfg = copy.deepcopy(
            actor_module_cfg.get("aux_router_future_recon", {})
        )
        if not bool(aux_future_cfg.get("enabled", False)):
            actor_module_cfg["aux_router_future_recon"] = aux_future_cfg
            return None

        future_schema = cls._build_aux_router_future_recon_schema(obs_schema)
        future_assembler = TensorDictAssembler(
            future_schema, output_mode="flat"
        )
        aux_future_cfg["output_dim"] = int(
            future_assembler.infer_output_dim(obs_example)
        )
        actor_module_cfg["aux_router_future_recon"] = aux_future_cfg
        return future_assembler

    @classmethod
    def _infer_shared_ref_layout(
        cls,
        obs_schema: dict,
        obs_example: TensorDict,
    ) -> dict[str, int | list[int] | list[tuple[int, int, int]]]:
        if not isinstance(obs_example, TensorDict):
            raise ValueError(
                "PPOTFRefRouterSeqActor requires TensorDict obs_example."
            )

        required_cur = set(cls.REQUIRED_CURRENT_REF_TERMS)
        required_fut = set(cls.REQUIRED_FUTURE_REF_TERMS)
        found_cur: dict[str, tuple[int, int]] = {}
        found_fut: dict[str, tuple[int, int, int]] = {}
        state_indices: list[int] = []
        ref_cur_indices: list[int] = []
        offset = 0
        ref_fut_seq_len: int | None = None

        for _, seq_cfg in obs_schema.items():
            if not isinstance(seq_cfg, dict):
                continue
            seq_len = int(seq_cfg.get("seq_len", 1))
            for term in seq_cfg.get("terms", []):
                term_str = str(term)
                leaf_name = cls._leaf_obs_name(term_str)
                flat_term_dim = cls._infer_flat_term_dim(
                    obs_example=obs_example,
                    term=term_str,
                    seq_len=seq_len,
                )
                flat_span = int(seq_len * flat_term_dim)
                term_range = list(range(offset, offset + flat_span))

                if leaf_name in required_cur:
                    if seq_len != 1:
                        raise ValueError(
                            "current ref term "
                            f"'{leaf_name}' must have seq_len=1, got {seq_len}."
                        )
                    if leaf_name in found_cur:
                        raise ValueError(
                            f"duplicate current ref term '{leaf_name}' in obs_schema."
                        )
                    found_cur[leaf_name] = (offset, flat_term_dim)
                    ref_cur_indices.extend(term_range)
                elif leaf_name in required_fut:
                    if leaf_name in found_fut:
                        raise ValueError(
                            f"duplicate future ref term '{leaf_name}' in obs_schema."
                        )
                    if ref_fut_seq_len is None:
                        ref_fut_seq_len = seq_len
                    elif ref_fut_seq_len != seq_len:
                        raise ValueError(
                            "future ref terms must share one seq_len, got "
                            f"{ref_fut_seq_len} and {seq_len}."
                        )
                    found_fut[leaf_name] = (
                        offset,
                        offset + flat_span,
                        flat_term_dim,
                    )
                else:
                    state_indices.extend(term_range)

                offset += flat_span

        missing_cur = sorted(required_cur.difference(found_cur.keys()))
        if missing_cur:
            raise ValueError(
                "missing required current ref term(s): "
                + ", ".join(missing_cur)
            )
        missing_fut = sorted(required_fut.difference(found_fut.keys()))
        if missing_fut:
            raise ValueError(
                "missing required future ref term(s): "
                + ", ".join(missing_fut)
            )
        if ref_fut_seq_len is None or ref_fut_seq_len <= 0:
            raise ValueError(
                "missing required future ref terms in obs_schema."
            )
        if len(state_indices) == 0:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 requires at least "
                "one non-reference actor state feature."
            )

        ordered_fut_slices = [
            found_fut[leaf_name] for leaf_name in cls.REQUIRED_FUTURE_REF_TERMS
        ]
        return {
            "full_obs_input_dim": int(offset),
            "state_obs_input_dim": int(len(state_indices)),
            "ref_cur_token_dim": int(len(ref_cur_indices)),
            "ref_fut_token_dim": int(
                sum(end - start for start, end, _ in ordered_fut_slices)
                // ref_fut_seq_len
            ),
            "ref_fut_seq_len": int(ref_fut_seq_len),
            "state_feature_indices": state_indices,
            "ref_cur_feature_indices": ref_cur_indices,
            "ref_fut_slices": ordered_fut_slices,
        }

    def __init__(
        self,
        obs_schema: dict | None,
        module_config_dict: dict,
        num_actions: int,
        init_noise_std: float,
        *,
        obs_example: dict | None = None,
    ):
        if obs_schema is None:
            raise ValueError(
                "PPOTFRefRouterSeqActor requires non-empty obs_schema."
            )
        if obs_example is None:
            raise ValueError("PPOTFRefRouterSeqActor requires obs_example.")
        if bool(module_config_dict.get("use_future_cross_attn", False)):
            raise ValueError(
                "PPOTFRefRouterSeqActor does not support use_future_cross_attn=True."
            )
        self._validate_v2_aux_config(module_config_dict)
        inferred_layout = self._infer_shared_ref_layout(
            obs_schema, obs_example
        )

        actor_module_cfg = copy.deepcopy(module_config_dict)
        actor_module_cfg["input_dim_override"] = int(
            inferred_layout["state_obs_input_dim"]
        )
        actor_module_cfg["state_obs_input_dim"] = int(
            inferred_layout["state_obs_input_dim"]
        )
        actor_module_cfg["ref_cur_token_dim"] = int(
            inferred_layout["ref_cur_token_dim"]
        )
        actor_module_cfg["ref_fut_token_dim"] = int(
            inferred_layout["ref_fut_token_dim"]
        )
        actor_module_cfg["ref_fut_seq_len"] = int(
            inferred_layout["ref_fut_seq_len"]
        )
        actor_module_cfg["state_feature_indices"] = list(
            inferred_layout["state_feature_indices"]
        )
        actor_module_cfg["ref_cur_feature_indices"] = list(
            inferred_layout["ref_cur_feature_indices"]
        )
        actor_module_cfg["ref_fut_slices"] = [
            list(item) for item in inferred_layout["ref_fut_slices"]
        ]
        actor_module_cfg.pop("router_hist_obs_schema", None)
        actor_module_cfg.pop("router_fut_obs_schema", None)

        super().__init__(
            obs_schema=obs_schema,
            module_config_dict=actor_module_cfg,
            num_actions=num_actions,
            init_noise_std=init_noise_std,
            obs_example=obs_example,
        )
        self.full_obs_input_dim = int(inferred_layout["full_obs_input_dim"])
        self.state_obs_input_dim = int(inferred_layout["state_obs_input_dim"])
        self.ref_cur_token_dim = int(inferred_layout["ref_cur_token_dim"])
        self.ref_fut_token_dim = int(inferred_layout["ref_fut_token_dim"])
        self.ref_fut_seq_len = int(inferred_layout["ref_fut_seq_len"])
        self.state_feature_indices = list(
            inferred_layout["state_feature_indices"]
        )
        self.ref_cur_feature_indices = list(
            inferred_layout["ref_cur_feature_indices"]
        )
        self.ref_fut_slices = [
            tuple(int(v) for v in item)
            for item in inferred_layout["ref_fut_slices"]
        ]


class PPOTFRefRouterV3Actor(PPOTFRefRouterSeqActor):
    def __init__(
        self,
        obs_schema: dict | None,
        module_config_dict: dict,
        num_actions: int,
        init_noise_std: float,
        *,
        obs_example: dict | None = None,
    ):
        if obs_schema is None:
            raise ValueError(
                "PPOTFRefRouterV3Actor requires non-empty obs_schema."
            )
        if obs_example is None:
            raise ValueError("PPOTFRefRouterV3Actor requires obs_example.")
        if bool(module_config_dict.get("use_future_cross_attn", False)):
            raise ValueError(
                "PPOTFRefRouterV3Actor does not support use_future_cross_attn=True."
            )
        self._validate_v2_aux_config(module_config_dict)
        inferred_layout = self._infer_shared_ref_layout(
            obs_schema, obs_example
        )

        actor_module_cfg = copy.deepcopy(module_config_dict)
        actor_module_cfg["state_obs_input_dim"] = int(
            inferred_layout["state_obs_input_dim"]
        )
        actor_module_cfg["ref_cur_token_dim"] = int(
            inferred_layout["ref_cur_token_dim"]
        )
        actor_module_cfg["ref_fut_token_dim"] = int(
            inferred_layout["ref_fut_token_dim"]
        )
        actor_module_cfg["ref_fut_seq_len"] = int(
            inferred_layout["ref_fut_seq_len"]
        )
        actor_module_cfg["state_feature_indices"] = list(
            inferred_layout["state_feature_indices"]
        )
        actor_module_cfg["ref_cur_feature_indices"] = list(
            inferred_layout["ref_cur_feature_indices"]
        )
        actor_module_cfg["ref_fut_slices"] = [
            list(item) for item in inferred_layout["ref_fut_slices"]
        ]
        actor_module_cfg.pop("router_hist_obs_schema", None)
        actor_module_cfg.pop("router_fut_obs_schema", None)
        future_recon_assembler = self._prepare_aux_router_future_recon(
            actor_module_cfg=actor_module_cfg,
            obs_schema=obs_schema,
            obs_example=obs_example,
        )

        PPOTFActor.__init__(
            self,
            obs_schema=obs_schema,
            module_config_dict=actor_module_cfg,
            num_actions=num_actions,
            init_noise_std=init_noise_std,
            obs_example=obs_example,
        )
        self.full_obs_input_dim = int(inferred_layout["full_obs_input_dim"])
        self.state_obs_input_dim = int(inferred_layout["state_obs_input_dim"])
        self.ref_cur_token_dim = int(inferred_layout["ref_cur_token_dim"])
        self.ref_fut_token_dim = int(inferred_layout["ref_fut_token_dim"])
        self.ref_fut_seq_len = int(inferred_layout["ref_fut_seq_len"])
        self.state_feature_indices = list(
            inferred_layout["state_feature_indices"]
        )
        self.ref_cur_feature_indices = list(
            inferred_layout["ref_cur_feature_indices"]
        )
        self.ref_fut_slices = [
            tuple(int(v) for v in item)
            for item in inferred_layout["ref_fut_slices"]
        ]
        self.aux_router_future_recon_assembler = future_recon_assembler
