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

from holomotion.src.models.layers.mlp import ConvMLP, MLP
from holomotion.src.models.layers.normalization import EmpiricalNormalization
from holomotion.src.models.registry import resolve_network_class
from torch.distributions import Normal
from pathlib import Path
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from loguru import logger
import torch.nn as nn
import torch
from holomotion.src.models.layers.assembly import TensorDictAssembler
from holomotion.src.models.layers.assembly import _clone_module_for_cpu_export
from holomotion.src.models.policies.ppo.onnx import PPOActorOnnxModule

class PPOActor(TensorDictModuleBase):
    def __init__(
        self,
        obs_schema: dict | None,
        module_config_dict: dict,
        num_actions: int,
        init_noise_std: float,
        *,
        obs_example: dict | None = None,
    ):
        super(PPOActor, self).__init__()

        self.use_logvar = module_config_dict.get("use_logvar", False)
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

        module_config_dict = self._process_module_config(
            module_config_dict,
            num_actions,
        )

        self.actor_net_type = module_config_dict.get("type", "MLP")

        logger.info(f"actor_net_type: {self.actor_net_type}")

        actor_net_class = resolve_network_class(self.actor_net_type)

        if actor_net_class is MLP and obs_schema is None:
            raise ValueError(
                "PPOActor(Mlp) requires obs_schema so the agent module can assemble"
                "TensorDict observations into a flat tensor."
            )

        if obs_schema is not None:
            output_mode = "seq" if actor_net_class is ConvMLP else "flat"
            self.assembler = TensorDictAssembler(
                obs_schema, output_mode=output_mode
            )
            if obs_example is not None:
                self.assembler.infer_output_dim(obs_example)
            if self.assembler.output_dim is None:
                raise ValueError(
                    "TensorDictAssembler could not infer output_dim"
                )
            input_dim_for_net = int(self.assembler.output_dim)
        else:
            raise ValueError("obs_schema can't be None!")

        actor_in_keys: list[str] = []
        for _, seq_cfg in obs_schema.items():
            if not isinstance(seq_cfg, dict):
                continue
            for term in seq_cfg.get("terms", []):
                actor_in_keys.append(str(term))
        self.in_keys = actor_in_keys
        self.out_keys = [
            "actions",
            "actions_log_prob",
            "mu",
            "sigma",
            "entropy",
        ]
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
            self.actor_module = actor_net_class(
                input_dim=input_dim_for_net,
                output_dim=int(module_config_dict["output_dim"]),
                module_config_dict=module_config_dict,
            )
        else:
            raise ValueError("Obs example can't be None!")

        if "output_head_init_scale" in module_config_dict:
            output_head_init_scale = float(
                module_config_dict["output_head_init_scale"]
            )
            if output_head_init_scale <= 0.0:
                raise ValueError("output_head_init_scale must be > 0.")
            output_head = self.actor_module.output_head
            if not isinstance(output_head, nn.Linear):
                raise ValueError(
                    "output_head_init_scale requires actor_module.output_head to be nn.Linear."
                )
            with torch.no_grad():
                output_head.weight.mul_(output_head_init_scale)
                if output_head.bias is not None:
                    output_head.bias.mul_(output_head_init_scale)

        self._actor_schema_module = bool(
            getattr(self.actor_module, "proprio_assembler", None)
        )
        self.fix_sigma = module_config_dict.get("fix_sigma", False)
        self.max_sigma = module_config_dict.get("max_sigma", 1.0)
        self.min_sigma = module_config_dict.get("min_sigma", 0.1)

        if "noise_std_type" in module_config_dict:
            self.noise_std_type = str(
                module_config_dict["noise_std_type"]
            ).lower()
        elif self.use_logvar:
            self.noise_std_type = "log"
        else:
            self.noise_std_type = "scalar"

        # Action noise parameters (kept outside nets so optimizer updates them)
        if self.noise_std_type == "log":
            logger.info("Using log-std parameterization for action noise")
            self.log_std = nn.Parameter(
                torch.log(torch.ones(num_actions) * init_noise_std)
            )
            if self.fix_sigma:
                self.log_std.requires_grad = False
        else:  # scalar (default)
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
            if self.fix_sigma:
                self.std.requires_grad = False
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False
        self.actor_obs_transforms: list[callable] = []
        if self.obs_norm_enabled:
            self.actor_obs_transforms.append(self._normalize_actor_obs)

    def _process_module_config(self, module_config_dict, num_actions):
        if module_config_dict.get("output_schema", None) is not None:
            raise ValueError(
                "PPOActor no longer supports module_config_dict.output_schema. "
                "Use scalar module_config_dict.output_dim instead."
            )

        # Resolve output_dim placeholders when present.
        if "output_dim" in module_config_dict:
            output_dim = module_config_dict["output_dim"]
            if isinstance(output_dim, list):
                raise ValueError(
                    "PPOActor expects module_config_dict.output_dim to be a scalar. "
                    "List-valued output_dim is not supported."
                )
            if output_dim == "robot_action_dim":
                module_config_dict["output_dim"] = num_actions

        return module_config_dict

    def _sigma_from_params(self) -> torch.Tensor:
        if self.noise_std_type == "log":
            return torch.exp(self.log_std)
        return self.std

    def _normalize_actor_obs(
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

    def _sigma_like(self, like: torch.Tensor) -> torch.Tensor:
        sigma_vec = self._sigma_from_params()
        sigma_vec = torch.clamp(
            sigma_vec,
            min=float(self.min_sigma),
            max=float(self.max_sigma),
        )
        if sigma_vec.ndim == 1 and like.ndim >= 2:
            view_shape = [1 for _ in range(like.ndim - 1)] + [
                sigma_vec.shape[0]
            ]
            return sigma_vec.view(*view_shape).expand_as(like)
        if sigma_vec.shape != like.shape:
            return sigma_vec.expand_as(like)
        return sigma_vec

    @property
    def actor(self):
        return self.actor_module

    @property
    def flat_obs_dim(self) -> int:
        if self.assembler is None:
            raise ValueError(
                "PPOActor has no assembler; flat obs dim unavailable."
            )
        if self.assembler.output_dim is None:
            raise ValueError(
                "PPOActor assembler output_dim is not initialized."
            )
        return int(self.assembler.output_dim)

    def export_onnx(
        self,
        onnx_path: str | Path,
        *,
        opset_version: int = 17,
    ) -> str:
        if self._actor_schema_module:
            raise ValueError(
                "PPOActor export expects flat-obs actor modules, not schema-native modules."
            )
        export_path = Path(onnx_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)

        if hasattr(self.actor_module, "clear_router_distribution_cache"):
            self.actor_module.clear_router_distribution_cache()
        actor_module = _clone_module_for_cpu_export(self.actor_module)
        if self.obs_norm_enabled:
            obs_normalizer = _clone_module_for_cpu_export(self.obs_normalizer)
        else:
            obs_normalizer = nn.Identity()

        exporter = PPOActorOnnxModule(
            actor_module=actor_module,
            obs_normalizer=obs_normalizer,
            obs_norm_enabled=self.obs_norm_enabled,
            obs_norm_clip=self.obs_norm_clip if self.obs_norm_enabled else 0.0,
        ).to("cpu")
        exporter.eval()

        obs = torch.zeros(
            1, self.flat_obs_dim, device="cpu", dtype=torch.float32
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

    def forward(
        self,
        obs_td: TensorDict,
        actions: torch.Tensor | None = None,
        mode: str = "sampling",
        *,
        update_obs_norm: bool = True,
    ) -> TensorDict:
        """TensorDict-first forward for PPOActor.

        Returns a TensorDict with keys:
        - actions: [B, A]
        - actions_log_prob: [B] (sampling/logp only)
        - mu: [B, A]
        - sigma: [B, A]
        - entropy: [B] (sampling/logp only)
        """
        if mode not in ("sampling", "logp", "inference"):
            raise ValueError(f"Unsupported mode: {mode}")
        if not isinstance(obs_td, TensorDict):
            raise ValueError("PPOActor.forward expects TensorDict input.")

        td = obs_td.clone(
            recurse=False
        )  # this only clones the tree sturcture, not the data

        if self._actor_schema_module:
            mu = self.actor_module(obs_td)
        else:
            if self.assembler is None:
                raise ValueError(
                    "Flat-tensor actor module requires obs_schema in PPOActor init."
                )
            actor_obs = self.assembler(obs_td)
            update = bool(update_obs_norm)
            for fn in self.actor_obs_transforms:
                actor_obs = fn(actor_obs, update)
            mu = self.actor_module(actor_obs)

        sigma = self._sigma_like(mu)
        td.set("mu", mu)
        td.set("sigma", sigma)

        if mode == "inference":
            actions_out = mu
            td.set("actions", actions_out)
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

    def update_distribution(self, actor_obs):
        mean = self.actor(actor_obs)
        # Resolve std according to parameterization
        std_val = self._sigma_from_params()

        std_val = torch.clamp(std_val, min=self.min_sigma, max=self.max_sigma)
        self.distribution = Normal(mean, std_val)

    def override_sigma(self, sigma_override: float | torch.Tensor) -> None:
        """Override actor sigma parameters (std) explicitly.

        Args:
            sigma_override: scalar or [A] tensor for sigma_theta (std).
        """
        if self.noise_std_type not in ("scalar", "log"):
            raise ValueError(
                f"Unsupported noise_std_type for override: {self.noise_std_type}"
            )
        param = self.log_std if self.noise_std_type == "log" else self.std
        sigma_tensor = torch.as_tensor(
            sigma_override, device=param.device, dtype=param.dtype
        )
        if sigma_tensor.numel() == 1:
            sigma_tensor = sigma_tensor.expand_as(param)
        elif sigma_tensor.shape != param.shape:
            raise ValueError(
                f"sigma_override shape {tuple(sigma_tensor.shape)} does not match "
                f"actor sigma shape {tuple(param.shape)}."
            )
        if torch.any(sigma_tensor <= 0):
            raise ValueError("sigma_override must be > 0 for all dims.")
        if self.noise_std_type == "log":
            sigma_tensor = torch.log(sigma_tensor)
        with torch.no_grad():
            param.copy_(sigma_tensor)
