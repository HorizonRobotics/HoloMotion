"""METATRON residual Gaussian conditioning for the original MoE Flow."""

import math
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn.functional as F

from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowConfig
from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowTracker
from holomotion.src.models.policies.flow.moe_flow.sparse_encoders import G1PosteriorEncoder
from holomotion.src.models.policies.flow.moe_flow.sparse_encoders import G1PriorEncoder
from holomotion.src.models.policies.flow.moe_flow.sparse_encoders import initialize_metatron_transformer


def kl_coefficient(completed_updates, *, schedule="metatron_cyclic", updates_per_epoch=32):
    if type(completed_updates) is not int or completed_updates < 0:
        raise ValueError("KL update count must be nonnegative")
    if schedule != "metatron_cyclic":
        raise ValueError("Unknown KL schedule")
    if type(updates_per_epoch) is not int or updates_per_epoch < 1:
        raise ValueError("KL epoch mapping must be a positive integer")
    epoch = completed_updates // updates_per_epoch
    if epoch > 2000:
        epoch = 500 + (epoch - 500) % 1501
    progress = min(1.0, max(0.0, (epoch - 500) / 1500))
    return 1e-4 + (1e-2 - 1e-4) * progress


@dataclass
class SparseFlowConfig(MoEFlowConfig):
    architecture: str = "sparse_moe_flow"
    latent_dim: int = 64
    encoder_revision: str = "metatron_g1_full_v1"
    encoder_token_dim: int = 1024
    encoder_hidden_widths: tuple = (1024, 1024, 1024)
    encoder_head_widths: tuple = (512, 256, 128)
    encoder_num_heads: int = 4
    encoder_num_layers: int = 6
    encoder_ff_size: int = 4096
    prior_encoder: dict | None = None
    posterior_uses_full_body: bool = False
    prior_mean_unit_norm_coeff: float = 0.001
    goal_time_unit: str = "seconds"
    kl_schedule: str = "metatron_cyclic"
    kl_updates_per_epoch: int = 32
    encoder_initialization: str = "metatron_trainable_v1"
    encoder_history_time: str = "seconds_v1"


ENCODER_DIMENSIONS = {
    "encoder_token_dim", "encoder_hidden_widths", "encoder_head_widths",
    "encoder_num_heads", "encoder_num_layers", "encoder_ff_size",
}


def validate_encoder_dimensions(config):
    dimensions = (
        *config.encoder_hidden_widths, *config.encoder_head_widths, config.encoder_token_dim,
        config.encoder_num_heads, config.encoder_num_layers, config.encoder_ff_size,
    )
    if (
        not config.encoder_hidden_widths or not config.encoder_head_widths
        or any(type(n) is not int or n < 1 for n in dimensions)
        or config.encoder_token_dim % config.encoder_num_heads
    ):
        raise ValueError("Encoder widths must be positive integers")


class SparseMoEFlowTracker(MoEFlowTracker):
    def __init__(self, contract=None, config=None):
        config = config or SparseFlowConfig()
        if config.architecture != "sparse_moe_flow" or config.latent_dim != 64:
            raise ValueError("Sparse V1 requires a 64D latent")
        if (config.encoder_revision != "metatron_g1_full_v1"
                or config.goal_time_unit != "seconds"
                or config.encoder_initialization != "metatron_trainable_v1"
                or config.encoder_history_time != "seconds_v1"):
            raise ValueError("Expected the Sparse A encoder contract")
        kl_coefficient(0, schedule=config.kl_schedule, updates_per_epoch=config.kl_updates_per_epoch)
        coefficient = config.prior_mean_unit_norm_coeff
        if type(coefficient) not in (int, float) or not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("Invalid prior mean unit-norm coefficient")
        if type(config.posterior_uses_full_body) is not bool:
            raise ValueError("posterior_uses_full_body must be a boolean")
        validate_encoder_dimensions(config)
        prior_config = config
        if config.prior_encoder is not None:
            if not isinstance(config.prior_encoder, dict) or set(config.prior_encoder) - ENCODER_DIMENSIONS:
                raise ValueError("prior_encoder accepts only encoder dimension overrides")
            prior_config = replace(config, **config.prior_encoder)
            validate_encoder_dimensions(prior_config)
        values = {key: getattr(config, key) for key in MoEFlowConfig.__dataclass_fields__}
        values["architecture"] = "moe_flow"
        super().__init__(contract, MoEFlowConfig(**values), condition_dim=config.latent_dim)
        self.config = config
        c = self.contract
        if c.command_frames != 5 or c.num_links != 14:
            raise ValueError(
                "Sparse V1 retains five slots and fourteen configured links"
            )
        self.goal_dim = c.num_links * 10 + 2
        self.prior = G1PriorEncoder(c, prior_config)
        self.posterior = G1PosteriorEncoder(c, config)
        initialize_metatron_transformer(self.prior.transformer)

    def encoder_goals(self, commands):
        links = self.contract.num_links
        if commands.shape[1:] != (5, self.goal_dim):
            raise ValueError(f"Sparse goals must have shape [B,5,{self.goal_dim}]")
        poses, masks, times, valid = commands.split((links * 9, links, 1, 1), -1)
        masks = masks * valid
        poses = torch.where(masks[..., None] > 0, poses.reshape(-1, 5, links, 9), 0.0)
        times = torch.where(valid > 0, times, 0.0) / self.contract.policy_hz
        return torch.cat((poses.flatten(2), masks, times, valid), -1)

    def encode(self, history, conditions, dense=None, *, latent_noise=None, return_prior_mean=False):
        c = self.contract
        if history.shape[1:] != (c.history_steps, c.proprio_dim):
            raise ValueError("Unexpected proprioceptive history dimensions")
        p_mu, p_logvar = self.prior(history, self.encoder_goals(conditions)).chunk(2, -1)
        mean, logvar, kl = p_mu, p_logvar, p_mu.new_zeros(())
        if dense is not None:
            residual, logvar = self.posterior(history, self.encoder_goals(dense)).chunk(2, -1)
            mean = p_mu + residual
            kl = 0.5 * (p_logvar - logvar + (logvar - p_logvar).exp()
                        + residual.square() * (-p_logvar).exp() - 1.0)
            kl = kl.sum(-1).mean()
        if latent_noise is None:
            latent_noise = torch.randn_like(mean) if self.training else torch.zeros_like(mean)
        if latent_noise.shape != mean.shape:
            raise ValueError("Latent noise shape differs from the Gaussian")
        latent = mean + (0.5 * logvar).exp() * latent_noise
        fallback = torch.zeros_like(latent)
        fallback[..., 0] = 1.0
        latent = torch.where(latent.norm(dim=-1, keepdim=True) <= 1e-8, fallback, F.normalize(latent, dim=-1))
        return (latent, kl, p_mu) if return_prior_mean else (latent, kl)

    def _clean_flow_commands(self, commands, drop_command=None):
        if commands.ndim != 2 or commands.shape[-1] != self.config.latent_dim:
            raise ValueError("Decoder and router read latent conditions only")
        if drop_command is None:
            drop_command = (torch.rand(len(commands), device=commands.device) < self.config.command_dropout
                            if self.training else commands.new_zeros((len(commands),), dtype=torch.bool))
        return torch.where(drop_command[:, None], self.null_command.expand_as(commands), commands)

    def _flow_sampler_kwargs(self, history, commands, cfg_scale):
        if not getattr(self, "reuse_flow_router_encoding", False):
            return {}
        if self.training or cfg_scale != 1.0:
            raise ValueError("Sparse Flow-local router reuse requires eval sampling with CFG1")
        return {"router_hidden": self.backbone.router_obs_embed(commands[:, None, :])}

    def forward(self, x, t, history, commands, drop_command=None, *, prior_commands=None,
                latent_noise=None, router_hidden=None):
        if x.shape[1:] != (self.contract.horizon, self.contract.token_dim):
            raise ValueError("Unexpected state-action token dimensions")
        if prior_commands is None:
            return self._decode_flow(x, t, history, self._clean_flow_commands(commands, drop_command),
                                     router_hidden=router_hidden)
        latent, kl, mu = self.encode(history, prior_commands, commands, latent_noise=latent_noise,
                                     return_prior_mean=True)
        return self._decode_flow(x, t, history, self._clean_flow_commands(latent, drop_command)), kl, mu

    def flow_loss(self, target, history, commands, valid, *, prior_commands=None, latent_noise=None,
                  kl_step=0, state_weight=1.0, action_weight=1.0, velocity_model=None):
        if prior_commands is None:
            raise ValueError("Sparse training requires freshly captured temporal conditions")
        if commands.shape[1:] != (5, self.goal_dim) or prior_commands.shape[1:] != (5, self.goal_dim):
            raise ValueError("Sparse training requires two raw goal streams")
        kl = mean_norm = None

        def field(x, t, h, dense):
            nonlocal kl, mean_norm
            prediction, kl, mu = (velocity_model or self)(
                x, t, h, dense, prior_commands=prior_commands, latent_noise=latent_noise)
            mean_norm = mu.norm(dim=-1)
            return prediction

        result = super().flow_loss(target, history, commands, valid, state_weight=state_weight,
                                   action_weight=action_weight, velocity_model=field)
        coefficient = kl_coefficient(kl_step, schedule=self.config.kl_schedule,
                                     updates_per_epoch=self.config.kl_updates_per_epoch)
        flow = result["loss"]
        norm_loss = self.config.prior_mean_unit_norm_coeff * (mean_norm - 1.0).square().mean()
        result.update(loss=flow + coefficient * kl + norm_loss, flow_loss=flow, kl_loss=kl,
                      kl_coefficient=flow.new_tensor(coefficient), prior_mean_unit_norm_loss=norm_loss,
                      prior_mean_norm=mean_norm.mean())
        return result

    def sample_differentiable(self, history, commands, *, steps=5, cfg_scale=1.0, noise=None,
                              prior_commands=None, latent_noise=None, posterior=True):
        conditions = commands if prior_commands is None else prior_commands
        latent, _ = self.encode(history, conditions, commands if posterior else None, latent_noise=latent_noise)
        return super().sample_differentiable(history, latent, steps=steps, cfg_scale=cfg_scale, noise=noise)

    @torch.no_grad()
    def sample(self, history, commands, **kwargs):
        return self.sample_differentiable(history, commands, **kwargs)

    def configuration(self):
        values = super().configuration()
        model = values["model"]
        for name in ("encoder_hidden_widths", "encoder_head_widths"):
            model[name] = list(model[name])
            if model["prior_encoder"] is not None and name in model["prior_encoder"]:
                model["prior_encoder"][name] = list(model["prior_encoder"][name])
        if model["prior_encoder"] is None:
            del model["prior_encoder"]
        if not model["posterior_uses_full_body"]:
            del model["posterior_uses_full_body"]
        return values
