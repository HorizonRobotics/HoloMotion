# SPDX-License-Identifier: Apache-2.0
"""MBRL optimizers and a learning-rate schedule indexed by Actor updates.

The optional Muon/Adam partition follows official SuperMimic abc124c1:
intermediate Sequential Linear weights use Muon; other parameters use Adam.
World-model-only fitting does not advance the learning-rate clock.
"""

from collections import ChainMap
import math

import torch
from torch import nn


class OfficialMuonAdam:
    """Small adapter for the existing single-optimizer checkpoint/update API."""
    def __init__(self, module, lr, betas=(.9, .999)):
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("Official optimizer requires torch.optim.Muon")
        parameters = list(module.parameters())
        device = parameters[0].device
        hidden = [layer.weight for seq in module.modules() if isinstance(seq, nn.Sequential)
                  for layer in [m for m in seq if isinstance(m, nn.Linear)][1:-1]]
        ids = {id(p) for p in hidden}
        if len(ids) != len(hidden):
            raise ValueError("Official Muon partition contains duplicate shared weights")
        rest = [p for p in parameters if id(p) not in ids]
        cuda = device.type == "cuda"
        self.optimizers = []
        if rest:
            self.optimizers.append(torch.optim.Adam(
                rest, lr=torch.tensor(lr, device=device), betas=betas,
                fused=cuda, capturable=cuda))
        if hidden:
            self.optimizers.append(torch.optim.Muon(
                hidden, lr=lr, adjust_lr_fn="match_rms_adamw"))
        self.partition = dict(
            backend="official_muon_adam", source_commit="abc124c1bd5976341034668af3d12c087f2f1f55",
            lr=float(lr), adam_betas=list(betas), adam_fused=cuda, adam_capturable=cuda,
            muon_tensors=len(hidden), muon_parameters=sum(p.numel() for p in hidden),
            adam_tensors=len(rest), adam_parameters=sum(p.numel() for p in rest),
            muon_parameter_names=[name for name,p in module.named_parameters() if id(p) in ids],
            moebanks_reshaped=False)
        assert len(hidden)+len(rest)==len(parameters)

    @property
    def param_groups(self):
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    @property
    def state(self):
        return ChainMap(*(optimizer.state for optimizer in self.optimizers))

    def zero_grad(self, set_to_none=True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()

    def state_dict(self):
        return dict(format="official_muon_adam_v1", partition=self.partition,
                    optimizers=[optimizer.state_dict() for optimizer in self.optimizers])

    def load_state_dict(self, state):
        if (state.get("format")!="official_muon_adam_v1"
                or len(state["optimizers"])!=len(self.optimizers)
                or state["partition"]["muon_parameter_names"]!=self.partition["muon_parameter_names"]):
            raise ValueError("Official optimizer checkpoint partition differs")
        for optimizer,saved in zip(self.optimizers,state["optimizers"],strict=True):
            optimizer.load_state_dict(saved)


def build_actor_optimizer(actor, config):
    if config.optimizer_backend == "official_muon_adam":
        return OfficialMuonAdam(actor, config.actor_lr, config.actor_adam_betas)
    return torch.optim.Adam(
        actor.parameters(), lr=config.actor_lr, betas=config.actor_adam_betas,
    )


def build_critic_optimizer(critic, config):
    if config.optimizer_backend == "official_muon_adam":
        return OfficialMuonAdam(critic, config.critic_lr)
    return torch.optim.Adam(critic.parameters(), lr=config.critic_lr)


def build_world_model_optimizer(world_model, spec):
    if spec.get("optimizer_backend", "adam") == "official_muon_adam":
        return OfficialMuonAdam(world_model, float(spec["wm_lr"]))
    return torch.optim.AdamW(
        world_model.parameters(), lr=float(spec.get("wm_lr", 1e-3)),
        weight_decay=float(spec.get("wm_weight_decay", 0.0)),
    )


def schedule_config(spec):
    kind = spec.get("learning_rate_schedule", "constant")
    if kind not in ("constant", "cosine"):
        raise ValueError("learning_rate_schedule must be constant or cosine")
    if kind == "constant":
        return None
    total = spec.get("learning_rate_total_updates", spec.get("actor_updates"))
    decay = spec.get("learning_rate_decay_updates", 250_000)
    follow = spec.get("learning_rate_world_model", False)
    ratio = spec.get("learning_rate_final_ratio", 0.03)
    if any(type(v) is not int or v < 1 for v in (total, decay)):
        raise ValueError("Cosine update counts must be positive integers")
    if type(follow) is not bool:
        raise ValueError("learning_rate_world_model must be boolean")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("learning_rate_final_ratio must be in (0, 1]")
    base = dict(actor=float(spec["actor_lr"]), critic=float(spec["critic_lr"]), wm=float(spec["wm_lr"]))
    if any(not math.isfinite(v) or v <= 0 for v in base.values()):
        raise ValueError("Initial learning rates must be finite and positive")
    return dict(kind=kind, total_updates=total, decay_updates=min(decay, total),
                final_ratio=float(ratio), world_model=follow, base_lrs=base)


def validate_resume_schedule(spec, saved, actor_updates):
    expected = schedule_config(spec)
    if expected is None and saved is None:
        return  # Existing constant-LR checkpoints remain compatible.
    if saved is None or saved.get("config") != expected:
        raise ValueError("Continuation learning-rate schedule differs from checkpoint")
    if saved.get("actor_updates") != actor_updates:
        raise ValueError("Continuation learning-rate counter differs from Actor updates")


class MBRLLearningRateSchedule:
    def __init__(self, config, actor_optimizer, critic_optimizer, wm_optimizer):
        self.config = config
        self.optimizers = dict(actor=actor_optimizer, critic=critic_optimizer, wm=wm_optimizer)

    @classmethod
    def from_spec(cls, spec, actor_optimizer, critic_optimizer, wm_optimizer):
        config = schedule_config(spec)
        return None if config is None else cls(config, actor_optimizer, critic_optimizer, wm_optimizer)

    def apply(self, actor_updates):
        if type(actor_updates) is not int or actor_updates < 0:
            raise ValueError("Schedule step must be a nonnegative Actor update count")
        c = self.config
        scale = (c["final_ratio"] if actor_updates >= c["decay_updates"] else
                 c["final_ratio"] + (1.0-c["final_ratio"]) * 0.5 *
                 (1.0+math.cos(math.pi*actor_updates/c["decay_updates"])))
        metrics = dict(learning_rate_scale=scale, learning_rate_actor_updates=actor_updates)
        for name, optimizer in self.optimizers.items():
            rate = c["base_lrs"][name] * (scale if name != "wm" or c["world_model"] else 1.0)
            if optimizer is not None:
                for group in optimizer.param_groups:
                    group["lr"] = rate
                rate = optimizer.param_groups[0]["lr"]
            metrics[name+"_lr"] = rate
        return metrics

    def state_dict(self, actor_updates):
        return dict(config=self.config, actor_updates=int(actor_updates))
