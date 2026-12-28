"""HoloMotion v2.0 reference-routed MoE core as a stateless flow field.

This is an architecture migration, not the original 1378-observation policy.
The established generative contract/normalization/masking/Euler sampler remain.
Only native core input/output projections and reference-only router indices adapt.
A field evaluation is a T=1 sequence, never a physical-time KV-cache update.
"""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.models.policies.flow.dit import JointStateActionDiT
from holomotion.src.models.policies.ppo.reference_routing import ReferenceRoutedGroupedMoETransformerPolicy


@dataclass
class MoEFlowConfig:
    architecture: str = "moe_flow"
    num_fine_experts: int = 1024
    num_shared_experts: int = 1
    top_k: int = 2
    d_model: int = 512
    n_layers: int = 1
    n_heads: int = 8
    n_kv_heads: int = 4
    ff_mult: float = .5
    ff_mult_dense: int = 4
    obs_embed_mlp_hidden: int = 2048
    router_embed_mlp_hidden: int = 2048
    max_ctx_len: int = 32
    rope_max_seq_len: int = 8192
    command_dropout: float = .1
    use_qk_norm: bool = True
    use_gated_attn: bool = True
    gated_attn_type: str = "headwise"
    moe_loss_coef: float = 0.
    action_smooth_weight: float = 0.


def reference_router_indices(contract):
    """Select original v2.0 router field roles from the cleaned MLP command block.

    Native PPOTFRefRouterActor.infer_router_feature_indices traverses schema
    term order: current height, current mask, future valid, target position,
    target rotation, time offsets. Each command repeats the *current* height
    and mask; future pose/time data retain all original five slots. Visibility
    follows existing MLP cleaning, including invalid-tail zeroing.
    """
    c = contract
    base = c.history_steps * c.proprio_dim
    stride = c.command_dim
    links, frames = c.num_links, c.command_frames
    values = links * 9
    height = [base + values + links + 2]
    mask = list(range(base + values, base + values + links))
    valid = [base + frame * stride + values + links + 1 for frame in range(frames)]
    position = [base + frame * stride + link * 9 + axis
                for frame in range(frames) for link in range(links) for axis in range(3)]
    rotation = [base + frame * stride + link * 9 + axis
                for frame in range(frames) for link in range(links) for axis in range(3, 9)]
    offsets = [base + frame * stride + values + links for frame in range(frames)]
    return height + mask + valid + position + rotation + offsets


class MoEFlowTracker(JointStateActionDiT):
    """Original MoE math, established joint state/action flow API."""
    def __init__(self, contract=None, config=None, *, condition_dim=None):
        nn.Module.__init__(self)
        self.contract = (contract or TrajectoryContract()).validate()
        self.config = config or MoEFlowConfig()
        c, m = self.contract, self.config
        if m.architecture != "moe_flow":
            raise ValueError("Unknown MoE flow architecture")
        positive = ("num_fine_experts", "num_shared_experts", "top_k", "d_model", "n_layers",
                    "n_heads", "n_kv_heads", "ff_mult_dense", "obs_embed_mlp_hidden",
                    "router_embed_mlp_hidden", "max_ctx_len", "rope_max_seq_len")
        if any(type(getattr(m, name)) is not int or getattr(m, name) < 1 for name in positive):
            raise ValueError("MoE dimensions must be positive integers")
        if m.top_k > m.num_fine_experts or not math.isfinite(m.ff_mult) or m.ff_mult <= 0:
            raise ValueError("Invalid MoE expert count or feed-forward multiplier")
        if not 0 <= m.command_dropout < 1:
            raise ValueError("Invalid command dropout")
        if m.moe_loss_coef != 0 or m.action_smooth_weight != 0:
            raise ValueError("This architecture-only migration adds no auxiliary or regularization loss")
        self.sampling_kind = "flow"
        condition_width = c.command_frames * c.command_dim if condition_dim is None else condition_dim
        width_in = c.history_steps * c.proprio_dim + condition_width
        width_in += c.horizon * c.token_dim + 1
        indices = reference_router_indices(c) if condition_dim is None else list(range(
            c.history_steps * c.proprio_dim, c.history_steps * c.proprio_dim + condition_dim))
        core_config = asdict(m)
        for key in ("architecture", "command_dropout", "action_smooth_weight"):
            core_config.pop(key)
        core_config.update(input_dim_override=width_in, router_source_input_dim=width_in,
            router_input_dim=len(indices), router_feature_indices=indices,
            use_checkpointing=False, dense_layer_at_first=False, dense_layer_at_last=False,
            use_future_cross_attn=False, attn_dropout=0., mlp_dropout=0., routing_score_fn="softmax",
            routing_scale=1., use_dynamic_bias=False, freeze_router=False, expert_bias_clip=0.,
            bias_update_rate=.001, routed_expert_usage_ema_decay=.99,
            routed_expert_usage_ema_dead_threshold=1e-6,
            moe_load_balance={"enabled": False}, inactive_expert_margin_to_topk={"enabled": False},
            selected_expert_margin_to_unselected={"enabled": False},
            aux_sys_id_weight=0., aux_dynamics_weight=0.,
            aux_state_pred={"enabled": False}, aux_router_command_recon={"enabled": False},
            aux_router_future_recon={"enabled": False})
        self.backbone = ReferenceRoutedGroupedMoETransformerPolicy(
            input_dim=width_in, output_dim=c.horizon * c.token_dim, module_config_dict=core_config)
        shape = (1, c.command_frames, c.command_dim) if condition_dim is None else (1, condition_dim)
        self.null_command = nn.Parameter(torch.zeros(shape))
        self.register_buffer("target_mean", torch.zeros(c.token_dim))
        self.register_buffer("target_std", torch.ones(c.token_dim))
        self.register_buffer("history_mean", torch.zeros(c.proprio_dim))
        self.register_buffer("history_std", torch.ones(c.proprio_dim))

    def _clean_flow_commands(self, commands, drop_command=None):
        c = self.contract
        values = commands[..., :c.num_links * 9].reshape(*commands.shape[:-1], c.num_links, 9)
        mask = commands[..., c.num_links * 9:c.num_links * 10]
        valid = commands[..., -2:-1]
        values = torch.where((mask[..., None] > 0) & (valid[..., None] > 0), values, torch.zeros_like(values))
        height = torch.where((mask[..., :1] > 0) & (valid > 0), commands[..., -1:], torch.zeros_like(valid))
        clean = torch.cat([values.flatten(-2), mask * valid, commands[..., -3:-1], height], -1)
        if drop_command is None:
            drop_command = (torch.rand(commands.shape[0], device=commands.device) < self.config.command_dropout) if self.training else torch.zeros(commands.shape[0], device=commands.device, dtype=torch.bool)
        clean = torch.where(drop_command[:, None, None], self.null_command.expand_as(clean), clean)
        return clean

    def _flow_sampler_kwargs(self, history, commands, cfg_scale):
        if not getattr(self, 'reuse_flow_router_encoding', False):
            return {}
        if self.training or cfg_scale != 1.0:
            raise ValueError('Flow-local router reuse requires eval sampling with CFG1')
        core = self.backbone
        if core.use_dynamic_bias or core.use_future_cross_attn:
            raise ValueError('Flow-local reuse requires the unchanged reference-only router')
        c = self.contract
        first = c.history_steps * c.proprio_dim
        indices = reference_router_indices(c)
        if not all(first <= i < first + c.command_frames * c.command_dim for i in indices):
            raise ValueError('Router includes changing Flow state')
        clean = self._clean_flow_commands(commands, torch.zeros(len(commands), device=commands.device, dtype=torch.bool))
        selected = clean.flatten(1).index_select(1, core._router_feature_indices - first)
        # One local graph shared by the five field calls; never detach or retain across control steps.
        return {'router_hidden': core.router_obs_embed(selected[:, None, :])}

    def forward(self, x, t, history, commands, drop_command=None, *, router_hidden=None):
        c = self.contract
        if tuple(x.shape[1:]) != (c.horizon, c.token_dim):
            raise ValueError("Unexpected state-action token dimensions")
        if tuple(history.shape[1:]) != (c.history_steps, c.proprio_dim):
            raise ValueError("Unexpected proprioceptive history dimensions")
        if tuple(commands.shape[1:]) != (c.command_frames, c.command_dim):
            raise ValueError("Unexpected command dimensions")
        clean = self._clean_flow_commands(commands, drop_command)
        return self._decode_flow(x, t, history, clean, router_hidden=router_hidden)

    def _decode_flow(self, x, t, history, clean, *, router_hidden=None):
        normalized_history = (history - self.history_mean) / self.history_std
        features = torch.cat((normalized_history.flatten(1), clean.flatten(1), x.flatten(1), t[:, None]), -1)
        # forward([B,D]) -> sequence_mu([B,1,D]); never single_step_mu or cache.
        result = self.backbone(features) if router_hidden is None else self.backbone(features, router_hidden=router_hidden)
        return result.reshape(x.shape[0], self.contract.horizon, self.contract.token_dim)

    def configuration(self):
        return {"contract": asdict(self.contract), "model": asdict(self.config)}
