"""DiT flow field with joint or interleaved state/action tokens and spatial commands."""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract


def validate_flow_steps(value):
    """Explicit Euler step count; never coerce bools or floating-point labels."""
    if type(value) is not int or value < 1:
        raise ValueError("flow_steps must be a positive integer; bool and floating-point values are invalid")
    return value


def verify_flow_sampling_readback(actor, expected_steps, *, require=False):
    """Check completed Euler updates, without tensors, hooks or RNG changes.

    Simple test doubles may lack readback. The native run requires readback
    after collection; the production DiT always provides it.
    """
    expected_steps = validate_flow_steps(expected_steps)
    reader = getattr(actor, 'flow_sampling_readback', None)
    result = reader() if callable(reader) else None
    if result is None:
        if require:
            raise ValueError('Actor has no completed flow sampling readback')
        return None
    if not isinstance(result, dict) or not {'requested_steps', 'euler_steps'} <= result.keys():
        raise ValueError('Invalid Actor flow sampling readback')
    requested = validate_flow_steps(result['requested_steps'])
    if getattr(actor, 'sampling_kind', 'flow') == 'direct':
        if result.get('sampler') != 'direct' or requested != expected_steps or result['euler_steps'] != 0 or result.get('field_evaluations') != 1:
            raise ValueError('Direct Actor must report one forward and zero Euler steps')
        return dict(result)
    executed = validate_flow_steps(result['euler_steps'])
    if requested != expected_steps or executed != expected_steps:
        raise ValueError(f'Flow solver mismatch: expected {expected_steps}, requested {requested}, executed {executed}')
    return dict(result)


@dataclass
class DiTConfig:
    width: int = 384
    depth: int = 8
    heads: int = 6
    mlp_ratio: int = 4
    command_dropout: float = 0.1
    qk_norm: bool = False
    # Missing in legacy checkpoints: retain their concatenated-token architecture.
    token_layout: str = "joint"
    action_smooth_weight: float = 0.0


def reconstructed_action_smoothness(noisy_action, predicted_velocity, t, valid):
    """Adjacent-action MSE on the estimated clean, standardized trajectory.

    For the straight FM bridge, x1_hat = x_t + (1-t) * v_theta.
    Regularizing v_theta directly would instead penalize the noise-dependent
    generative update. Only pairs with both frames valid contribute.
    """
    clean = noisy_action.float() + (1 - t.float()[:, None, None]) * predicted_velocity.float()
    pair_valid = (valid[:, 1:] * valid[:, :-1]).to(clean.dtype)
    difference = clean[:, 1:] - clean[:, :-1]
    denominator = pair_valid.sum().clamp_min(1) * clean.shape[-1]
    return (difference.square() * pair_valid[..., None]).sum() / denominator


def head_rms_norm(value, epsilon=1e-6):
    """Normalize each attention head in FP32, without a learned logit scale."""
    full = value.float()
    return (full * torch.rsqrt(full.square().mean(-1, keepdim=True) + epsilon)).to(value.dtype)


def asymmetric_state_action_mask(horizon):
    """Additive mask for [s0, a0, s1, a1, ...], with query rows/key columns.

    States read every state and no actions. Actions read states/actions at
    their own and earlier positions. Additive masks have the same meaning
    in MultiheadAttention and scaled_dot_product_attention.
    """
    if horizon < 1:
        raise ValueError("State/action horizon must be positive")
    index = torch.arange(2 * horizon)
    state_query = (index[:, None] % 2) == 0
    state_key = (index[None, :] % 2) == 0
    causal = index[None, :] <= index[:, None]
    allowed = (state_query & state_key) | (~state_query & causal)
    return torch.zeros(2 * horizon, 2 * horizon).masked_fill(~allowed, float("-inf"))


def qk_normalized_attention(layer, query, key, value, attn_mask=None):
    """Batch-first attention with optional additive mask; reuses MHA parameters.

    Unit-RMS Q/K bound the scaled dot product by sqrt(head_dim) in exact
    arithmetic. Keeping the original parameter names preserves old checkpoints;
    activation is explicit in DiTConfig and defaults off for legacy runs.
    """
    width, heads = layer.embed_dim, layer.num_heads
    head_dim = width // heads
    weight, bias = layer.in_proj_weight, layer.in_proj_bias
    q = F.linear(query, weight[:width], None if bias is None else bias[:width])
    k = F.linear(key, weight[width:2 * width], None if bias is None else bias[width:2 * width])
    v = F.linear(value, weight[2 * width:], None if bias is None else bias[2 * width:])
    def split(tensor):
        return tensor.reshape(tensor.shape[0], tensor.shape[1], heads, head_dim).transpose(1, 2)
    q, k, v = head_rms_norm(split(q)), head_rms_norm(split(k)), split(v)
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
    output = output.transpose(1, 2).reshape(query.shape[0], query.shape[1], width)
    return F.linear(output, layer.out_proj.weight, layer.out_proj.bias)


class DiTBlock(nn.Module):
    def __init__(self, width, heads, ratio, qk_norm=False):
        super().__init__()
        self.qk_norm = bool(qk_norm)
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.cross_norm = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, width * ratio), nn.GELU(approximate="tanh"), nn.Linear(width * ratio, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 6))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def _attention(self, layer, query, key, value, attn_mask=None):
        if self.qk_norm:
            return qk_normalized_attention(layer, query, key, value, attn_mask=attn_mask)
        return layer(query, key, value, attn_mask=attn_mask, need_weights=False)[0]

    def forward(self, x, time_embedding, context, self_attn_mask=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(time_embedding).chunk(6, -1)
        q = self.norm1(x) * (1 + scale1[:, None]) + shift1[:, None]
        x = x + gate1[:, None] * self._attention(self.self_attn, q, q, q, attn_mask=self_attn_mask)
        x = x + self._attention(self.cross_attn, self.cross_norm(x), context, context)
        q = self.norm2(x) * (1 + scale2[:, None]) + shift2[:, None]
        return x + gate2[:, None] * self.mlp(q)


class JointStateActionDiT(nn.Module):
    def __init__(self, contract=None, config=None):
        super().__init__()
        self.contract = (contract or TrajectoryContract()).validate()
        self.config = config or DiTConfig()
        c, m = self.contract, self.config
        if m.width % m.heads or not 0 <= m.command_dropout < 1:
            raise ValueError("Invalid attention width or command dropout")
        if m.token_layout not in ("joint", "interleaved_asymmetric"):
            raise ValueError(f"Unknown state/action token layout: {m.token_layout}")
        if not math.isfinite(m.action_smooth_weight) or m.action_smooth_weight < 0:
            raise ValueError("Action smoothness weight must be finite and nonnegative")
        self.interleaved_tokens = m.token_layout == "interleaved_asymmetric"
        if self.interleaved_tokens:
            self.state_input_projection = nn.Linear(c.state_dim, m.width)
            self.action_input_projection = nn.Linear(c.num_actions, m.width)
        else:
            self.input_projection = nn.Linear(c.token_dim, m.width)
        self.history_projection = nn.Linear(c.proprio_dim, m.width)
        self.command_projection = nn.Linear(c.command_dim, m.width)
        self.time_mlp = nn.Sequential(nn.Linear(m.width, m.width), nn.SiLU(), nn.Linear(m.width, m.width))
        token_count = c.horizon * (2 if self.interleaved_tokens else 1)
        self.target_position = nn.Parameter(torch.randn(1, token_count, m.width) * .02)
        self.register_buffer(
            "self_attention_mask",
            asymmetric_state_action_mask(c.horizon) if self.interleaved_tokens else None,
            persistent=False,
        )
        self.history_position = nn.Parameter(torch.randn(1, c.history_steps, m.width) * .02)
        self.command_position = nn.Parameter(torch.randn(1, c.command_frames, m.width) * .02)
        self.null_command = nn.Parameter(torch.zeros(1, c.command_frames, m.width))
        self.blocks = nn.ModuleList([DiTBlock(m.width, m.heads, m.mlp_ratio, m.qk_norm) for _ in range(m.depth)])
        if self.interleaved_tokens:
            self.state_output_norm = nn.LayerNorm(m.width)
            self.action_output_norm = nn.LayerNorm(m.width)
            self.state_output_projection = nn.Linear(m.width, c.state_dim)
            self.action_output_projection = nn.Linear(m.width, c.num_actions)
            output_heads = (self.state_output_projection, self.action_output_projection)
        else:
            self.output_norm = nn.LayerNorm(m.width)
            self.output_projection = nn.Linear(m.width, c.token_dim)
            output_heads = (self.output_projection,)
        for head in output_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("target_mean", torch.zeros(c.token_dim))
        self.register_buffer("target_std", torch.ones(c.token_dim))
        self.register_buffer("history_mean", torch.zeros(c.proprio_dim))
        self.register_buffer("history_std", torch.ones(c.proprio_dim))

    def set_statistics(self, target_mean, target_std, history_mean, history_std):
        with torch.no_grad():
            for name, value in [("target_mean", target_mean), ("target_std", target_std.clamp_min(.01)), ("history_mean", history_mean), ("history_std", history_std.clamp_min(.01))]:
                getattr(self, name).copy_(value)

    def _time_embedding(self, t):
        half = self.config.width // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
        args = t[:, None] * 1000 * frequencies[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], -1)
        if embedding.shape[-1] < self.config.width:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return self.time_mlp(embedding)

    def forward(self, x, t, history, commands, drop_command=None):
        c = self.contract
        if tuple(x.shape[1:]) != (c.horizon, c.token_dim):
            raise ValueError("Unexpected state-action token dimensions")
        if tuple(history.shape[1:]) != (c.history_steps, c.proprio_dim):
            raise ValueError("Unexpected proprioceptive history dimensions")
        if tuple(commands.shape[1:]) != (c.command_frames, c.command_dim):
            raise ValueError("Unexpected command dimensions")
        # Zero hidden links inside the model too: collector/dataset mistakes must not leak them.
        values = commands[..., :c.num_links * 9].reshape(*commands.shape[:-1], c.num_links, 9)
        mask = commands[..., c.num_links * 9:c.num_links * 10]
        valid = commands[..., -2:-1]
        visible = (mask[..., None] > 0) & (valid[..., None] > 0)
        values = torch.where(visible, values, torch.zeros_like(values))
        height = torch.where((mask[..., :1] > 0) & (valid > 0), commands[..., -1:], torch.zeros_like(valid))
        clean = torch.cat([values.flatten(-2), mask * valid, commands[..., -3:-1], height], -1)
        h = self.history_projection((history - self.history_mean) / self.history_std) + self.history_position
        task = self.command_projection(clean) + self.command_position
        if drop_command is None:
            drop_command = (torch.rand(x.shape[0], device=x.device) < self.config.command_dropout) if self.training else torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
        task = torch.where(drop_command[:, None, None], self.null_command.expand_as(task), task)
        context = torch.cat([h, task], 1)
        if self.interleaved_tokens:
            state = self.state_input_projection(x[..., :c.state_dim])
            action = self.action_input_projection(x[..., c.state_dim:])
            y = torch.stack((state, action), dim=2).reshape(x.shape[0], 2 * c.horizon, self.config.width)
        else:
            y = self.input_projection(x)
        y = y + self.target_position
        time_embedding = self._time_embedding(t)
        for block in self.blocks:
            y = block(y, time_embedding, context, self_attn_mask=self.self_attention_mask)
        if self.interleaved_tokens:
            state = self.state_output_projection(self.state_output_norm(y[:, 0::2]))
            action = self.action_output_projection(self.action_output_norm(y[:, 1::2]))
            # Keep the external FM/solver/export contract [B,H,state+action].
            return torch.cat((state, action), dim=-1)
        return self.output_projection(self.output_norm(y))

    def flow_loss(self, target, history, commands, valid, *, state_weight=1.0, action_weight=1.0, velocity_model=None):
        x1 = (target - self.target_mean) / self.target_std
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        prediction = (velocity_model or self)(xt, t, history, commands)
        error = (prediction - (x1 - x0)).square()
        weights = valid[..., None].to(error.dtype)
        denom = weights.sum().clamp_min(1)
        state_loss = (error[..., :self.contract.state_dim] * weights).sum() / (denom * self.contract.state_dim)
        action_loss = (error[..., self.contract.state_dim:] * weights).sum() / (denom * self.contract.num_actions)
        flow_loss = state_weight * state_loss + action_weight * action_loss
        result = {"loss": flow_loss, "state_loss": state_loss, "action_loss": action_loss}
        if self.config.action_smooth_weight > 0:
            smooth_loss = reconstructed_action_smoothness(
                xt[..., self.contract.state_dim:], prediction[..., self.contract.state_dim:], t, valid
            )
            weighted_smooth_loss = self.config.action_smooth_weight * smooth_loss
            result.update(
                loss=flow_loss + weighted_smooth_loss,
                flow_loss=flow_loss,
                smooth_loss=smooth_loss,
                weighted_smooth_loss=weighted_smooth_loss,
            )
        return result

    @torch.no_grad()
    def sample(self, history, commands, *, steps=8, cfg_scale=1.0, noise=None):
        return self.sample_differentiable(
            history, commands, steps=steps, cfg_scale=cfg_scale, noise=noise)

    def _flow_sampler_kwargs(self, history, commands, cfg_scale):
        return {}

    def sample_differentiable(self, history, commands, *, steps=8, cfg_scale=1.0, noise=None):
        """Euler flow sampler with gradients to inputs and model parameters.

        Same numerical path as :meth:`sample`; inference remains no-grad.
        Caller chooses train/eval mode, exactly as with the inference sampler.
        """
        steps = validate_flow_steps(steps)
        if cfg_scale < 0:
            raise ValueError("Invalid flow integration steps or CFG scale")
        c = self.contract
        x = torch.randn(history.shape[0], c.horizon, c.token_dim, device=history.device) if noise is None else noise.clone()
        conditional = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
        unconditional = torch.ones_like(conditional)
        field_kwargs = self._flow_sampler_kwargs(history, commands, cfg_scale)
        completed_steps, evaluations = 0, 0
        for k in range(steps):
            t = torch.full((x.shape[0],), k / steps, device=x.device)
            v = self(x, t, history, commands, conditional, **field_kwargs)
            evaluations += 1
            if cfg_scale != 1:
                null_v = self(x, t, history, commands, unconditional, **field_kwargs)
                evaluations += 1
                v = null_v + cfg_scale * (v - null_v)
            x = x + v / steps
            completed_steps += 1
        self._flow_sampling_readback = dict(requested_steps=steps, euler_steps=completed_steps,
            field_evaluations=evaluations)
        return x * self.target_std + self.target_mean

    def flow_sampling_readback(self):
        """Last successful sampler execution; deliberately outside state_dict."""
        result = getattr(self, '_flow_sampling_readback', None)
        return None if result is None else dict(result)

    def configuration(self):
        model = asdict(self.config)
        if not model["qk_norm"]:
            model.pop("qk_norm")  # Preserve the original checkpoint/resume schema.
        if model["token_layout"] == "joint":
            model.pop("token_layout")  # Old checkpoints remain strictly loadable/resumable.
        if model["action_smooth_weight"] == 0:
            model.pop("action_smooth_weight")  # Preserve v1/v2 checkpoint schemas.
        return {"contract": asdict(self.contract), "model": model}
