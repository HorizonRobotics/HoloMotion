"""MLP actors for matched direct-regression and conditional-flow experiments."""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.models.policies.flow.dit import JointStateActionDiT
from holomotion.src.models.policies.flow.dit import validate_flow_steps


@dataclass
class MLPConfig:
    architecture: str = "mlp_flow"
    width: int = 1024
    depth: int = 4
    command_dropout: float = 0.1
    action_smooth_weight: float = 0.0


class MLPTracker(JointStateActionDiT):
    """Share conditioning, normalization and trajectory layout across both actors.

    Direct regression ignores latent/time inputs. Keeping zero-filled columns
    gives both variants exactly the same parameter shapes and hidden capacity.
    The shared state prediction is an auxiliary BC head; control executes the
    first action frame, exactly as for the existing DiT student.
    """

    def __init__(self, contract=None, config=None):
        nn.Module.__init__(self)
        self.contract = (contract or TrajectoryContract()).validate()
        self.config = config or MLPConfig()
        c, m = self.contract, self.config
        if m.architecture not in ("mlp_flow", "mlp_direct"):
            raise ValueError("Unknown MLP actor architecture")
        if type(m.width) is not int or type(m.depth) is not int or min(m.width, m.depth) < 1:
            raise ValueError("MLP width and depth must be positive integers")
        if not 0 <= m.command_dropout < 1:
            raise ValueError("Invalid command dropout")
        if not math.isfinite(m.action_smooth_weight) or m.action_smooth_weight < 0:
            raise ValueError("Invalid action smoothness weight")
        self.sampling_kind = "direct" if m.architecture == "mlp_direct" else "flow"
        width_in = c.history_steps * c.proprio_dim + c.command_frames * c.command_dim
        width_in += c.horizon * c.token_dim + 1
        layers = [nn.Linear(width_in, m.width), nn.SiLU()]
        for _ in range(m.depth - 1):
            layers += [nn.Linear(m.width, m.width), nn.SiLU()]
        self.backbone = nn.Sequential(*layers)
        self.output_projection = nn.Linear(m.width, c.horizon * c.token_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.null_command = nn.Parameter(torch.zeros(1, c.command_frames, c.command_dim))
        self.register_buffer("target_mean", torch.zeros(c.token_dim))
        self.register_buffer("target_std", torch.ones(c.token_dim))
        self.register_buffer("history_mean", torch.zeros(c.proprio_dim))
        self.register_buffer("history_std", torch.ones(c.proprio_dim))

    def forward(self, x, t, history, commands, drop_command=None):
        c = self.contract
        if tuple(x.shape[1:]) != (c.horizon, c.token_dim):
            raise ValueError("Unexpected state-action token dimensions")
        if tuple(history.shape[1:]) != (c.history_steps, c.proprio_dim):
            raise ValueError("Unexpected proprioceptive history dimensions")
        if tuple(commands.shape[1:]) != (c.command_frames, c.command_dim):
            raise ValueError("Unexpected command dimensions")
        values = commands[..., :c.num_links * 9].reshape(*commands.shape[:-1], c.num_links, 9)
        mask = commands[..., c.num_links * 9:c.num_links * 10]
        valid = commands[..., -2:-1]
        values = torch.where((mask[..., None] > 0) & (valid[..., None] > 0), values, torch.zeros_like(values))
        height = torch.where((mask[..., :1] > 0) & (valid > 0), commands[..., -1:], torch.zeros_like(valid))
        clean = torch.cat([values.flatten(-2), mask * valid, commands[..., -3:-1], height], -1)
        if drop_command is None:
            drop_command = (torch.rand(x.shape[0], device=x.device) < self.config.command_dropout) if self.training else torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
        clean = torch.where(drop_command[:, None, None], self.null_command.expand_as(clean), clean)
        normalized_history = (history - self.history_mean) / self.history_std
        if self.sampling_kind == "direct":
            x, t = torch.zeros_like(x), torch.zeros_like(t)
        features = torch.cat((normalized_history.flatten(1), clean.flatten(1), x.flatten(1), t[:, None]), -1)
        return self.output_projection(self.backbone(features)).reshape(x.shape[0], c.horizon, c.token_dim)

    def flow_loss(self, target, history, commands, valid, *, state_weight=1.0, action_weight=1.0, velocity_model=None):
        """Compatibility entry; direct mode uses regression, never flow targets."""
        if self.sampling_kind == "flow":
            return super().flow_loss(target, history, commands, valid, state_weight=state_weight,
                                     action_weight=action_weight, velocity_model=velocity_model)
        target = (target - self.target_mean) / self.target_std
        prediction = (velocity_model or self)(torch.zeros_like(target), target.new_zeros(len(target)), history, commands)
        error = (prediction - target).square()
        weights = valid[..., None].to(error)
        denom = weights.sum().clamp_min(1)
        state_loss = (error[..., :self.contract.state_dim] * weights).sum() / (denom * self.contract.state_dim)
        action_loss = (error[..., self.contract.state_dim:] * weights).sum() / (denom * self.contract.num_actions)
        loss = state_weight * state_loss + action_weight * action_loss
        result = dict(loss=loss, state_loss=state_loss, action_loss=action_loss)
        if self.config.action_smooth_weight > 0:
            pair_valid = (valid[:, 1:] * valid[:, :-1]).to(error)
            delta = prediction[:, 1:, self.contract.state_dim:] - prediction[:, :-1, self.contract.state_dim:]
            smooth = (delta.square() * pair_valid[..., None]).sum() / (pair_valid.sum().clamp_min(1) * self.contract.num_actions)
            weighted = self.config.action_smooth_weight * smooth
            result.update(loss=loss + weighted, flow_loss=loss, smooth_loss=smooth, weighted_smooth_loss=weighted)
        return result

    def sample_differentiable(self, history, commands, *, steps=8, cfg_scale=1.0, noise=None):
        if self.sampling_kind == "flow":
            return super().sample_differentiable(history, commands, steps=steps, cfg_scale=cfg_scale, noise=noise)
        steps = validate_flow_steps(steps)
        if cfg_scale != 1.0:
            raise ValueError("Direct actor has no classifier-free guidance")
        c = self.contract
        zero = history.new_zeros(len(history), c.horizon, c.token_dim)
        prediction = self(zero, history.new_zeros(len(history)), history, commands,
                          torch.zeros(len(history), device=history.device, dtype=torch.bool))
        self._flow_sampling_readback = dict(sampler="direct", requested_steps=steps, euler_steps=0, field_evaluations=1)
        return prediction * self.target_std + self.target_mean

    def configuration(self):
        return {"contract": asdict(self.contract), "model": asdict(self.config)}
