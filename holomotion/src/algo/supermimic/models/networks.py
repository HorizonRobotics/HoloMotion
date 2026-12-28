# Adapted from zita-ch/supermimic_vibed, commit a1508d42c9d1699a52e8233ab16d08c488441ab9.
# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see LICENSE.vibed.

"""World model, policy (motion encoder + shared decoder), and critic (paper Table A.4)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from holomotion.src.env.reference_tracking.mdp import (
    INV_DIM,
    NUM_J,
    XI_DIM,
    invariant_features,
)
from holomotion.src.env.reference_tracking.rotations import so3_exp, yaw_mat


def mlp(
    inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False
) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps
        self.keep_variance_storage = False

    @torch.no_grad()
    def update(
        self, x: torch.Tensor, *, inputs_finite: bool = False, count_active: bool | None = None
    ):
        x = x.reshape(-1, x.shape[-1]).float()
        if count_active is False:
            return
        if count_active is None and self.count >= self.max_count:
            return
        if getattr(self, "protect_nonfinite_inputs", False) and not inputs_finite:
            finite = torch.isfinite(x).all(-1)
            if not bool(finite.all()):
                x = x[finite]
            if not len(x):
                return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        variance = (
            self.var * self.count + v * n + delta**2 * self.count * n / tot
        ) / tot
        if self.keep_variance_storage:
            # The captured loss reads the live variance at a fixed address.
            self.var.copy_(variance)
        else:
            self.var = variance
        self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J

# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


def integrate_velocity_delta(S, delta, dt, coeff):
    """Integrate current-root-frame velocity deltas at a control boundary.

    Root v is the free-joint origin velocity, not center-of-mass velocity.
    Pose uses the semi-implicit substep composition coefficient; next world
    velocities use the full delta. The original 71-D state contract is kept.
    """
    p, R, v, w, q, qd = S
    dv, dw, dqd = delta.split((3, 3, NUM_J), dim=-1)
    dv_world = (R @ dv.unsqueeze(-1)).squeeze(-1)
    dw_world = (R @ dw.unsqueeze(-1)).squeeze(-1)
    w_body = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
    return (
        p + (v + coeff * dv_world) * dt,
        R @ so3_exp((w_body + coeff * dw) * dt),
        v + dv_world,
        w + dw_world,
        q + (qd + coeff * dqd) * dt,
        qd + dqd,
    )


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments."""

    def __init__(
        self, hidden=(2048, 2048, 2048), *, context_encoder=None, context_extra=0,
        prediction_mode="state_delta", control_dt=0.02, control_substeps=4,
        activation="silu",
    ):
        super().__init__()
        if prediction_mode not in ("state_delta", "velocity_integrator"):
            raise ValueError("Unknown world-model prediction mode")
        if (
            not math.isfinite(control_dt) or control_dt <= 0
            or type(control_substeps) is not int or control_substeps < 1
        ):
            raise ValueError("Invalid world-model integration timing")
        self.prediction_mode = prediction_mode
        self.control_dt = float(control_dt)
        self.substep_coeff = (control_substeps + 1) / (2 * control_substeps)
        self.context_encoder = context_encoder
        self.in_dim = (
            INV_DIM
            + NUM_J
            + (
                XI_DIM + context_extra
                if context_encoder is None
                else context_encoder.output_dim
            )
        )
        if activation not in ("silu", "gelu"):
            raise ValueError("Unknown WM activation")
        self.activation = activation
        self.net = mlp(
            self.in_dim, list(hidden), WM_OUT,
            act=nn.SiLU if activation == "silu" else nn.GELU, layer_norm=True,
        )
        if prediction_mode == "velocity_integrator":
            # Build the original head first, preserving subsequent Actor/Critic
            # initialization and all hidden WM tensors for matched-seed runs.
            original_head = self.net[-1]
            head = nn.Linear(original_head.in_features, 6 + NUM_J, device="meta")
            head.weight = nn.Parameter(original_head.weight[: 6 + NUM_J].clone())
            head.bias = nn.Parameter(original_head.bias[: 6 + NUM_J].clone())
            self.net[-1] = head
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)

    def inputs(self, S, a, xi_n):
        if getattr(self, "context_encoder", None) is not None:
            xi_n = self.context_encoder(xi_n)
        return torch.cat((invariant_features(S), a, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        """Frame-local increments from S to S1 (the regression targets)."""
        from holomotion.src.env.reference_tracking.rotations import so3_log

        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def step(self, S, a, xi_n):
        p, R, v, w, q, qd = S
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, xi_n)))
        if self.prediction_mode == "velocity_integrator":
            # Preserve the original 70-D transition statistics and loss scales.
            # The network predicts only their dv/dw/dqd subset in physical units.
            std, mean = self.out_norm.std(), self.out_norm.mean
            d = y * torch.cat((std[6:12], std[41:]))
            d = d + torch.cat((mean[6:12], mean[41:]))
            return integrate_velocity_delta(
                S, d, self.control_dt, self.substep_coeff
            )
        d = y * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        return (p1, R1, v1, w1, q + dq, qd + dqd)

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        from holomotion.src.env.reference_tracking.rotations import so3_log

        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh."""

    def __init__(
        self, obs_dim: int, goal_dim: int, hist: int = 10, z_dim: int = 32
    ):
        super().__init__()
        self.hist = hist
        self.enc = mlp(goal_dim, [2048, 1024, 512, 256], z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, [2048, 1024, 512, 256], NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(
        self, obs_hist: torch.Tensor, goal: torch.Tensor
    ) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        z = torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))
        o = self.obs_norm(obs_hist).flatten(-2)
        return run_mlp(self.dec, torch.cat((z, o), -1))


class Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
