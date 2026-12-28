"""Pure tensor routing helpers for Entmax and residual-gated MoE blocks."""

import math
import torch
from torch.nn import functional as F


def torch_entmax_route(logits: torch.Tensor, progress: float, top_k: int) -> torch.Tensor:
    """Compute the transition gate for a PyTorch collection or learner."""
    scores = logits.float()
    if progress <= 0:
        return scores.softmax(-1)
    values, ids = scores.topk(top_k, dim=-1)
    hard = torch.zeros_like(scores).scatter(-1, ids, values.softmax(-1))
    if progress >= 1:
        return hard

    beta = progress
    shifted = scores - scores.amax(dim=-1, keepdim=True).detach()

    def weights(threshold):
        delta = beta * (shifted - threshold)
        return torch.where(
            delta > -1,
            torch.exp(torch.log1p(delta.clamp_min(-1 + 1e-7)) / beta),
            0.0,
        )

    with torch.no_grad():
        low = torch.zeros_like(shifted[..., :1])
        high = torch.full_like(low, math.log(scores.shape[-1]))
        for _ in range(18):
            mid = (low + high) * 0.5
            above = weights(mid).sum(-1, keepdim=True) > 1
            low, high = torch.where(above, mid, low), torch.where(above, high, mid)
        threshold = (low + high) * 0.5
        slope = weights(threshold).pow(1 - beta)
        slope = slope / slope.sum(-1, keepdim=True).clamp_min(1e-20)

    threshold = threshold + ((shifted - shifted.detach()) * slope).sum(-1, keepdim=True)
    soft = weights(threshold)
    soft = soft / soft.sum(-1, keepdim=True)
    return torch.lerp(soft, hard, progress)


def torch_residual_scale(gate: torch.nn.Module, reference: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=reference.device.type, enabled=False):
        return ((gate(reference.float()) + 3.0) / 6.0).clamp(0.0, 1.0)


def torch_ffn(layer: torch.nn.Module, x: torch.Tensor, reference: torch.Tensor | None, *, return_routing_debug: bool = False):
    if reference is None:
        raise ValueError("Stage 3 routing requires the reference motion input")
    shared = layer.shared_experts(x)
    scale = getattr(layer, "routed_expert_output_scale", 1.0)
    measure = getattr(layer, "stage2_measure_routing", False)
    if scale == 0 and not measure and not return_routing_debug:
        return layer.mlp_dropout(shared)
    gate = getattr(layer, "residual_gate", None)
    if gate is not None:
        scale = torch_residual_scale(gate, reference)

    logits = layer.router(reference).float()
    phase = getattr(layer, "stage2_entmax_progress", 0.0)
    if layer.top_k == 2:
        selected, ids = logits.topk(2, dim=-1)
        weights = selected.softmax(dim=-1)
        routed = layer._compute_sparse_experts(x, ids, weights.to(shared.dtype))
    else:
        weights = torch_entmax_route(logits, phase, 2)
        routed = torch.zeros_like(shared, dtype=torch.float32)
        for first, second, mix in zip(
            layer.gate_up_proj.split(8), layer.down_proj.split(8),
            weights.split(8, dim=-1), strict=True,
        ):
            activation, up = torch.einsum(
                "btd,edh->bteh", x, first
            ).chunk(2, dim=-1)
            value = torch.einsum(
                "bteh,ehd->bted", F.silu(activation) * up, second
            )
            routed = routed + torch.einsum("bted,bte->btd", value.float(), mix)
        if return_routing_debug:
            ids = logits.topk(layer.top_k, dim=-1).indices
    if measure:
        active = (weights.detach() > 0).sum(-1).float().mean()
        layer.stage2_stats = dict(
            router_active_nonshared_experts=active,
            router_zero_weight_fraction=1 - active / layer.num_fine_experts,
            router_top2_weight_mass=weights.detach().topk(2, dim=-1).values.sum(-1).mean(),
        )
        if gate is not None:
            layer.stage2_stats.update(
                residual_gate_mean=scale.mean(),
                residual_gate_zero_fraction=(scale == 0).float().mean(),
                residual_gate_one_fraction=(scale == 1).float().mean(),
            )
    if gate is not None:
        scale = scale.to(shared.dtype)
    output = layer.mlp_dropout(shared + routed.to(shared.dtype) * scale)
    return (output, ids, logits) if return_routing_debug else output
