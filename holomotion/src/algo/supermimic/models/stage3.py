"""Stage 3 reference-only distillation and bounded-memory 1024-expert routing."""

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from holomotion.src.algo.supermimic.models.reference_router import reference_motion_indices
from holomotion.src.algo.supermimic.models.stage2_entmax import smoothstep, torch_entmax_route

DENSE_FRACTION = 0.075
HARD_FRACTION = 0.825


def active_ramp(progress):
    return (
        smoothstep(progress / HARD_FRACTION),
        smoothstep((progress - DENSE_FRACTION) / (HARD_FRACTION - DENSE_FRACTION)),
    )


@torch.no_grad()
def _calibration(actor, mdp, robot_urdf, path):
    from holomotion.src.env.reference_tracking.mdp import XI_DIM
    from holomotion.src.env.reference_tracking.motion import MotionLib
    from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES, action_scale

    labels = json.loads(path.with_suffix(".teachers.json").read_bytes())
    device = actor.obs_norm.mean.device
    motion = MotionLib.from_hdf5(path, mdp.kin, robot_urdf, device)
    motion.goal_stride = 5
    indices = torch.as_tensor(
        reference_motion_indices(actor.input_representation, mdp.obs_dim), device=device
    )
    group_ids = torch.tensor([labels[name] for name in motion.names], device=device)
    frames = motion.clip_start[:, None] + 8 + (
        (motion.clip_end - motion.clip_start - 33)[:, None]
        * torch.linspace(0, 1, 4, device=device)
    ).long()
    if (motion.clip_end - motion.clip_start < 44).any():
        raise ValueError("Calibration clip is too short")
    frames = frames.flatten()
    scales = torch.tensor([action_scale(name) for name in G1_JOINT_NAMES], device=device)
    previous = (motion.q[frames - 1] - mdp.default_q) / scales
    context = torch.zeros((len(frames), XI_DIM + 1), device=device)
    context[:, 0] = 0.75
    original_motion = mdp.motion
    mdp.motion = motion
    try:
        obs = mdp.obs(motion.ref_state(frames), previous, context, frames)
        features = actor.obs_norm(obs).index_select(-1, indices)
    finally:
        mdp.motion = original_motion
    return features, group_ids.repeat_interleave(4)


def add_residual_gate(layer, *, start_closed=False):
    """Create a reference-only gate, optionally starting exactly at zero."""
    router_weight = layer.router.weight
    layer.residual_gate = torch.nn.Linear(
        router_weight.shape[1], 1, device=router_weight.device, dtype=torch.float32
    )
    with torch.no_grad():
        layer.residual_gate.weight.zero_()
        layer.residual_gate.bias.fill_(-3.0 if start_closed else -2.4)


def torch_residual_scale(gate, reference):
    with torch.autocast(device_type=reference.device.type, enabled=False):
        return ((gate(reference.float()) + 3.0) / 6.0).clamp(0.0, 1.0)


def residual_gate_ramp(progress, mode):
    """Keep the original sparsity clock, independent of the learned amplitude."""
    _, sparsity = active_ramp(progress)
    return 1.0, 1.0 if mode == "warmstart" else sparsity


def _distill(learner, args, mdp, actor, source):
    features, groups = _calibration(learner.pi, mdp, args.robot_urdf, args.stage3_calibration)
    teacher = source.to(learner.dev)
    teacher_ids, teacher_probs = teacher_targets(teacher, [32] * 32, features, groups)

    def agreement():
        top = actor.router(features).topk(2, dim=-1).indices
        return float((teacher_ids[:, :, None] == top[:, None, :]).any(-1).float().mean())

    with torch.no_grad():
        before = agreement()
    observed = torch.unique(groups).tolist()
    if args.stage3_residual_gate == "fresh" and len(observed) >= 32:
        raise ValueError("The six-library gate may only distill six-library reference examples")
    distill_router(
        actor.router, actor.router.parameters(), teacher, [32] * 32, features, groups,
        seed=args.seed, teacher_groups=observed if args.stage3_residual_gate == "fresh" else None,
    )
    with torch.no_grad():
        after = agreement()
        cross_entropy = _distillation_loss(actor.router(features), teacher_ids, teacher_probs)
    return dict(
        calibration_rows=len(features),
        teachers=len(observed),
        router_input_dim=features.shape[-1],
        teacher_top2_recall_before=before,
        teacher_top2_recall_after=after,
        teacher_cross_entropy=float(cross_entropy),
    )


def initialize(learner, args, mdp):
    """Load the pinned actor and continue ordinary Critic and dynamics updates."""
    bank = torch.load(args.stage3_bank, map_location="cpu", mmap=True, weights_only=True)
    actor, = learner.pi.net.layers
    source = bank["pi"]["net.layers.0.router.weight"]
    spec = bank["actor_config"]
    if (
        source.shape != (1024, 144)
        or spec["router_input"] != "reference_motion"
        or spec["history"] != args.hist
        or spec["representation"] != args.actor_input
        or spec["goal_frames"] != args.goal_frames
        or spec["goal_stride"] != args.goal_stride
        or [row["expert_offset"] for row in bank["stage2_sources"]] != list(range(0, 1024, 32))
    ):
        raise ValueError("Invalid Stage 3 expert bank")
    parent = torch.load(
        args.stage3_parent_training, map_location="cpu", mmap=True, weights_only=False
    )
    mode = getattr(args, "stage3_residual_gate", "off")
    if mode == "warmstart" and parent.get("stage2_entmax_progress") != 1.0:
        raise ValueError("The gate warmstart requires a completed hard Top-2 Stage 3 checkpoint")
    learner.pi.load_state_dict(parent["pi"] if mode == "warmstart" else bank["pi"], strict=True)
    learner.wm.load_state_dict(parent["wm"], strict=True)
    learner.critic.load_state_dict(parent["critic"], strict=True)
    learner.pi.requires_grad_(False)
    actor.router.requires_grad_(True)
    actor.gate_up_proj.requires_grad_(args.stage3_train_experts)
    actor.down_proj.requires_grad_(args.stage3_train_experts)
    learner.pi.set_routed_expert_output_scale(0.0 if mode == "off" else 1.0)
    metrics = {} if mode == "warmstart" else _distill(learner, args, mdp, actor, source)
    if mode != "off":
        if mode != "joint":
            actor.router.requires_grad_(False)
        add_residual_gate(actor, start_closed=mode == "joint")
    print(json.dumps(dict(
        phase="stage3_router_distilled" if mode == "off" else "stage3_residual_gate_ready",
        gate_initialization=mode,
        **metrics,
        trainable_actor_parameters=[n for n, p in learner.pi.named_parameters() if p.requires_grad],
        world_trainable=all(p.requires_grad for p in learner.wm.parameters()),
        critic_trainable=all(p.requires_grad for p in learner.critic.parameters()),
    )), flush=True)


def torch_ffn(layer, x, reference, *, return_routing_debug=False):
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


def jax_selected(x, gate_up, down, ids, probs):
    import jax
    import jax.numpy as jnp

    width = x.shape[-1]
    flat = x.reshape(-1, width)
    indices = ids.reshape(-1, 2)
    weights = probs.reshape(-1, 2)
    tile = min(32, flat.shape[0])
    flat = flat.reshape(-1, tile, width)
    indices = indices.reshape(-1, tile, 2)
    weights = weights.reshape(-1, tile, 2)

    def apply(inputs):
        tokens, indices, weights = inputs
        first = gate_up[indices]
        second = down[indices]
        values = jnp.einsum("td,tkdh->tkh", tokens, first)
        a, b = jnp.split(values, 2, axis=-1)
        values = jnp.einsum("tkh,tkhd->tkd", jax.nn.silu(a) * b, second)
        return (values.astype(jnp.float32) * weights[..., None]).sum(axis=1)

    return jax.lax.map(jax.checkpoint(apply, prevent_cse=False),
                       (flat, indices, weights)).reshape(x.shape)


def jax_dense(x, gate_up, down, weights):
    import jax
    import jax.numpy as jnp

    chunk = min(8, gate_up.shape[0])
    banks = gate_up.reshape(-1, chunk, *gate_up.shape[1:])
    projections = down.reshape(-1, chunk, *down.shape[1:])
    mixing = jnp.moveaxis(weights.reshape(*weights.shape[:-1], -1, chunk), -2, 0)

    def apply(result, inputs):
        first, second, weight = inputs
        gate, up = jnp.split(jnp.einsum("btd,edh->bteh", x, first), 2, axis=-1)
        values = jnp.einsum("bteh,ehd->bted", jax.nn.silu(gate) * up, second)
        contribution = jnp.einsum("bted,bte->btd", values.astype(jnp.float32), weight)
        return result + contribution, None

    total, _ = jax.lax.scan(jax.checkpoint(apply, prevent_cse=False),
                            jnp.zeros(x.shape, jnp.float32), (banks, projections, mixing))
    return total


def _layout(weight, group_sizes):
    if weight.ndim != 2 or any(n < 2 for n in group_sizes):
        raise ValueError("Every specialist group needs at least two experts")
    if sum(group_sizes) != weight.shape[0]:
        raise ValueError("The expert layout does not cover the router rows")
    return weight.detach().float()


def _validate_features(weight, features):
    if features.ndim != 2 or features.shape[1] != weight.shape[1] or not len(features):
        raise ValueError("Expected a nonempty batch of frozen router features")
    features = features.detach().to(device=weight.device, dtype=torch.float32)
    if not torch.isfinite(features).all():
        raise ValueError("Calibration features contain nonfinite values")
    return features


@torch.no_grad()
def teacher_targets(weight, group_sizes, features, groups):
    """Return the two teacher IDs and weights in the common expert ordering."""
    weight = _layout(weight, group_sizes)
    features = _validate_features(weight, features)
    if groups.ndim != 1 or len(groups) != len(features) or groups.dtype != torch.long:
        raise ValueError("Provide one integer teacher group per feature row")
    groups = groups.to(weight.device)
    if (groups < 0).any() or (groups >= len(group_sizes)).any():
        raise ValueError("Teacher group index outside the expert layout")
    ids = torch.empty((len(features), 2), device=weight.device, dtype=torch.long)
    probs = torch.empty_like(ids, dtype=torch.float32)
    offset = 0
    for group, block in enumerate(weight.split(group_sizes, dim=0)):
        rows = groups == group
        values, local_ids = F.linear(features[rows], block).topk(2, dim=-1)
        ids[rows] = local_ids + offset
        probs[rows] = values.softmax(dim=-1)
        offset += len(block)
    return ids, probs


def target_cross_entropy(weight, features, ids, probs):
    return _distillation_loss(F.linear(features, weight), ids, probs)


def _distillation_loss(logits, ids, probs):
    log_probs = F.log_softmax(logits, dim=-1)
    return -(probs * log_probs.gather(1, ids)).sum(-1).mean()


def distill_router(
    router_logits, parameters, source, group_sizes, features, groups, *, seed=3,
    updates=300, samples_per_group=16, lr=1e-3, teacher_groups=None,
):
    """Fit a global student to balanced batches of local hard Top-2 teachers."""
    if groups is None or updates < 1 or samples_per_group < 1:
        raise ValueError("Distillation requires teacher groups and a positive update budget")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Distillation learning rate must be positive and finite")
    features = _validate_features(source, features)
    ids, probs = teacher_targets(source, group_sizes, features, groups)
    groups = groups.to(source.device)
    observed = range(len(group_sizes)) if teacher_groups is None else teacher_groups
    rows = [(groups == g).nonzero(as_tuple=True)[0] for g in observed]
    if any(not len(candidates) for candidates in rows):
        raise ValueError("Calibration data must contain every teacher group")
    rng = torch.Generator(device=source.device).manual_seed(seed)
    parameters = tuple(parameters)
    with torch.enable_grad():
        optimizer = torch.optim.Adam(parameters, lr=lr)
        for _ in range(updates):
            ix = torch.cat([
                candidates[torch.randint(len(candidates), (samples_per_group,),
                                         device=source.device, generator=rng)]
                for candidates in rows
            ])
            optimizer.zero_grad(set_to_none=True)
            loss = _distillation_loss(router_logits(features[ix]), ids[ix], probs[ix])
            loss.backward()
            optimizer.step()
    if not all(torch.isfinite(parameter).all() for parameter in parameters):
        raise FloatingPointError("Router distillation produced nonfinite weights")
