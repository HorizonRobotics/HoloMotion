"""Migrate a shared Transformer to zero-residual trainable experts."""

import torch


def configure_frozen_actor(actor, train_shared=False):
    actor.requires_grad_(train_shared)
    for layer in actor.net.layers:
        dense = layer.num_fine_experts > 0 and layer.top_k == layer.num_fine_experts
        if not dense and (layer.num_fine_experts, layer.top_k) not in ((4, 2), (8, 2)):
            raise ValueError("Unsupported routed expert count or top-k")
        # The dense path produces bf16 under autocast. The routed fallback
        # may promote its zero result to fp32; preserve dense rounding.
        layer.match_shared_dtype = True
        layer.gate_up_proj.requires_grad_(True)
        layer.down_proj.requires_grad_(True)
        layer.router.requires_grad_(True)


@torch.no_grad()
def migrate_shared_actor(actor, source):
    """Copy every source tensor; only new routed tensors remain initialized."""
    target = actor.state_dict()
    copied = set()
    for name, value in target.items():
        old_name = name.replace(".shared_experts.", ".mlp.")
        if old_name in source:
            old = source[old_name]
            if value.shape != old.shape or value.dtype != old.dtype:
                raise ValueError(f"Actor tensor mismatch: {old_name}")
            value.copy_(old)
            copied.add(old_name)
    if copied != set(source):
        raise ValueError(f"Unmapped source tensors: {sorted(set(source) - copied)}")
    actor.load_state_dict(target, strict=True)
    for layer in actor.net.layers:
        layer.down_proj.zero_()
