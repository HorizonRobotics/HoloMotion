"""Write the standalone raw actor contract used by benchmark adapters."""

from pathlib import Path


def export_policy(checkpoint_path, bundle, args, checkpoint_sha256):
    """Atomically export actor weights without replay or simulator state."""
    import torch

    policy_path = Path(checkpoint_path).with_suffix(".policy.pt")
    actor_config = dict(
        history=args.hist,
        actor=args.actor,
        representation=args.actor_input,
        goal_frames=args.goal_frames,
        goal_stride=getattr(args, "goal_stride", 1),
        kv_reuse=args.kv_reuse,
        num_fine_experts=getattr(args, "actor_fine_experts", 0),
        top_k=getattr(args, "actor_top_k", 0),
    )
    if actor_config["num_fine_experts"]:
        actor_config["router_input"] = "reference_motion"
    if getattr(args, "stage3_residual_gate", "off") != "off":
        actor_config["learned_residual_gate"] = True
    route = bundle["specification"].get("stage2_entmax")
    if route and bundle["schedule"]["vector_steps"] >= route["origin"] + route["hard_step"]:
        actor_config["top_k"] = route["target_top_k"]
    if "routed_expert_output_scale" in bundle:
        actor_config["routed_expert_output_scale"] = bundle["routed_expert_output_scale"]
        progress = bundle.get("stage2_entmax_progress", 1.0)
        if not getattr(args, "stage3_bank", None) or progress == 1:
            actor_config["top_k"] = 2
        if getattr(args, "stage3_bank", None):
            actor_config["routing_progress"] = progress
    temporary = policy_path.with_suffix(".pt.tmp")
    torch.save(
        dict(
            pi=bundle["pi"],
            schedule=bundle["schedule"],
            parent_checkpoint_sha256=checkpoint_sha256,
            actor_config=actor_config,
        ),
        temporary,
    )
    temporary.replace(policy_path)
    return policy_path
