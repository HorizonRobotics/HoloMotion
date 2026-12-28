"""Resolve the compact actor contract from its export or producer receipt."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def training_command_path(path):
    adjacent = path.with_name("training_command.json")
    if adjacent.is_file():
        return adjacent
    return path.parent.parent.parent / "training_command.json"


def _legacy_config(path, request):
    command_path = training_command_path(path)
    if not command_path.is_file():
        raise ValueError(
            "Legacy export requires producer training_command.json"
        )
    command = json.loads(command_path.read_text())
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("actor", "actor-input", "output"):
        parser.add_argument("--" + flag, required=True)
    for flag in ("hist", "goal-frames", "goal-stride"):
        parser.add_argument("--" + flag, type=int, required=True)
    for flag in ("actor-fine-experts", "actor-top-k"):
        parser.add_argument("--" + flag, type=int, default=0)
    parser.add_argument("--kv-reuse", action=argparse.BooleanOptionalAction)
    args, _ = parser.parse_known_args(command)
    producer = Path(request["producer_workload_root"])
    if args.hist != request["history"] or not Path(args.output).is_relative_to(
        producer
    ):
        raise ValueError("Training command differs from producer receipt")
    return dict(
        history=args.hist,
        representation=args.actor_input,
        goal_frames=args.goal_frames,
        goal_stride=args.goal_stride,
        actor=args.actor,
        kv_reuse=bool(args.kv_reuse),
        num_fine_experts=args.actor_fine_experts,
        top_k=args.actor_top_k,
    )


def load_policy(path, expected_sha=None):
    path = Path(path)
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
        digest = hasher.hexdigest()
        if expected_sha is not None and expected_sha != digest:
            raise ValueError("Checkpoint identity mismatch")
        stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")

    config = state.get("actor_config")
    request_path = path.with_name("request.json")
    if config is None or request_path.is_file():
        request = (
            json.loads(request_path.read_text())
            if request_path.is_file()
            else {}
        )
        if not (
            request.get("format")
            == "supermimic_external_evaluation_request_v1"
            and request.get("ready") is True
            and request.get("policy_sha256") == digest
            and state.get("parent_checkpoint_sha256")
            and request.get("parent_checkpoint_sha256")
            == state["parent_checkpoint_sha256"]
        ):
            raise ValueError(
                "Legacy export requires its matching producer request.json"
            )
        if config is None:
            config = _legacy_config(path, request)
        elif config["history"] != request["history"]:
            raise ValueError(
                "Export history differs from its producer receipt"
            )
    if (
        config["actor"] != "shared_transformer"
        or config["representation"] != "heft_style"
        or (config["goal_frames"], config["goal_stride"]) != (4, 5)
        or type(config["history"]) is not int
        or config["history"] not in (4, 8, 16, 32, 64)
    ):
        raise ValueError(
            f"Unsupported benchmark policy configuration: {config}"
        )
    return state["pi"], config


def build_compact_actor(weights, config, device):
    """Build the compact tracking actor from a verified policy export."""
    from holomotion.src.algo.supermimic.models.transformer import SharedTransformerPolicy

    policy = (
        SharedTransformerPolicy(
            383,
            292,
            hist=config["history"],
            kv_reuse=config["kv_reuse"],
            input_representation="heft_style",
            options={k: config[k] for k in ("num_fine_experts", "top_k")},
        )
        .to(device)
        .eval()
    )
    if config.get("learned_residual_gate", False):
        from holomotion.src.algo.supermimic.models.stage3 import add_residual_gate

        if config["num_fine_experts"] != 1024 or config["top_k"] != 2:
            raise ValueError("Evaluation requires the final hard Top-2 residual gate")
        layer, = policy.net.layers
        add_residual_gate(layer)
    if (
        config.get("router_input"), config["num_fine_experts"], config["top_k"]
    ) == ("reference_motion", 1024, 2):
        for layer in policy.net.layers:
            layer._compute_sparse_experts = layer._compute_with_topk_selection
    policy.load_state_dict(weights, strict=True)
    if "routed_expert_output_scale" in config:
        policy.set_routed_expert_output_scale(config["routed_expert_output_scale"])
    return policy
