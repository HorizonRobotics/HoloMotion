"""Combine the 32 terminal HoloMotion-1.5 specialists in training-group order."""

import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from holomotion.scripts.evaluation.benchmark_checkpoint import build_compact_actor

GROUPS = tuple(
    f"{library}-{number:02d}"
    for library, count in (("smallmix", 1), ("bones", 2), ("chingmu", 5), ("million", 8), ("omni", 16))
    for number in range(1, count + 1)
)
PREFIX = "net.layers.0."
EXPERT_KEYS = tuple(PREFIX + suffix for suffix in ("router.weight", "gate_up_proj", "down_proj", "expert_bias"))
BASE_CONFIG = dict(
    actor="shared_transformer", representation="heft_style",
    history=8, goal_frames=4, goal_stride=5, kv_reuse=True,
)


def read_export(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def verify_outputs(state, config, directory):
    actor = build_compact_actor(state, config, "cpu")
    actor.set_routed_expert_output_scale(1.0)
    layer = actor.net.layers[0]
    generator = torch.Generator().manual_seed(3)
    obs = torch.randn(2, 8, 383, generator=generator) * 0.1
    token = actor.obs_norm(obs)
    features = actor.net._compute_router_hidden(token)
    logits = layer.router(features)
    feedback = torch.randn(obs.shape, generator=generator) * 0.2
    indices = actor.net._reference_indices
    feedback[:, -1, indices] = obs[:, -1, indices]
    other = actor.net._compute_router_hidden(actor.obs_norm(feedback[:, -1]))
    torch.testing.assert_close(layer.router(other), layer.router(features[:, -1]), atol=0, rtol=0)
    for index, group in enumerate(GROUPS):
        source = read_export(directory / f"{group}.policy.pt")
        local = build_compact_actor(source["pi"], source["actor_config"], "cpu")
        local.net.layers[0]._compute_sparse_experts = local.net.layers[0]._compute_with_topk_selection
        offset = slice(index * 32, (index + 1) * 32)
        torch.testing.assert_close(
            logits[..., offset], local.net.layers[0].router(features), atol=1e-6, rtol=1e-5
        )

        def keep_local_logits(_router, _inputs, values):
            masked = torch.full_like(values, -torch.inf)
            masked[..., offset] = values[..., offset]
            return masked

        with layer.router.register_forward_hook(keep_local_logits):
            actual = actor.net.sequence_mu(token)
        expected = local.net.sequence_mu(token)
        if actual.shape != expected.shape or actual.shape[-1] != 29:
            raise ValueError(f"Unexpected action shape for {group}")
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)


@torch.no_grad()
def assemble(parent_path, directory):
    parent = read_export(parent_path)
    parent_config = parent["actor_config"]
    if any(parent_config.get(key) != value for key, value in BASE_CONFIG.items()) or (
        parent_config["num_fine_experts"], parent_config["top_k"]
    ) != (0, 0):
        raise ValueError("Expected the Stage 1 generalist policy export")
    common = {key.replace(".mlp.", ".shared_experts."): value for key, value in parent["pi"].items()}
    pieces = {key: [] for key in EXPERT_KEYS}
    rows = []
    for index, group in enumerate(GROUPS):
        path = directory / f"{group}.policy.pt"
        source = read_export(path)
        config = source["actor_config"]
        expected = dict(BASE_CONFIG, router_input="reference_motion", num_fine_experts=32, top_k=2,
                        routed_expert_output_scale=1.0)
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Expected a completed hard Top-2 specialist export for {group}")
        state = source["pi"]
        if state.keys() != common.keys() | set(EXPERT_KEYS) or any(
            state[key].dtype != value.dtype or not torch.equal(state[key], value)
            for key, value in common.items()
        ):
            raise ValueError(f"Specialist {group} differs from the frozen parent")
        if state[PREFIX + "router.weight"].shape != (32, 144):
            raise ValueError(f"Invalid reference router size for {group}")
        for key in EXPERT_KEYS:
            value = state[key]
            if value.shape[0] != 32 or not value.isfinite().all():
                raise ValueError(f"Invalid expert tensor {key} in {group}")
            if pieces[key] and (value.shape, value.dtype) != (pieces[key][0].shape, pieces[key][0].dtype):
                raise ValueError(f"Expert tensor {key} differs in shape or dtype in {group}")
            pieces[key].append(value)
        with path.open("rb") as stream:
            policy_sha256 = file_digest(stream, "sha256").hexdigest()
        rows.append(dict(group=group, expert_offset=index * 32, expert_count=32,
                         policy_sha256=policy_sha256,
                         checkpoint_sha256=source["parent_checkpoint_sha256"]))
    state = common | {key: torch.cat(values) for key, values in pieces.items()}
    config = dict(BASE_CONFIG, router_input="reference_motion", num_fine_experts=1024, top_k=2)
    verify_outputs(state, config, directory)
    with parent_path.open("rb") as stream:
        parent_sha256 = file_digest(stream, "sha256").hexdigest()
    return dict(
        pi=state,
        actor_config=dict(config, top_k=1024, routed_expert_output_scale=0.0),
        stage2_sources=rows,
        shared_parent_policy={"sha256": parent_sha256},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-policy", type=Path, required=True)
    parser.add_argument("--specialists", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    bank = assemble(args.shared_policy, args.specialists)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(bank, temporary)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
