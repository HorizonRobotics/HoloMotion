"""The actual native export helper feeds the standalone benchmark loader."""

import hashlib
from types import SimpleNamespace

import pytest
import torch

from holomotion.scripts.evaluation.benchmark_checkpoint import load_policy
from holomotion.scripts.evaluation.supermimic_benchmark_policy import (
    REFERENCE_OFFSETS,
    TensorSuperMimic,
)
from holomotion.src.algo.supermimic.policy_export import export_policy
from holomotion.src.algo.supermimic.transformer import SharedTransformerPolicy
from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES


@pytest.mark.parametrize("history", [8, 32])
def test_native_helper_exports_directly_loadable_actor_without_hook(
    tmp_path, history
):
    args = SimpleNamespace(
        hist=history,
        actor="shared_transformer",
        actor_input="heft_style",
        goal_frames=4,
        goal_stride=5,
        kv_reuse=True,
        actor_fine_experts=0,
        actor_top_k=0,
        checkpoint_evaluation_hook=None,
        skip_evaluation=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        actor = SharedTransformerPolicy(
            383,
            292,
            hist=history,
            kv_reuse=True,
            input_representation="heft_style",
            options=dict(num_fine_experts=0, top_k=0),
        )
    checkpoint = tmp_path / "checkpoint_final.pt"
    checkpoint.write_bytes(b"CPU fixture full checkpoint")
    parent_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    bundle = dict(
        pi=actor.state_dict(),
        schedule=dict(
            vector_steps=100000, world_updates=39974, actor_updates=39474
        ),
        specification={},
        replay="must not enter the policy export",
    )
    path = export_policy(checkpoint, bundle, args, parent_sha)
    assert path.name == "checkpoint_final.policy.pt"
    assert not path.with_name("request.json").exists()
    assert not path.with_suffix(".pt.tmp").exists()
    weights, config = load_policy(path)
    assert config == dict(
        history=history,
        actor="shared_transformer",
        representation="heft_style",
        goal_frames=4,
        goal_stride=5,
        kv_reuse=True,
        num_fine_experts=0,
        top_k=0,
    )
    stored = torch.load(path, map_location="cpu", weights_only=True)
    assert set(stored) == {
        "pi",
        "schedule",
        "parent_checkpoint_sha256",
        "actor_config",
    }
    assert stored["parent_checkpoint_sha256"] == parent_sha
    assert stored["schedule"] == bundle["schedule"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == parent_sha
    for name, value in actor.state_dict().items():
        assert torch.equal(weights[name], value), name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    adapter = TensorSuperMimic(
        tmp_path,
        dict(
            reference_offsets_s=REFERENCE_OFFSETS,
            weights_sha256=digest,
            history=history,
        ),
        G1_JOINT_NAMES,
        2,
        "cpu",
        tmp_path,
        checkpoint=path,
    )
    for name, value in actor.state_dict().items():
        assert torch.equal(adapter.policy.state_dict()[name], value), name
    assert adapter.fresh.all() and not adapter.last.any()


def test_failed_export_preserves_previous_policy(tmp_path, monkeypatch):
    args = SimpleNamespace(
        hist=8,
        actor="shared_transformer",
        actor_input="heft_style",
        goal_frames=4,
        goal_stride=5,
        kv_reuse=True,
    )
    checkpoint = tmp_path / "checkpoint_final.pt"
    path = checkpoint.with_suffix(".policy.pt")
    path.write_bytes(b"previous valid policy")

    def fail_after_partial_write(bundle, temporary):
        temporary.write_bytes(b"partial")
        raise OSError("CPU fixture simulated disk failure")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="disk failure"):
        export_policy(checkpoint, dict(pi={}, schedule={}, specification={}), args, "parent")
    assert path.read_bytes() == b"previous valid policy"
