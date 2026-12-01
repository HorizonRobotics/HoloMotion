import hashlib
import json

import pytest
import torch

from holomotion.scripts.evaluation.benchmark_checkpoint import load_policy


@pytest.mark.parametrize("history", [4, 8, 16, 32, 64])
def test_exported_and_legacy_contracts_match(tmp_path, history):
    config = dict(
        actor="shared_transformer",
        history=history,
        representation="heft_style",
        kv_reuse=True,
        goal_frames=4,
        goal_stride=5,
        num_fine_experts=0,
        top_k=0,
    )
    path = tmp_path / "evaluation_requests/step_0100000/policy.pt"
    path.parent.mkdir(parents=True)
    bundle = dict(pi={}, parent_checkpoint_sha256="parent")
    torch.save(dict(bundle, actor_config=config), path)
    assert load_policy(path) == ({}, config)
    torch.save(bundle, path)
    with pytest.raises(ValueError, match="producer request"):
        load_policy(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    request = dict(
        format="supermimic_external_evaluation_request_v1",
        ready=True,
        history=history,
        policy_sha256=sha,
        parent_checkpoint_sha256="parent",
        producer_workload_root=str(tmp_path),
    )
    receipt = path.with_name("request.json")
    receipt.write_text(json.dumps(request))
    cmd = [
        "--hist",
        "8",
        "--hist",
        str(history),
        "--goal-frames",
        "4",
        "--goal-stride",
        "5",
        "--actor",
        config["actor"],
        "--actor-input",
        config["representation"],
        "--output",
        str(tmp_path / "async/training"),
        "--kv-reuse",
    ]
    (tmp_path / "training_command.json").write_text(json.dumps(cmd))
    assert load_policy(path, sha) == ({}, config)
    receipt.write_text(json.dumps(dict(request, history=history + 1)))
    with pytest.raises(ValueError, match="Training command"):
        load_policy(path)
    receipt.write_text(json.dumps(dict(request, policy_sha256="other")))
    with pytest.raises(ValueError, match="matching producer"):
        load_policy(path)
