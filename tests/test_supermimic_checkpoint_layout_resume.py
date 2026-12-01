"""Resource-layout recovery must keep the complete learning contract strict."""

import copy
import hashlib
from pathlib import Path

import pytest

import holomotion.src.algo.supermimic.checkpoint as checkpoint

COMPACT = "holomotion/src/env/reference_tracking/compact_motion.py"
VALIDATOR = "holomotion/src/algo/supermimic/checkpoint.py"
OLD_COMPACT = (
    "7f0edceb4c5b473b9305cba603ff626b6fc50c99cf5a0ea6c6de6e3488095957"
)
PACKED_COMPACT = (
    "22a05a5d16f3bd8975b77938a3cc354cebe7c04f06f5b4517af9afa95afe63f6"
)
OLD_VALIDATOR = (
    "35fd5da6b7110391ed1a7b82957766254d4a0b8a70a1f007791ce9c9be80bbb5"
)


def specifications(parent_compact=OLD_COMPACT):
    before = dict(
        arguments=dict(seed=2, actor_fine_experts=0, actor_top_k=0),
        source_sha256={
            COMPACT: parent_compact,
            VALIDATOR: OLD_VALIDATOR,
            "learner.py": "same learner",
            "physics.py": "same physics",
        },
        input_sha256={"manifest": "same frozen population"},
        generated_model_sha256="same model",
        schedule={"utd": 0.4},
        parameters={"actor": 100},
        actor_observation_dim=256,
        goal_dim=128,
        physics={"dt": 0.005},
        runtime={
            k: "same"
            for k in ["torch", "mujoco", "warp", "mujoco_warp", "torch_cuda"]
        },
    )
    after = copy.deepcopy(before)
    after["source_sha256"][COMPACT] = PACKED_COMPACT
    after["source_sha256"][VALIDATOR] = hashlib.sha256(
        Path(checkpoint.__file__).read_bytes()
    ).hexdigest()
    return before, after


@pytest.mark.parametrize("parent_compact", [OLD_COMPACT, PACKED_COMPACT])
def test_only_known_allocation_layout_transition_is_accepted(parent_compact):
    before, after = specifications(parent_compact)
    original = copy.deepcopy(before)
    assert (
        checkpoint.validate_checkpoint(
            dict(format=checkpoint.FORMAT, specification=before), after
        )
        is False
    )
    assert before == original
    assert after["reference_memory_layout_resume"][
        "compatible_allocation_only"
    ]


def test_same_source_resume_remains_exact():
    before, after = specifications()
    before["source_sha256"] = copy.deepcopy(after["source_sha256"])
    assert (
        checkpoint.validate_checkpoint(
            dict(format=checkpoint.FORMAT, specification=before), after
        )
        is False
    )
    assert "reference_memory_layout_resume" not in after


@pytest.mark.parametrize(
    "change",
    [
        "learner",
        "physics_source",
        "unknown_layout",
        "unknown_parent_validator",
        "forged_current_validator",
        "added_source",
        "seed",
        "input",
        "model",
        "schedule",
        "parameters",
        "physics",
        "runtime",
    ],
)
def test_layout_migration_does_not_relax_other_contracts(change):
    before, after = specifications()
    if change == "learner":
        after["source_sha256"]["learner.py"] = "changed"
    elif change == "physics_source":
        after["source_sha256"]["physics.py"] = "changed"
    elif change == "unknown_layout":
        after["source_sha256"][COMPACT] = "unknown implementation"
    elif change == "unknown_parent_validator":
        before["source_sha256"][VALIDATOR] = "unknown validator"
    elif change == "forged_current_validator":
        after["source_sha256"][VALIDATOR] = "not the running validator"
    elif change == "added_source":
        after["source_sha256"]["new_learner.py"] = "extra"
    elif change == "seed":
        after["arguments"]["seed"] = 3
    elif change == "runtime":
        after["runtime"]["torch"] = "changed"
    else:
        field = {
            "input": "input_sha256",
            "model": "generated_model_sha256",
        }.get(change, change)
        after[field] = "changed"
    with pytest.raises(ValueError):
        checkpoint.validate_checkpoint(
            dict(format=checkpoint.FORMAT, specification=before), after
        )


def test_compact_reference_can_move_to_existing_gpu_storage():
    before, after = specifications()
    before["arguments"].update(
        reference_compact=True, reference_residency="host"
    )
    after["arguments"].update(
        reference_compact=True, reference_residency="gpu"
    )
    original = copy.deepcopy(before)
    assert (
        checkpoint.validate_checkpoint(
            dict(format=checkpoint.FORMAT, specification=before), after
        )
        is False
    )
    assert before == original
    assert after["reference_residency_resume"]["allocation_only"]


@pytest.mark.parametrize(
    "change",
    [
        "not_compact",
        "different_input",
        "different_seed",
        "unknown_source",
        "reverse",
        "precision",
    ],
)
def test_reference_placement_does_not_relax_learning_contract(change):
    before, after = specifications()
    before["arguments"].update(
        reference_compact=True, reference_residency="host", amp="bf16"
    )
    after["arguments"].update(
        reference_compact=True, reference_residency="gpu", amp="bf16"
    )
    if change == "not_compact":
        after["arguments"]["reference_compact"] = False
    elif change == "different_input":
        after["input_sha256"] = {"manifest": "different data"}
    elif change == "different_seed":
        after["arguments"]["seed"] = 4
    elif change == "unknown_source":
        after["source_sha256"]["learner.py"] = "changed learner"
    elif change == "reverse":
        before["arguments"]["reference_residency"] = "gpu"
        after["arguments"]["reference_residency"] = "host"
    else:
        after["arguments"]["amp"] = "fp16"
    with pytest.raises(ValueError):
        checkpoint.validate_checkpoint(
            dict(format=checkpoint.FORMAT, specification=before), after
        )
