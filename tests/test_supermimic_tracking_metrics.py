from copy import deepcopy

import pytest
import torch

from holomotion.src.evaluation.reference_tracking.tracking_metrics import (
    compare_tracking_prefixes,
)


def trace(prefix=2, order=("a", "b")):
    proto = {
        k: "same"
        for k in (
            "mode",
            "model_sha256",
            "installed_source_pin_sha256",
            "implementation_sha256",
            "tracking_evaluator_sha256",
            "failure_handling",
        )
    }
    rows = {
        "a": (
            [10.0, 20.0, 900.0, 1000.0],
            [True] * prefix + [False] * (4 - prefix),
        ),
        "b": ([30.0, 40.0], [True, True]),
    }
    lengths = [len(rows[n][0]) + 1 for n in order]
    starts = [0, lengths[0]]
    return {
        "clip_names": list(order),
        "clip_length": torch.tensor(lengths),
        "clip_start": torch.tensor(starts),
        "control_interval_s": 0.02,
        "clip_failed": torch.tensor([n == "a" for n in order]),
        "first_failure_step": torch.tensor(
            [prefix if n == "a" else -1 for n in order]
        ),
        "evaluation_protocol": proto,
        "clip_id": torch.tensor(
            [i for i, n in enumerate(order) for _ in rows[n][0]]
        ),
        "reference_frame": torch.tensor(
            [
                starts[i] + j + 1
                for i, n in enumerate(order)
                for j in range(len(rows[n][0]))
            ]
        ),
        "legacy_scored": torch.tensor([x for n in order for x in rows[n][1]]),
        "global_tracked_body_error_mm": torch.tensor(
            [x for n in order for x in rows[n][0]]
        ),
        "root_position_error_mm": torch.tensor(
            [x / 2 for n in order for x in rows[n][0]]
        ),
    }


def test_common_prefix_uses_earlier_failure_and_matches_clips_by_name():
    r, c = trace(2), trace(3, order=("b", "a"))
    c["global_tracked_body_error_mm"] += 2
    x = compare_tracking_prefixes(r, c)
    assert x["all_clip_common_prefixes"]["clips"] == 2
    assert x["all_clip_common_prefixes"]["common_steps"] == 4
    assert x["all_clip_common_prefixes"]["reference_body_error_mm"] == 25
    assert x["all_clip_common_prefixes"]["candidate_body_error_mm"] == 27
    assert x["both_completed_clips"]["clips"] == 1
    assert x["both_completed_clips"]["reference_body_error_mm"] == 35


@pytest.mark.parametrize(
    "mutation", ["actuator", "missing_frame", "noncontiguous", "nonfinite"]
)
def test_incomparable_or_invalid_traces_are_rejected(mutation):
    r, c = trace(), deepcopy(trace())
    if mutation == "actuator":
        c["evaluation_protocol"]["model_sha256"] = "different"
    elif mutation == "missing_frame":
        c["reference_frame"][1] = c["reference_frame"][0]
    elif mutation == "noncontiguous":
        c["legacy_scored"][:4] = torch.tensor([True, False, True, False])
    else:
        c["root_position_error_mm"][0] = float("nan")
    with pytest.raises(ValueError):
        compare_tracking_prefixes(r, c)


def test_last_frame_failure_is_not_a_common_success():
    x = compare_tracking_prefixes(trace(4), trace(4))
    assert x["clips"][0]["common_steps"] == 4
    assert not x["clips"][0]["both_completed"]
    assert x["both_completed_clips"]["clips"] == 1


def test_cli_selects_single_pass_evaluator():
    from holomotion.scripts.training.holomotion_1_5_runner import build_parser
    from holomotion.src.algo.supermimic.backends import evaluator_class

    args = build_parser().parse_args(
        [
            "--manifest",
            "motion.json",
            "--robot-urdf",
            "g1.urdf",
            "--output",
            "out",
            "--eval-continue-after-failure",
        ]
    )
    assert args.eval_continue_after_failure
    selected = evaluator_class(args)
    assert selected.keywords["continue_after_failure"] is True
