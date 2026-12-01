"""Two score views and paired valid prefixes from one full evaluation."""

import math
from statistics import mean

import torch


def metric_views(clips):
    """Equal-clip aggregates; include the triggering failure frame."""
    if not clips or any(
        c["evaluated_steps"] != c["planned_steps"] for c in clips
    ):
        raise ValueError(
            "Both metric views require complete reference coverage"
        )
    if any(not 0 < c["executed_steps"] <= c["planned_steps"] for c in clips):
        raise ValueError("Invalid first-failure prefix length")
    for c in clips:
        if c["failed"]:
            if c["first_failure_step"] != c["executed_steps"]:
                raise ValueError("First failure disagrees with scored prefix")
        elif (
            c["first_failure_step"] is not None
            or c["executed_steps"] != c["planned_steps"]
        ):
            raise ValueError("Successful trial has a truncated prefix")
    fields = (
        "normalized_return",
        "full_trajectory_normalized_return",
        "mean_global_tracked_body_error_mm",
        "mean_root_position_error_mm",
        "mean_global_tracked_body_error_mm_until_failure",
        "mean_root_position_error_mm_until_failure",
    )
    if any(not math.isfinite(c[k]) for c in clips for k in fields):
        raise ValueError("Metric views require finite measurements")
    return {
        "first_failure": {
            "trials": len(clips),
            "success": sum(not c["failed"] for c in clips),
            "completion_pct": 100
            * mean(c["executed_steps"] / c["planned_steps"] for c in clips),
            "normalized_return": mean(c["normalized_return"] for c in clips),
            "body_error_mm": mean(
                c["mean_global_tracked_body_error_mm_until_failure"]
                for c in clips
            ),
            "root_error_mm": mean(
                c["mean_root_position_error_mm_until_failure"] for c in clips
            ),
        },
        "full_trajectory": {
            "trials": len(clips),
            "evaluation_coverage_pct": 100.0,
            "normalized_return": mean(
                c["full_trajectory_normalized_return"] for c in clips
            ),
            "body_error_mm": mean(
                c["mean_global_tracked_body_error_mm"] for c in clips
            ),
            "root_error_mm": mean(
                c["mean_root_position_error_mm"] for c in clips
            ),
        },
    }


def _timeline(trace):
    names = list(trace["clip_names"])
    if not names or len(set(names)) != len(names):
        raise ValueError("Trace requires unique clip names")
    columns = {
        k: torch.as_tensor(trace[k]).detach().cpu()
        for k in (
            "clip_id",
            "reference_frame",
            "global_tracked_body_error_mm",
            "root_position_error_mm",
        )
    }
    n = len(columns["clip_id"])
    if any(v.shape != (n,) for v in columns.values()):
        raise ValueError("Per-frame measurements must have matching lengths")
    valid = torch.as_tensor(
        trace.get("legacy_scored", torch.ones(n, dtype=torch.bool))
    ).cpu()
    if valid.shape != (n,) or valid.dtype != torch.bool:
        raise ValueError("Invalid first-failure frame mask")
    if any(
        not torch.isfinite(columns[k]).all() or (columns[k] < 0).any()
        for k in (
            "global_tracked_body_error_mm",
            "root_position_error_mm",
        )
    ):
        raise ValueError("Tracking errors must be finite and nonnegative")
    ids = columns["clip_id"].long()
    if (
        not torch.equal(ids, columns["clip_id"])
        or (ids < 0).any()
        or (ids >= len(names)).any()
    ):
        raise ValueError("Invalid clip IDs")
    lengths = torch.as_tensor(trace["clip_length"]).cpu()
    starts = torch.as_tensor(trace["clip_start"]).cpu()
    if lengths.shape != (len(names),) or starts.shape != lengths.shape:
        raise ValueError("Invalid reference clip metadata")
    failed = torch.as_tensor(trace["clip_failed"]).cpu()
    failure_step = torch.as_tensor(trace["first_failure_step"]).cpu()
    if (
        failed.shape != lengths.shape
        or failed.dtype != torch.bool
        or failure_step.shape != lengths.shape
    ):
        raise ValueError("Invalid per-clip failure metadata")
    result = {}
    for i, name in enumerate(names):
        selected = (ids == i).nonzero().flatten()
        offsets = columns["reference_frame"][selected] - starts[i]
        order = torch.argsort(offsets)
        selected, offsets = selected[order], offsets[order]
        planned = int(lengths[i]) - 1
        # Comparison is based on complete traces, not hidden missing tails.
        if not torch.equal(offsets, torch.arange(1, planned + 1)):
            raise ValueError(
                f"Missing, duplicate, or out-of-range reference frames: {name}"
            )
        mask = valid[selected]
        count = int(mask.sum())
        if count == 0 or not torch.equal(mask, torch.arange(planned) < count):
            raise ValueError(f"Non-contiguous first-failure prefix: {name}")
        if bool(failed[i]):
            if int(failure_step[i]) != count:
                raise ValueError(f"Failure step disagrees with prefix: {name}")
        elif int(failure_step[i]) != -1 or count != planned:
            raise ValueError(f"Successful clip has incomplete prefix: {name}")
        result[name] = {
            "failed": bool(failed[i]),
            "planned_steps": planned,
            "prefix_steps": count,
            "body": columns["global_tracked_body_error_mm"][selected],
            "root": columns["root_position_error_mm"][selected],
        }
    return result


def compare_tracking_prefixes(reference, candidate):
    """Compare equal-clip means through the earlier first failure.

    Inputs are saved full traces for a single actuator. Never concatenate
    actuator populations with duplicate clip names. Both the common prefixes
    of all clips and the subset completed by both policies are reported.
    """
    if reference["control_interval_s"] != candidate["control_interval_s"]:
        raise ValueError("Control intervals differ")
    rp, cp = reference["evaluation_protocol"], candidate["evaluation_protocol"]
    for field in (
        "mode",
        "model_sha256",
        "installed_source_pin_sha256",
        "implementation_sha256",
        "tracking_evaluator_sha256",
        "failure_handling",
    ):
        if field not in rp or field not in cp or rp[field] != cp[field]:
            raise ValueError(
                f"Evaluation contracts differ or are missing: {field}"
            )
    r, c = _timeline(reference), _timeline(candidate)
    if r.keys() != c.keys():
        raise ValueError("Reference clip populations differ")
    rows = []
    for name in sorted(r):
        a, b = r[name], c[name]
        if a["planned_steps"] != b["planned_steps"]:
            raise ValueError(f"Reference lengths differ: {name}")
        n = min(a["prefix_steps"], b["prefix_steps"])
        rows.append(
            {
                "name": name,
                "common_steps": n,
                "planned_steps": a["planned_steps"],
                "both_completed": not a["failed"] and not b["failed"],
                "reference_body_error_mm": float(
                    a["body"][:n].double().mean()
                ),
                "candidate_body_error_mm": float(
                    b["body"][:n].double().mean()
                ),
                "reference_root_error_mm": float(
                    a["root"][:n].double().mean()
                ),
                "candidate_root_error_mm": float(
                    b["root"][:n].double().mean()
                ),
            }
        )

    def aggregate(values):
        if not values:
            return {"clips": 0, "common_steps": 0}
        fields = (
            "reference_body_error_mm",
            "candidate_body_error_mm",
            "reference_root_error_mm",
            "candidate_root_error_mm",
        )
        return {
            "clips": len(values),
            "common_steps": sum(v["common_steps"] for v in values),
            **{field: mean(v[field] for v in values) for field in fields},
        }

    return {
        "scope": (
            "Same reference frames through the earlier first failure, "
            "inclusive; equal-clip means"
        ),
        "all_clip_common_prefixes": aggregate(rows),
        "both_completed_clips": aggregate(
            [v for v in rows if v["both_completed"]]
        ),
        "clips": rows,
    }
