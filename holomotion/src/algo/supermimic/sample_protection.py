"""Training admission helpers for the explicitly versioned protected recipe."""

from __future__ import annotations

import torch


def update_valid_norm(normalizer, values, valid):
    """Preserve the original all-healthy arithmetic and skip rejected rows."""
    if valid is None or bool(valid.all()):
        normalizer.update(values)
    elif bool(valid.any()):
        normalizer.update(values[valid])


def update_valid_norms(updates, valid):
    """Batch admission readback; keep each normalizer's original reductions.

    Check derived features too: finite raw simulator state alone does not prove
    that a feature transformation stayed finite. One host read replaces the
    repeated all/any/finite synchronizations on the healthy collection path.
    """
    updates = tuple(updates)
    if not updates:
        return
    if len({id(normalizer) for normalizer, _ in updates}) != len(updates):
        # Repeated use can cross max_count within this batch. Keep ordering.
        for normalizer, values in updates:
            update_valid_norm(normalizer, values, valid)
        return
    flags = [valid.all(), valid.any()]
    flags.extend(
        ~(normalizer.count >= normalizer.max_count)
        for normalizer, _ in updates
    )
    flags.extend(torch.isfinite(values.float()).all() for _, values in updates)
    all_valid, any_valid, *remaining = torch.stack(flags).tolist()
    active, finite = remaining[: len(updates)], remaining[len(updates) :]
    if not any_valid:
        return
    for (normalizer, values), count_active, inputs_finite in zip(
        updates, active, finite, strict=True
    ):
        if not count_active:
            continue
        selected = values if all_valid else values[valid]
        normalizer.update(
            selected, inputs_finite=inputs_finite, count_active=True
        )


def snapshot_norm(normalizer):
    return {
        name: getattr(normalizer, name).clone()
        for name in ("mean", "var", "count")
    }


def restore_norm(normalizer, state):
    for name, value in state.items():
        getattr(normalizer, name).copy_(value)


def audit_norms(learner):
    """Retain finite statistics; do not silently renormalize a model."""
    result = {}
    for module_name, normalizer in (
        ("wm.in_norm", learner.wm.in_norm),
        ("wm.out_norm", learner.wm.out_norm),
        ("pi.obs_norm", learner.pi.obs_norm),
        ("pi.goal_norm", learner.pi.goal_norm),
        ("critic.norm", learner.critic.norm),
    ):
        row = {}
        for name in ("mean", "var", "count"):
            value = getattr(normalizer, name)
            if not bool(torch.isfinite(value).all()):
                raise ValueError(
                    f"Nonfinite retained normalization: {module_name}.{name}"
                )
            if name in ("var", "count") and bool((value < 0).any()):
                raise ValueError(
                    "Invalid retained normalization variance/count"
                )
            row[name] = dict(
                minimum=float(value.min()),
                maximum=float(value.max()),
                elements=value.numel(),
            )
        row["max_count"] = normalizer.max_count
        result[module_name] = row
    return dict(
        choice="preserve_finite_statistics_v1",
        statistics=result,
        changed=False,
        scope="Retained finite normalization and all learned weights/optimizers. Historical contamination cannot be undone from bounded replay; no silent reset. Invalid new inputs never update statistics.",
    )


def enable_norm_protection(learner):
    for module in (learner.wm, learner.pi, learner.critic):
        for child in module.modules():
            if all(
                hasattr(child, name)
                for name in ("mean", "var", "count", "update")
            ):
                child.protect_nonfinite_inputs = True
