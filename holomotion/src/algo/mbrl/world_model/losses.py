"""Autoregressive world-model objectives and contact diagnostics."""

import math
import torch
from holomotion.src.models.world_model.heading_so3_dynamics import quaternion_to_matrix
from torch.nn import functional as F
from holomotion.src.models.world_model import heading_so3_dynamics as reference
from holomotion.src.models.world_model import gencoord_dynamics as official


@torch.no_grad()
def contact_metrics(model, logits, labels, valid=None):
    """Detached BCE/Brier/count diagnostics; never fit on held-out labels.

    The prior baseline is per-body frequency from fit_normalizers' real
    training transitions. contact_prior_fitted/count expose its provenance.
    Before fitting it is explicitly an unfitted 0.5 baseline.
    """
    if model.contact_head is None:
        raise ValueError("Contact diagnostics require an enabled contact head")
    if (
        logits.shape[-1] != len(model.config.contact_body_names)
        or labels.shape != logits.shape
    ):
        raise ValueError(
            "Contact logits/labels must have identical [...,P] shapes"
        )
    leading = logits.shape[:-1]
    selected = (
        torch.ones(leading, dtype=torch.bool, device=logits.device)
        if valid is None
        else valid.bool()
    )
    if selected.shape != leading:
        raise ValueError("Contact validity must match transition axes")
    values, targets = logits[selected], labels[selected]
    targets = validate_contact_targets(model, targets, (values.shape[0],))
    if not values.shape[0] or not bool(torch.isfinite(values).all()):
        raise ValueError(
            "Contact diagnostics need nonempty finite valid logits"
        )
    probability = values.sigmoid()
    prior = model.contact_prior.to(values).expand_as(values)
    prior_logits = torch.logit(prior.clamp(1e-6, 1 - 1e-6))
    count, true_count, prior_count = (
        probability.sum(-1),
        targets.sum(-1),
        prior.sum(-1),
    )
    return dict(
        contact_bce=F.binary_cross_entropy_with_logits(values, targets),
        contact_brier=(probability - targets).square().mean(),
        contact_expected_count_mean=count.mean(),
        contact_true_count_mean=true_count.mean(),
        contact_count_mae=(count - true_count).abs().mean(),
        contact_prior_bce=F.binary_cross_entropy_with_logits(
            prior_logits, targets
        ),
        contact_prior_brier=(prior - targets).square().mean(),
        contact_prior_expected_count_mean=prior_count.mean(),
        contact_prior_count_mae=(prior_count - true_count).abs().mean(),
        contact_samples=values.new_tensor(float(values.shape[0])),
        contact_prior_count=model.contact_prior_count.detach().clone(),
        contact_prior_fitted=(model.contact_prior_count > 0).detach(),
    )


def world_model_sequence_loss(
    model,
    states,
    actions,
    history,
    *,
    contexts=None,
    valid=None,
    terminated=None,
    truncated=None,
    predictor=None,
    contact_labels=None,
):
    """Autoregressive transition loss; no target window crosses a reset.

    states: [batch, steps+1,71]; actions: [batch,steps,29]. Invalid
    post-reset targets are selected out before computation, never NaN*0.
    Pass the DDP forward wrapper as predictor when training distributed.
    Contact supervision uses real pre-states and real issued action memory;
    its BCE never trains dynamics to compensate state prediction error.
    contact_rollout_* separately evaluates the head on predicted pre-states
    with no gradient. Actor inference still uses contact_logits directly.
    """
    batch, steps = actions.shape[:2]
    if states.shape != (batch, steps + 1, model.state_dim):
        raise ValueError(
            "State sequence must contain every pre/post action state"
        )
    shape = (batch, steps)
    valid = (
        torch.ones(shape, dtype=torch.bool, device=states.device)
        if valid is None
        else valid.bool()
    )
    terminated = (
        torch.zeros_like(valid) if terminated is None else terminated.bool()
    )
    truncated = (
        torch.zeros_like(valid) if truncated is None else truncated.bool()
    )
    if (
        valid.shape != shape
        or terminated.shape != shape
        or truncated.shape != shape
    ):
        raise ValueError("Transition masks must match batch and rollout steps")
    if model.contact_head is not None:
        if not isinstance(
            contact_labels, torch.Tensor
        ) or contact_labels.shape != (
            batch,
            steps,
            len(model.config.contact_body_names),
        ):
            raise ValueError(
                "Contact-enabled sequence loss requires contact_labels [B,K,P]"
            )
        uninterrupted = torch.ones(
            batch, dtype=torch.bool, device=states.device
        )
        contact_valid = []
        for step in range(steps):
            selected = uninterrupted & valid[:, step]
            contact_valid.append(selected)
            uninterrupted = (
                selected & ~terminated[:, step] & ~truncated[:, step]
            )
        contact_valid = torch.stack(contact_valid, 1)
        validate_contact_targets(
            model, contact_labels[contact_valid], (int(contact_valid.sum()),)
        )
    elif contact_labels is not None:
        raise ValueError(
            "Configure contact_body_names before supplying contact_labels"
        )
    current, memory = states[:, 0], history
    alive = torch.ones(batch, dtype=torch.bool, device=states.device)
    loss_sum, count = states.new_zeros(()), states.new_zeros(())
    predict = model if predictor is None else predictor
    contact_sum = states.new_zeros(())
    contact_predictions, contact_targets, contact_rollout_predictions = (
        [],
        [],
        [],
    )
    for step in range(steps):
        active = alive & valid[:, step]
        ids = active.nonzero().flatten()
        if ids.numel():
            context = contexts[ids, step] if contexts is not None else None
            if model.contact_head is not None:
                # The native label belongs to this real transition. Using
                # autoregressive current here would also send BCE into the
                # dynamics network and teach the head its changing errors.
                logits = model.contact_logits(
                    states[ids, step].detach(),
                    actions[ids, step].detach(),
                    memory[ids].detach(),
                    None if context is None else context.detach(),
                )
                targets = contact_labels[ids, step].to(logits).detach()
                with torch.no_grad():
                    rollout_logits = model.contact_logits(
                        current[ids], actions[ids, step], memory[ids], context
                    )
                contact_rollout_predictions.append(rollout_logits)
                contact_sum = (
                    contact_sum
                    + F.binary_cross_entropy_with_logits(
                        logits, targets, reduction="none"
                    )
                    .mean(-1)
                    .sum()
                )
                contact_predictions.append(logits.detach())
                contact_targets.append(targets.detach())
            next_state = predict(
                current[ids], actions[ids, step], memory[ids], context
            )
            if model.config.prediction_mode == "official_gencoord":
                error = scaled_gencoord_state_error(
                    next_state, states[ids, step + 1]
                )
            elif model.config.reference_semantics:
                error = heading_state_error(
                    next_state,
                    states[ids, step + 1],
                    elementwise=getattr(model, "_rotation_elementwise", False),
                )
                error = error / torch.maximum(
                    model.delta_scale, heading_error_floor(error)
                )
            else:
                error = (
                    model.difference(next_state, states[ids, step + 1])
                    / model.delta_scale
                )
            loss_sum = loss_sum + error.square().mean(-1).sum()
            count = count + ids.numel()
            current = current.index_copy(0, ids, next_state)
            memory = memory.index_copy(
                0, ids, model.advance_history(memory[ids], actions[ids, step])
            )
        alive = active & ~terminated[:, step] & ~truncated[:, step]
    if not bool(count > 0):
        raise ValueError("Sequence has no uninterrupted valid transition")
    # Reference sums the temporal masked errors and divides only by B.
    temporal_sum = (
        model.config.reference_semantics
        and model.config.prediction_mode != "official_gencoord"
    )
    dynamics_loss = loss_sum / (batch if temporal_sum else count)
    if model.contact_head is None:
        return dict(loss=dynamics_loss, valid_transitions=count.detach())
    contact_bce = contact_sum / count
    labels = torch.cat(contact_targets)
    metrics = contact_metrics(model, torch.cat(contact_predictions), labels)
    rollout = contact_metrics(
        model, torch.cat(contact_rollout_predictions), labels
    )
    for key in (
        "contact_bce",
        "contact_brier",
        "contact_expected_count_mean",
        "contact_true_count_mean",
        "contact_count_mae",
    ):
        metrics[key.replace("contact_", "contact_rollout_", 1)] = rollout[key]
    return dict(
        metrics,
        loss=dynamics_loss + model.config.contact_loss_weight * contact_bce,
        dynamics_loss=dynamics_loss,
        contact_bce=contact_bce,
        valid_transitions=count.detach(),
    )


def scaled_gencoord_state_error(predicted, target):
    """Official 70 scored channels: root xyz3, rotation9, joint pos29/vel29.

    Their plain squared mean implements the upstream channel-width weighted
    group MSE. Root velocities are not separately scored. Time/batch averaging
    is performed over uninterrupted valid transitions by sequence_loss.
    """
    orientation = (
        quaternion_to_matrix(predicted[..., 3:7])
        - quaternion_to_matrix(target[..., 3:7])
    ).flatten(-2) * math.sqrt(0.5)
    return torch.cat(
        (
            (predicted[..., :3] - target[..., :3]) / 0.01,
            orientation / 0.02,
            (predicted[..., 13:42] - target[..., 13:42]) / 0.1,
            (predicted[..., 42:71] - target[..., 42:71]) / 3.14,
        ),
        -1,
    )


def heading_state_error(predicted, target, *, elementwise=False):
    return reference.targets(target, predicted, elementwise=elementwise)


def heading_error_floor(like):
    return like.new_tensor(
        [0.003] * 3
        + [0.005] * 3
        + [0.02] * 3
        + [0.05] * 3
        + [0.003] * 29
        + [0.05] * 29
    )


def validate_contact_targets(model, labels, leading):
    if not isinstance(labels, torch.Tensor) or labels.shape != (
        *leading,
        len(model.config.contact_body_names),
    ):
        raise ValueError(
            "Contact labels must match transition axes and configured body order"
        )
    if not bool(
        torch.isfinite(labels).all() & ((labels == 0) | (labels == 1)).all()
    ):
        raise ValueError(
            "Valid native contact labels must be finite binary values"
        )
    return labels.to(model.input_mean)
