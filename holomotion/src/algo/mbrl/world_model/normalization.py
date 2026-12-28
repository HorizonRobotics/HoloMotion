"""Fit world-model statistics from real training transitions."""

import torch
from holomotion.src.algo.mbrl.world_model.losses import (
    validate_contact_targets,
)
from holomotion.src.models.world_model import heading_so3_dynamics as reference


@torch.no_grad()
def fit_world_model_normalizers(
    model,
    state,
    action,
    next_state,
    history,
    context=None,
    distributed=None,
    *,
    contact_labels=None,
    valid=None,
):
    """Fit on valid training transitions; share moments before multi-rank updates."""
    x = model.features(state, action, history, context).reshape(
        -1, model.input_mean.numel()
    )
    # Official dynamics emits physical velocity increments directly;
    # only its inputs have empirical normalization.
    official_output = model.config.prediction_mode == "official_gencoord"
    y = (
        x.new_empty((x.shape[0], 0))
        if official_output
        else (
            reference.targets(
                state,
                next_state,
                elementwise=getattr(model, "_rotation_elementwise", False),
            )
            if model.config.reference_semantics
            else model.difference(state, next_state)
        ).reshape(-1, model.residual_dim)
    )
    leading = state.shape[:-1]
    selected = (
        torch.ones(leading, dtype=torch.bool, device=state.device)
        if valid is None
        else valid.bool()
    )
    if selected.shape != leading:
        raise ValueError("Normalizer validity must match transition axes")
    selected = selected.reshape(-1)
    x, y = x[selected], y[selected]
    labels = None
    if model.contact_head is not None:
        if not isinstance(
            contact_labels, torch.Tensor
        ) or contact_labels.shape != (
            *leading,
            len(model.config.contact_body_names),
        ):
            raise ValueError(
                "Contact-enabled normalizer fit requires training contact_labels"
            )
        labels = validate_contact_targets(
            model,
            contact_labels.reshape(-1, len(model.config.contact_body_names))[
                selected
            ],
            (x.shape[0],),
        )
    elif contact_labels is not None:
        raise ValueError(
            "Configure contact_body_names before supplying contact_labels"
        )
    if (
        not x.shape[0]
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError(
            "Fit normalizers only on nonempty, finite valid transitions"
        )
    joined = torch.cat((x, y), -1).double()
    count = torch.tensor(
        float(len(joined)), dtype=torch.float64, device=joined.device
    )
    sums, squares = joined.sum(0), joined.square().sum(0)
    if distributed is not None and distributed.is_initialized():
        distributed.all_reduce(count)
        distributed.all_reduce(sums)
        distributed.all_reduce(squares)
    mean = sums / count
    variance = (squares / count - mean.square()).clamp_min(0)
    split = model.input_mean.numel()
    if model.config.reference_semantics:
        if model.normalizer_count >= 2e8:
            return
        old_count = model.normalizer_count.clone()
        total = old_count + count
        old_mean = (
            model.input_mean
            if official_output
            else torch.cat((model.input_mean, model.delta_mean))
        ).double()
        old_var = (
            model.input_var
            if official_output
            else torch.cat((model.input_var, model.delta_var))
        ).double()
        shift = mean - old_mean
        variance = (
            old_var * old_count
            + variance * count
            + shift.square() * old_count * count / total
        ) / total
        mean = old_mean + shift * count / total
        model.input_var.copy_(variance[:split])
        if not official_output:
            model.delta_var.copy_(variance[split:])
        model.input_scale.copy_((variance[:split] + 0.01**2).sqrt())
        if not official_output:
            model.delta_scale.copy_((variance[split:] + 1e-4**2).sqrt())
        model.normalizer_count.copy_(total)
    else:
        scale = variance.sqrt().clamp_min(model.config.minimum_scale)
        model.input_scale.copy_(scale[:split])
        if not official_output:
            model.delta_scale.copy_(scale[split:])
        model.normalizer_count.copy_(count)
    model.input_mean.copy_(mean[:split])
    if not official_output:
        model.delta_mean.copy_(mean[split:])
    if labels is not None:
        label_sum = labels.double().sum(0)
        if distributed is not None and distributed.is_initialized():
            distributed.all_reduce(label_sum)
        model.contact_prior.copy_(label_sum / count)
        model.contact_prior_count.copy_(count)
