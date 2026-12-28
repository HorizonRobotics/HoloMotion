"""Fit critic statistics on real replay batches."""

import torch


@torch.no_grad()
def fit_critic_normalizer(
    critic, feature_batches, distributed=None, *, feature_spec=None
):
    if critic.input_normalization != "replay_frozen":
        raise ValueError("Enable replay_frozen before fitting Critic inputs")
    if float(critic.normalizer_count) != 0:
        raise ValueError(
            "Critic input statistics are already fitted and frozen"
        )
    total = critic.input_mean.new_zeros((), dtype=torch.float64)
    sums = critic.input_mean.new_zeros(
        critic.input_mean.shape, dtype=torch.float64
    )
    squares = torch.zeros_like(sums)
    finite = critic.input_mean.new_ones((), dtype=torch.int32)
    for features in feature_batches:
        if (
            features.ndim != 2
            or features.shape[1] != critic.input_mean.numel()
        ):
            raise ValueError("Critic normalizer feature schema mismatch")
        finite *= torch.isfinite(features).all().to(finite.dtype)
        values = features.detach().double()
        total += len(values)
        sums += values.sum(0)
        squares += values.square().sum(0)
    # One float64 collective, including an invalid-data count, after all local batches.
    packed = torch.cat(
        (total.reshape(1), sums, squares, (1 - finite.double()).reshape(1))
    )
    if distributed is not None and distributed.is_initialized():
        distributed.all_reduce(packed)
    width = critic.input_mean.numel()
    total, sums, squares = (
        packed[0],
        packed[1 : 1 + width],
        packed[1 + width : 1 + 2 * width],
    )
    if bool(packed[-1] > 0) or not bool(total > 0):
        raise ValueError(
            "Critic normalizer requires finite nonempty real training features"
        )
    mean = sums / total
    variance = (squares / total - mean.square()).clamp_min(0)
    scale = torch.where(
        variance <= 1e-12,
        torch.ones_like(variance),
        variance.sqrt().clamp_min(critic.minimum_scale),
    )
    critic.input_mean.copy_(mean)
    critic.input_scale.copy_(scale)
    critic.normalizer_count.copy_(total)
    receipt = {
        **critic.normalization_spec(),
        "constant_dimensions": int((variance <= 1e-12).sum()),
    }
    if feature_spec is not None:
        if feature_spec.get("feature_dim") != width:
            raise ValueError("Critic diagnostic feature dimension mismatch")
        # Report the same globally reduced training moments. No new samples,
        # buffer updates, gradients, or heldout data enter these diagnostics.
        raw_std = variance.detach().cpu().sqrt()
        effective_scale = scale.detach().cpu()
        constant = variance.detach().cpu() <= 1e-12
        floored = ~constant & (raw_std < critic.minimum_scale)
        blocks, offset = [], 0
        for block in feature_spec.get("blocks", ()):
            start, size = block["offset"], block["size"]
            if start != offset or size < 1 or start + size > width:
                raise ValueError("Critic diagnostic block layout mismatch")
            std, scales = (
                raw_std[start : start + size],
                effective_scale[start : start + size],
            )
            blocks.append(
                dict(
                    name=block["name"],
                    offset=start,
                    size=size,
                    raw_std_min=float(std.min()),
                    raw_std_median=float(std.median()),
                    raw_std_max=float(std.max()),
                    constant_dimensions=int(
                        constant[start : start + size].sum()
                    ),
                    floored_nonconstant_dimensions=int(
                        floored[start : start + size].sum()
                    ),
                    effective_scale_min=float(scales.min()),
                    effective_scale_median=float(scales.median()),
                    effective_scale_max=float(scales.max()),
                    maximum_inverse_scale=float(scales.reciprocal().max()),
                )
            )
            offset += size
        if offset != width:
            raise ValueError(
                "Critic diagnostic blocks must cover every input dimension"
            )
        receipt.update(
            block_diagnostics_schema="critic_real_training_moments_v1",
            block_statistics=blocks,
            floored_nonconstant_dimensions=int(floored.sum()),
            maximum_inverse_scale=float(effective_scale.reciprocal().max()),
            block_diagnostics_source="same globally reduced initial real train feature moments; no heldout",
        )
    return receipt
