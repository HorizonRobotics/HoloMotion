"""Evaluation-only exponential moving average of actor parameters."""

from copy import deepcopy

import torch
from torch.optim.swa_utils import get_ema_multi_avg_fn


class PolicyEMA:
    def __init__(self, policy, optimizer, decay):
        trainable = {
            name: parameter.detach()
            for name, parameter in policy.named_parameters()
            if parameter.requires_grad
        }
        self.shadow = {
            name: parameter.clone() for name, parameter in trainable.items()
        }
        average = get_ema_multi_avg_fn(decay)
        shadow_parameters = list(self.shadow.values())
        live_parameters = list(trainable.values())

        @torch.no_grad()
        def update(optimizer, args, kwargs):
            average(shadow_parameters, live_parameters, None)

        optimizer.register_step_post_hook(update)

    def state_dict(self, policy):
        # Start with live buffers and frozen parameters. Replace only the
        # parameters averaged since the current stage began.
        state = policy.state_dict()
        state.update(self.shadow)
        return state

    @torch.no_grad()
    def load_state_dict(self, state):
        for name, target in self.shadow.items():
            source = state.get(name)
            if (
                source is None
                or source.shape != target.shape
                or source.dtype != target.dtype
            ):
                raise ValueError(
                    f"Invalid policy evaluation EMA tensor: {name}"
                )
            target.copy_(source)

    @torch.no_grad()
    def evaluation_policy(self, policy):
        # The evaluator starts a fresh recurrent stream. Avoid copying the
        # large raw collection cache or touching its state.
        memo = {
            id(getattr(policy, name)): None
            for name in ("_rollout", "_imagined")
            if getattr(policy, name, None) is not None
        }
        evaluation = deepcopy(policy, memo)
        evaluation.load_state_dict(self.state_dict(policy), strict=True)
        return evaluation.requires_grad_(False)


def paired_evaluation_summary(results, actuator_modes, *, decay):
    """Require a complete matched evaluation before reporting EMA effects."""
    weights = {"pi": {}, "pi_ema": {}}
    for row in results:
        kind = row.get("policy_weights")
        mode = row["actuator_model"]
        if kind not in weights or mode not in actuator_modes:
            raise ValueError("Unexpected paired evaluation identity")
        if mode in weights[kind]:
            raise ValueError("Duplicate paired evaluation result")
        weights[kind][mode] = row
    for kind, modes in weights.items():
        if set(modes) != set(actuator_modes):
            raise ValueError(f"Incomplete {kind} evaluation")
    for mode in actuator_modes:
        raw, ema = weights["pi"][mode], weights["pi_ema"][mode]

        def protocol_identity(row):
            protocol = dict(row["evaluation_protocol"])
            # Counts depend on the realized physics trajectory. Keep them in
            # each original result, but do not treat them as protocol versions.
            has_counts = "actual_tiled_dispatch_counts" in protocol
            counts = protocol.pop("actual_tiled_dispatch_counts", None)
            if has_counts and (
                not isinstance(counts, dict)
                or any(
                    not isinstance(key, str)
                    or not key
                    or type(value) is not int
                    or value < 0
                    for key, value in counts.items()
                )
            ):
                raise ValueError("Invalid runtime dispatch observations")
            return protocol

        counter_field = "actual_tiled_dispatch_counts"
        if (counter_field in raw["evaluation_protocol"]) != (
            counter_field in ema["evaluation_protocol"]
        ):
            raise ValueError("Paired evaluation runtime observations missing")
        if protocol_identity(raw) != protocol_identity(ema):
            raise ValueError("Paired evaluation changed evaluation_protocol")
        for key in (
            "vector_steps",
            "active_training_s",
            "evaluation_mode",
            "reward_denominator",
            "evaluated_clips",
        ):
            if raw[key] != ema[key]:
                raise ValueError(f"Paired evaluation changed {key}")

        def population(row):
            return {
                clip["name"]: clip["planned_steps"] for clip in row["clips"]
            }

        if population(raw) != population(ema):
            raise ValueError("Paired evaluation clip population changed")
    return dict(
        paired_policy_evaluation=True,
        reference_weights="pi",
        candidate_weights="pi_ema",
        ema_decay=decay,
        weights=weights,
        aggregation=(
            "Compare identical checkpoint and complete clip population"
        ),
    )
