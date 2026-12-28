"""Fit world dynamics on replay and gate actor updates on model error."""

from holomotion.src.algo.mbrl.world_model.losses import world_model_sequence_loss

from contextlib import nullcontext
import math
import os
import time

import torch


def synchronize_gradients(module, distributed=None):
    """One ordered flat reduction, including zero placeholders for None grads."""
    if distributed is None or not distributed.is_initialized():
        return
    params = [parameter for parameter in module.parameters() if parameter.requires_grad]
    flat = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).reshape(-1) for p in params])
    distributed.all_reduce(flat)
    flat.div_(distributed.get_world_size())
    offset = 0
    for parameter in params:
        size = parameter.numel()
        gradient = flat[offset:offset + size].view_as(parameter)
        if parameter.grad is None:
            parameter.grad = gradient.clone()
        else:
            parameter.grad.copy_(gradient)
        offset += size


def _sequence_loss(model, batch, predictor=None):
    return world_model_sequence_loss(model,batch["states"], batch["actions"], batch["initial_history"],
        valid=batch["valid"], terminated=batch["terminated"], truncated=batch["truncated"], predictor=predictor,
        **({"contexts": batch["contexts"]} if "contexts" in batch else {}),
        **({"contact_labels": batch["contact_labels"]} if model.contact_head is not None else {}))


def validation_spec_for_cycle(spec, cycle, total_cycles):
    """Schedule optional physical diagnostics without changing state-error gates."""
    if type(cycle) is not int or type(total_cycles) is not int or not 1 <= cycle <= total_cycles:
        raise ValueError("Validation cycle must be within the training budget")
    every = spec.get("wm_physical_validation_every", 1)
    if type(every) is not int or every < 1:
        raise ValueError("Physical validation interval must be a positive integer")
    result = dict(spec)
    result["wm_physical_validation"] = bool(spec.get("wm_physical_validation", False)) and (
        cycle == 1 or cycle == total_cycles or cycle % every == 0
    )
    validation_every = spec.get("wm_validation_every", 1)
    if type(validation_every) is not int or validation_every < 1:
        raise ValueError("wm_validation_every must be a positive integer")
    return result


def world_model_validation_due(spec, cycle, total_cycles):
    scheduled = validation_spec_for_cycle(spec, cycle, total_cycles)
    return (cycle == 1 or cycle == total_cycles
        or cycle % spec.get("wm_validation_every", 1) == 0
        or scheduled["wm_physical_validation"])


def validate_world_model_for_cycle(model, replay, spec, cycle, total_cycles, distributed=None, *, tracking=None):
    scheduled = validation_spec_for_cycle(spec, cycle, total_cycles)
    if not world_model_validation_due(spec, cycle, total_cycles):
        return dict(executed=False, passed=None, checked_horizons=[], validation_seconds=0.,
            physical_validation_executed=False,
            physical_validation_every=spec.get("wm_physical_validation_every", 1))
    isolate = spec.get("isolate_validation_rng", False)
    if type(isolate) is not bool:
        raise ValueError("isolate_validation_rng must be boolean")
    device = torch.device(replay.device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    started = time.monotonic()
    with torch.random.fork_rng(devices=devices) if isolate else nullcontext():
        if isolate:
            seed = int(spec.get("seed", 20261101)) + cycle*100003 + int(os.environ.get("RANK", 0))
            torch.default_generator.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
        result = validate_world_model(model, replay, scheduled, distributed, tracking=tracking)
    result.update(executed=True, validation_seconds=time.monotonic()-started,
        rng_isolated=isolate, physical_validation_executed=scheduled["wm_physical_validation"],
        physical_validation_every=spec.get("wm_physical_validation_every", 1))
    return result


@torch.no_grad()
def validate_world_model(model, replay, spec, distributed=None, *, tracking=None):
    """Validate normalized dynamics; optional physical/reward probes are diagnostic.

    wm_physical_validation defaults false. It reuses exactly the selected real
    held-out batches, takes no extra samples, and never changes the old gates.
    Pass tracking to compare its native-aligned reward formulas; missing/short
    references are reported explicitly rather than reconstructed from poses.
    """
    result = {}
    checked_horizons = {int(spec.get("wm_horizon", 4)), int(spec.get("horizon", 4))}
    contact_enabled = model.contact_head is not None
    contact_keys = ('contact_bce', 'contact_brier', 'contact_expected_count_mean', 'contact_true_count_mean',
                    'contact_count_mae', 'contact_prior_bce', 'contact_prior_brier',
                    'contact_prior_expected_count_mean', 'contact_prior_count_mae',
                    'contact_rollout_bce', 'contact_rollout_brier',
                    'contact_rollout_expected_count_mean', 'contact_rollout_true_count_mean',
                    'contact_rollout_count_mae')
    all_contacts_finite = True
    for horizon in sorted({1, *checked_horizons}):
        totals = torch.zeros(3, dtype=torch.float64, device=replay.device)
        probe = None
        if spec.get("wm_physical_validation", False):
            from holomotion.src.algo.mbrl.world_model.physical_validation import (
                WorldModelPhysicalValidation,
            )
            probe = WorldModelPhysicalValidation(model, tracking)
        if contact_enabled:
            contact_totals = torch.zeros(len(contact_keys) + 1, dtype=torch.float64, device=replay.device)
            positives = torch.zeros(len(model.config.contact_body_names), dtype=torch.float64, device=replay.device)
            real_contact_losses = torch.zeros((4, len(model.config.contact_body_names)), dtype=torch.float64, device=replay.device)
        for _ in range(int(spec.get("wm_validation_batches", 8))):
            kwargs = {"include_reference": True} if probe is not None else {}
            batch = replay.sample(int(spec.get("wm_validation_batch_size", 256)), horizon, heldout=True, **kwargs)
            if probe is not None:
                probe.add(batch)
            prediction = _sequence_loss(model, batch)
            baseline = _sequence_loss(model, batch, lambda state, action, history, context=None: state)
            count = prediction["valid_transitions"].double()
            # Joint contact BCE must never enter the original state-MSE gate.
            totals += torch.stack((prediction.get("dynamics_loss", prediction["loss"]).double() * count,
                                   baseline.get("dynamics_loss", baseline["loss"]).double() * count, count))
            if contact_enabled:
                contact_count = prediction['contact_samples'].double()
                contact_totals[:-1] += torch.stack([prediction[key].double() * contact_count for key in contact_keys])
                contact_totals[-1] += contact_count
                alive = torch.ones(batch['valid'].shape[0], device=replay.device, dtype=torch.bool)
                memory = batch['initial_history']
                for step in range(horizon):
                    active = alive & batch['valid'][:, step]
                    labels = batch['contact_labels'][active, step]
                    positives += labels.double().sum(0)
                    if bool(active.any()):
                        contexts = batch.get('contexts')
                        context = None if contexts is None else contexts[active, step]
                        logits = model.contact_logits(batch['states'][active, step], batch['actions'][active, step], memory[active], context)
                        prior = model.contact_prior.to(logits).expand_as(logits)
                        prior_logits = torch.logit(prior.clamp(1e-6, 1 - 1e-6))
                        real_contact_losses[0] += torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none').double().sum(0)
                        real_contact_losses[1] += (logits.sigmoid() - labels).square().double().sum(0)
                        real_contact_losses[2] += torch.nn.functional.binary_cross_entropy_with_logits(prior_logits, labels, reduction='none').double().sum(0)
                        real_contact_losses[3] += (prior - labels).square().double().sum(0)
                    memory = model.advance_history(memory, batch['actions'][:, step])
                    alive = active & ~batch['terminated'][:, step] & ~batch['truncated'][:, step]
        if distributed is not None and distributed.is_initialized():
            distributed.all_reduce(totals)
            if contact_enabled:
                distributed.all_reduce(contact_totals); distributed.all_reduce(positives); distributed.all_reduce(real_contact_losses)
        values = (totals[:2] / totals[2]).cpu().tolist()
        entry = dict(model_mse=values[0], zero_delta_mse=values[1],
                     ratio=values[0] / max(values[1], 1e-20), transitions=int(totals[2].item()))
        if contact_enabled:
            stats = dict(zip(contact_keys, (contact_totals[:-1] / contact_totals[-1]).cpu().tolist()))
            stats.update(contact_metric_conditioning='contact_*: real pre-state; contact_rollout_*: predicted autoregressive pre-state, diagnostic only',
                samples=int(contact_totals[-1]), prior_training_samples=int(model.contact_prior_count),
                body_names=list(model.config.contact_body_names),
                training_rate_by_body=model.contact_prior.cpu().tolist(),
                heldout_positive_labels_by_body=positives.cpu().tolist(),
                heldout_negative_labels_by_body=(contact_totals[-1] - positives).cpu().tolist(),
                interpretation='Expected native per-body count; unobserved positive/negative classes are not validated')
            nondegenerate = (positives > 0) & (positives < contact_totals[-1])
            stats['heldout_both_classes_body_names'] = [name for name, active in zip(model.config.contact_body_names, nondegenerate.cpu().tolist()) if active]
            stats['one_step_real_per_body'] = dict(zip(('bce', 'brier', 'prior_bce', 'prior_brier'), (real_contact_losses / contact_totals[-1]).cpu().tolist()))
            if bool(nondegenerate.any()):
                compared = (real_contact_losses[:, nondegenerate].mean(-1) / contact_totals[-1]).cpu().tolist()
                stats['one_step_real_both_classes'] = dict(zip(('bce', 'brier', 'prior_bce', 'prior_brier'), compared))
            else:
                stats['one_step_real_both_classes'] = None
            stats['finite_and_supervised'] = all(math.isfinite(stats[key]) for key in contact_keys) and bool(model.contact_prior_count > 0)
            all_contacts_finite = all_contacts_finite and stats['finite_and_supervised']
            entry['contact'] = stats
        if probe is not None:
            entry["physical_diagnostics"] = probe.report(distributed)
        result[f"horizon_{horizon}"] = entry
    gate = (all(result[f"horizon_{h}"]["ratio"] < float(spec.get("wm_required_ratio", 1.0)) for h in checked_horizons)
            and result["horizon_1"]["ratio"] <= float(spec.get("wm_max_one_step_ratio", 1.0)))
    if contact_enabled:
        gate = gate and all_contacts_finite
        result['contact_supervision_gate_passed'] = all_contacts_finite
    result.update(passed=gate, checked_horizons=sorted({1, *checked_horizons}),
        requirement="resampled real-replay state MSE improves zero-delta; active auxiliary metrics finite",
        heldout_split="none; all environments supply learning and diagnostic resamples",
        independent_heldout=False, diagnostic_environment_count=getattr(replay, "num_envs", None))
    if not all(math.isfinite(value["model_mse"]) and math.isfinite(value["ratio"])
               for value in result.values() if isinstance(value, dict) and 'model_mse' in value):
        raise FloatingPointError("Nonfinite held-out world-model validation")
    return result


def fit_world_model(model, optimizer, replay, updates, spec, report, deadline, distributed=None, record_metrics=None):
    model.requires_grad_(True).train()
    if spec.get('verify_rotation_execution', False) and model._rotation_execution.fit_proof is None:
        from holomotion.src.algo.mbrl.runtime.rotation_execution import verify_world_model_fit
        device = next(model.parameters()).device
        with torch.random.fork_rng(devices=[device.index] if device.type == 'cuda' else []):
            probe = replay.sample(int(spec.get('wm_batch_size', 512)), int(spec.get('wm_horizon', 4)))
            model._rotation_execution.fit_proof = verify_world_model_fit(model, probe, _sequence_loss)
        if record_metrics is not None:
            record_metrics('wm_rotation_acceptance', **model._rotation_execution.fit_proof)
    horizon, batch_size = int(spec.get("wm_horizon", 4)), int(spec.get("wm_batch_size", 512))
    # Disabled selection does not sample heldout data or touch the RNG/optimizer.
    selection_enabled = spec.get('contact_head_selection_enabled', False)
    if type(selection_enabled) is not bool:
        raise ValueError('contact_head_selection_enabled must be boolean')
    selector = None
    if selection_enabled:
        from holomotion.src.algo.mbrl.world_model.contact_head_selection import ContactHeadSelector
        selector = ContactHeadSelector.from_replay(model, optimizer, replay, spec, distributed)
    if selector is not None:
        selection = selector.consider(0)
        report("contact_head_selection", **selection)
        if record_metrics is not None:
            record_metrics("contact_head_selection", **selection)
    last_log, last_metrics = 0.0, {}
    for update in range(int(updates)):
        if time.monotonic() > deadline:
            raise TimeoutError("Model-Based RL wall time limit reached fitting world model")
        batch = replay.sample(batch_size, horizon)
        optimizer.zero_grad(set_to_none=True)
        values = _sequence_loss(model, batch)
        loss = values["loss"]
        finite = torch.isfinite(loss.detach()).all().to(torch.int32)
        if distributed is not None and distributed.is_initialized():
            distributed.all_reduce(finite, op=distributed.ReduceOp.MIN)
        if not bool(finite):
            raise FloatingPointError("Nonfinite autoregressive world-model loss on one or more ranks")
        loss.backward()
        synchronize_gradients(model, distributed)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(spec.get("wm_grad_clip", 1.0)), error_if_nonfinite=True)
        optimizer.step()
        last_metrics = dict(update=update + 1, target_updates=int(updates), loss=float(loss.detach()), grad_norm=float(norm))
        for key, value in values.items():
            if key == 'dynamics_loss' or key.startswith('contact_'):
                last_metrics[key] = float(value.detach())
        if selector is not None and ((update + 1) % selector.every == 0 or update + 1 == updates):
            selection = selector.consider(update + 1)
            report("contact_head_selection", **selection)
            if record_metrics is not None:
                record_metrics("contact_head_selection", **selection)
        if record_metrics is not None:
            record_metrics("fit_world_model", **last_metrics)
        if time.monotonic() - last_log >= 20 or update + 1 == updates:
            report("fit_world_model", **last_metrics)
            last_log = time.monotonic()
    if selector is not None:
        selection = selector.restore_best(updates)
        last_metrics.update(selection)
        report("contact_head_selection_restored", **selection)
        if record_metrics is not None:
            record_metrics("contact_head_selection_restored", **selection)
    last_metrics["contact_head_selection_enabled"] = selector is not None
    model.eval().requires_grad_(False)
    return last_metrics
