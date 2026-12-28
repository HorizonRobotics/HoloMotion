"""Strict, optimizer-free acceptance for opt-in eager tensor-check coalescing."""
from copy import deepcopy
import statistics
import time

import torch

from holomotion.src.algo.mbrl.runtime.rollout_cuda_graph import clone_tree
from holomotion.src.utils.tensor_checks import DeferredTensorChecks
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock


# Native forward diagnostics, not persistent parameters or normalizers.
_MOE_FORWARD_DIAGNOSTICS = frozenset({
    "last_routed_expert_usage", "last_routed_active_expert_count",
    "last_routed_max_expert_frac", "last_dense_expert_usage",
    "last_selected_expert_margin_to_unselected",
})


def _signature(value):
    if isinstance(value, torch.Tensor):
        return (id(value), value._version, tuple(value.shape), value.dtype, value.device)
    if isinstance(value, dict):
        return tuple((key, _signature(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_signature(item) for item in value)
    return value


def verify_deferred_eager_checks(trainer, batches, *, seed=731, progress=None,
                                require_cuda=True):
    """Compare three identical-noise eager/deferred forward-backward pairs.

    Uses the original rollout math, no optimizer step, no CUDA graph, no custom
    derivative and no precision override. Returns only numerical/timing metadata.
    The original learning state, gradients, module modes and RNG are preserved.
    """
    batches = (batches,) if isinstance(batches, dict) else tuple(batches)
    if len(batches) != trainer.config.actor_accumulation_steps:
        raise ValueError('Eager-check acceptance requires a complete logical Actor batch')
    if getattr(trainer, '_rollout_graph', None) is not None:
        raise ValueError('Eager-check acceptance cannot use a rollout CUDA graph')
    roots = [root for root in (trainer.actor, trainer.world_model, trainer.critic,
        getattr(trainer, 'target_critic', None), trainer.tracking.fk) if root is not None]
    if any(getattr(module, '_compiled_call_impl', None) is not None
           for root in roots for module in root.modules()):
        raise ValueError('Eager-check acceptance must start from uncompiled modules')
    device = next(trainer.actor.parameters()).device
    if require_cuda and device.type != 'cuda':
        raise ValueError('Eager-check runtime acceptance requires CUDA')
    parameters = [(parameter, parameter._version, parameter.requires_grad, parameter.grad)
                  for root in roots for parameter in root.parameters()]
    buffers = [(f"{index}:{name}", buffer, buffer.detach().clone())
               for index, root in enumerate(roots) for name, buffer in root.named_buffers()]
    diagnostics = []
    for root in roots:
        for module in root.modules():
            if isinstance(module, GroupedMoEBlock):
                for name in sorted(_MOE_FORWARD_DIAGNOSTICS):
                    buffer = module._buffers.get(name)
                    if buffer is not None:
                        if name not in module._non_persistent_buffers_set:
                            raise ValueError('MoE probe diagnostic unexpectedly became persistent: '+name)
                        diagnostics.append((module, name, buffer, buffer.detach().clone()))
    diagnostic_ids = {id(buffer) for _, _, buffer, _ in diagnostics}
    modes = [(module, module.training) for root in roots for module in root.modules()]
    optimizers = [opt for opt in (trainer.actor_optimizer, trainer.critic_optimizer) if opt is not None]
    optimizer_states = [_signature(opt.state_dict()) for opt in optimizers]
    counters = (trainer.updates, trainer.critic_only_updates)
    execution_option = trainer.defer_rollout_tensor_checks
    had_readback = hasattr(trainer.actor, '_flow_sampling_readback')
    readback = deepcopy(getattr(trainer.actor, '_flow_sampling_readback', None))
    precision = torch.get_float32_matmul_precision()
    report = dict(schema='deferred_eager_checks_strict_v1', passed=False,
        actor_optimizer_steps=0, comparisons=3, manual_cuda_graph=False,
        custom_derivative=False, loss_features_actor_gradient_atol=2e-6,
        detached_targets_atol=2e-4, rtol=2e-5, checks=[],
        original_seconds=[], deferred_seconds=[], deferred_check_counts=[])

    def event(stage, **values):
        if progress is not None:
            progress(stage, **values)

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def run(prepared, deferred):
        trainer.actor_optimizer.zero_grad(set_to_none=True)
        counts = [batch['initial_state'].shape[0] if batch.get('initial_state') is not None
                  else batch['states'].shape[0] for batch in prepared]
        output, check_count = [], 0
        synchronize()
        started = time.monotonic()
        for batch, count in zip(prepared, counts, strict=True):
            if deferred:
                checks = DeferredTensorChecks()
                with checks.collect():
                    loss, features, targets, _ = trainer._rollout_for_update(
                        batch, True, sample_weight=count/sum(counts))
                check_count += len(checks.conditions)
                checks.validate(trainer.distributed, device=device)
            else:
                loss, features, targets, _ = trainer._rollout_for_update(
                    batch, True, sample_weight=count/sum(counts))
            if not trainer._finite((loss,), ()):
                raise FloatingPointError('Nonfinite eager-check acceptance loss')
            loss.backward()
            output.append(clone_tree((loss.detach(), features, targets)))
        if not trainer._finite((), (trainer.actor,)):
            raise FloatingPointError('Nonfinite eager-check acceptance gradient')
        synchronize()
        elapsed = time.monotonic()-started
        gradients = [None if parameter.grad is None else parameter.grad.detach().clone()
                     for parameter in trainer.actor.parameters()]
        return output, gradients, elapsed, check_count

    try:
        trainer.actor.eval()
        trainer.world_model.eval()
        cuda_devices = [device.index] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=cuda_devices):
            prepared = tuple(clone_tree(batch) for batch in batches)
            for index in range(3):
                # Whole-rollout snapshots preserve interleaved task uniform noise
                # and Flow randn draws. Never pre-draw a rollout's latent sequence.
                torch.default_generator.manual_seed(seed + index)
                if device.type == 'cuda':
                    torch.cuda.default_generators[device.index].manual_seed(seed + index)
                pair_cpu = torch.random.get_rng_state().clone()
                pair_cuda = torch.cuda.get_rng_state(device).clone() if device.type == 'cuda' else None
                event('original', comparison=index)
                original = run(prepared, False)
                original_cpu_end = torch.random.get_rng_state().clone()
                original_cuda_end = torch.cuda.get_rng_state(device).clone() if device.type == 'cuda' else None
                torch.random.set_rng_state(pair_cpu)
                if pair_cuda is not None:
                    torch.cuda.set_rng_state(pair_cuda, device)
                event('deferred', comparison=index)
                deferred = run(prepared, True)
                if not torch.equal(original_cpu_end, torch.random.get_rng_state()):
                    raise AssertionError('Deferred checks changed CPU RNG consumption')
                if original_cuda_end is not None and not torch.equal(original_cuda_end, torch.cuda.get_rng_state(device)):
                    raise AssertionError('Deferred checks changed CUDA RNG consumption')
                row = dict(comparison=index, passed=False,
                    maximum_loss_difference=None, maximum_feature_difference=None,
                    maximum_target_difference=None, maximum_actor_gradient_difference=None)
                report['checks'].append(row)
                report['original_seconds'].append(original[2])
                report['deferred_seconds'].append(deferred[2])
                report['deferred_check_counts'].append(deferred[3])
                try:
                    for left, right in zip(original[0], deferred[0], strict=True):
                        if (left[1] is None) != (right[1] is None):
                            raise AssertionError('Critic feature coverage changed')
                        if (left[2] is None) != (right[2] is None):
                            raise AssertionError('Detached target coverage changed')
                    losses = [float((left[0]-right[0]).abs().max())
                              for left, right in zip(original[0], deferred[0], strict=True)]
                    features = [float((left[1]-right[1]).abs().max())
                                for left, right in zip(original[0], deferred[0], strict=True)
                                if left[1] is not None]
                    targets = [float((left[2][key]-right[2][key]).abs().max())
                               for left, right in zip(original[0], deferred[0], strict=True)
                               if left[2] is not None for key in ('rewards','values','discounts')]
                    gradients = []
                    for a, b in zip(original[1], deferred[1], strict=True):
                        if (a is None) != (b is None):
                            raise AssertionError('Actor gradient coverage changed')
                        if a is not None:
                            gradients.append(float((a-b).abs().max()))
                    row.update(maximum_loss_difference=max(losses, default=0.),
                        maximum_feature_difference=max(features, default=0.),
                        maximum_target_difference=max(targets, default=0.),
                        maximum_actor_gradient_difference=max(gradients, default=0.))
                    for left, right in zip(original[0], deferred[0], strict=True):
                        torch.testing.assert_close(left[0], right[0], atol=2e-6, rtol=2e-5)
                        if left[1] is not None:
                            torch.testing.assert_close(left[1], right[1], atol=2e-6, rtol=2e-5)
                        if left[2] is not None:
                            for key in ('rewards','values','discounts'):
                                torch.testing.assert_close(left[2][key], right[2][key], atol=2e-4, rtol=2e-5)
                    for a, b in zip(original[1], deferred[1], strict=True):
                        if a is not None:
                            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
                    row['passed'] = True
                except (AssertionError, FloatingPointError) as error:
                    row['error'] = str(error)[:2000]
                    event('checked', **row)
                    raise
                event('checked', **row)
                del original, deferred
        if any(p._version != version or p.requires_grad != required
               for p, version, required, _ in parameters):
            raise RuntimeError('Eager-check acceptance mutated learning parameters')
        if any(module._buffers.get(name) is not buffer for module, name, buffer, _ in diagnostics):
            raise RuntimeError('Eager-check acceptance replaced diagnostic buffers')
        changed_buffers = [name for name, buffer, old in buffers
            if id(buffer) not in diagnostic_ids and not torch.equal(buffer, old)]
        if changed_buffers:
            raise RuntimeError('Eager-check acceptance mutated buffers: '+', '.join(changed_buffers))
        if [_signature(opt.state_dict()) for opt in optimizers] != optimizer_states:
            raise RuntimeError('Eager-check acceptance mutated optimizer state')
        if (trainer.updates, trainer.critic_only_updates) != counters:
            raise RuntimeError('Eager-check acceptance changed update counters')
        if torch.get_float32_matmul_precision() != precision:
            raise RuntimeError('Eager-check acceptance changed precision')
        if trainer.defer_rollout_tensor_checks != execution_option:
            raise RuntimeError('Eager-check acceptance changed execution option')
        reference = statistics.median(report['original_seconds'])
        candidate = statistics.median(report['deferred_seconds'])
        report.update(passed=True, learning_state_preserved=True, rng_restored=True,
            measured_candidate_faster=candidate<reference,
            raw_rollout_speed_factor=reference/candidate)
        return report
    finally:
        # Evaluation still executes every original diagnostic update. Restore only
        # the five proven nonpersistent MoE fields after success or any exception.
        with torch.no_grad():
            for module, name, buffer, old in diagnostics:
                module._buffers[name] = buffer
                buffer.copy_(old)
        report['diagnostic_buffers_restored'] = all(
            module._buffers.get(name) is buffer and torch.equal(buffer, old)
            for module, name, buffer, old in diagnostics)
        report['temporary_MoE_diagnostic_buffer_names'] = sorted({name for _, name, _, _ in diagnostics})
        if had_readback:
            trainer.actor._flow_sampling_readback = readback
        elif hasattr(trainer.actor, '_flow_sampling_readback'):
            del trainer.actor._flow_sampling_readback
        for module, mode in modes:
            module.train(mode)
        for parameter, _, _, gradient in parameters:
            parameter.grad = gradient
