"""Rollout batching and shared-FK execution selection with numerical acceptance."""
from dataclasses import replace
import math
import time

import torch
import torch.distributed as distributed


def verify_rollout_batching(trainer, batch, *, seed=731, progress=None):
    """Check each path before advancing; preserve partial diagnostic evidence."""
    batch = batch if isinstance(batch, dict) else batch[0]
    config = trainer.config
    actor_mode, wm_mode = trainer.actor.training, trainer.world_model.training
    device = next(trainer.actor.parameters()).device
    devices = [device.index] if device.type == 'cuda' else []
    if batch.get('noise') is None:
        state = batch.get('initial_state')
        state = batch['states'][:, 0] if state is None else state
        generator = torch.Generator(device=device).manual_seed(seed)
        batch = dict(batch, noise=torch.randn(state.shape[0], config.horizon,
            trainer.actor.contract.horizon, trainer.actor.contract.token_dim,
            device=device, dtype=state.dtype, generator=generator))
    timings, peaks, checks = [], [], []
    original_math_precision = torch.get_float32_matmul_precision()
    reference = None
    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    try:
        trainer.actor.eval(); trainer.world_model.eval()
        paths = [('legacy', False, False, False, False), ('batched', True, False, False, False)]
        if config.reuse_rollout_fk:
            paths.append(('fk_reuse', True, True, False, False))
        if config.depth_rollout_fk:
            paths.append(('depth_fk', True, True, False, True))
        if config.compile_rollout_fk:
            paths.extend([('compiled_fk_cold', True, True, True, False),
                          ('compiled_fk_warm', True, True, True, False)])
        with torch.random.fork_rng(devices=devices):
            for name, batched, reuse_fk, compile_fk, depth_fk in paths:
                if progress is not None:
                    progress('start', execution_path=name)
                trainer.config = replace(config, batched_rollout_values=batched,
                    reuse_rollout_fk=reuse_fk, compile_rollout_fk=compile_fk, depth_rollout_fk=depth_fk)
                torch.default_generator.manual_seed(seed)
                if device.type == 'cuda':
                    torch.cuda.default_generators[device.index].manual_seed(seed)
                trainer.actor_optimizer.zero_grad(set_to_none=True)
                synchronize()
                baseline_memory = torch.cuda.memory_allocated(device) if device.type == 'cuda' else None
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                started = time.monotonic()
                loss, features, targets, metrics = trainer._rollout_for_update(batch, True)
                loss.backward()
                synchronize(); timings.append(time.monotonic() - started)
                if device.type == 'cuda':
                    peaks.append(dict(baseline_allocated=baseline_memory,
                        peak_allocated=torch.cuda.max_memory_allocated(device),
                        peak_reserved=torch.cuda.max_memory_reserved(device)))
                if progress is not None:
                    progress('finish', execution_path=name, path_seconds=timings[-1])
                current = [p.grad for p in trainer.actor.parameters()]
                if not bool(torch.isfinite(loss.detach()).all()) or any(
                        gradient is not None and not bool(torch.isfinite(gradient).all()) for gradient in current):
                    raise FloatingPointError(f'{name} produced non-finite loss or Actor gradients')
                check = dict(execution_path=name, passed=True, path_seconds=timings[-1],
                    float32_matmul_precision=torch.get_float32_matmul_precision(),
                    maximum_actor_gradient_difference=0., actor_gradient_relative_l2=0.,
                    maximum_detached_target_difference=0., loss_difference=0.,
                    fk_reuse_counts={key: float(value) for key, value in metrics.items() if key.startswith('fk_')})
                if reference is None:
                    reference = dict(loss=loss.detach(), features=features, targets=targets,
                        gradients=[None if g is None else g.detach().clone() for g in current])
                else:
                    check['loss_difference'] = float((reference['loss'] - loss.detach()).abs())
                    squared_reference, squared_difference = 0., 0.
                    for left, right in zip(reference['gradients'], current):
                        if left is not None and right is not None:
                            difference = left-right
                            check['maximum_actor_gradient_difference'] = max(check['maximum_actor_gradient_difference'], float(difference.abs().max()))
                            squared_reference += float(left.square().sum())
                            squared_difference += float(difference.square().sum())
                    check['actor_gradient_relative_l2'] = math.sqrt(squared_difference / max(squared_reference, 1e-30))
                    component = 'loss'
                    try:
                        torch.testing.assert_close(reference['loss'], loss.detach(), atol=2e-6, rtol=2e-5)
                        component = 'matrix precision mode'
                        if check['float32_matmul_precision'] != original_math_precision:
                            raise AssertionError('Execution backend changed matrix precision mode')
                        component = 'Actor gradient'
                        for left, right in zip(reference['gradients'], current):
                            if (left is None) != (right is None):
                                raise AssertionError('Actor gradient coverage differs')
                            if left is not None:
                                torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
                        if trainer.critic is not None:
                            component = 'Critic features'
                            torch.testing.assert_close(reference['features'], features, atol=2e-6, rtol=2e-5)
                            component = 'detached target'
                            for key in ('rewards', 'values', 'discounts'):
                                left, right = reference['targets'][key], targets[key]
                                check['maximum_detached_target_difference'] = max(check['maximum_detached_target_difference'], float((left-right).abs().max()))
                                torch.testing.assert_close(left, right, atol=2e-4, rtol=2e-5)
                    except AssertionError as error:
                        check.update(passed=False, failed_component=component, error=str(error)[:2000])
                        if progress is not None:
                            progress('checked', **check)
                        raise AssertionError(f'{name} failed {component}: {error}') from error
                checks.append(check)
                if progress is not None:
                    progress('checked', **check)
                del loss, features, targets, metrics, current
        report = dict(passed=True, device=str(device), actor_optimizer_steps=0,
            legacy_forward_backward_seconds=timings[0], batched_forward_backward_seconds=timings[1],
            maximum_actor_gradient_difference=max(row['maximum_actor_gradient_difference'] for row in checks),
            maximum_detached_target_difference=max(row['maximum_detached_target_difference'] for row in checks),
            terminal_bootstrap_gradient_preserved=True, rng_restored=True, execution_path_checks=checks)
        if config.reuse_rollout_fk:
            report.update(reused_fk_forward_backward_seconds=timings[2],fk_reuse_counts=checks[2]['fk_reuse_counts'])
        if config.depth_rollout_fk:
            report.update(depth_batched_fk_forward_backward_seconds=timings[3],
                depth_fk_counts=checks[3]['fk_reuse_counts'])
        if config.compile_rollout_fk:
            report.update(compiled_fk_cold_forward_backward_seconds=timings[3],
                compiled_fk_warm_forward_backward_seconds=timings[4],compiled_fk_reuse_counts=checks[4]['fk_reuse_counts'])
        if peaks:
            report['cuda_memory_bytes_by_execution_path'] = peaks
        return report
    finally:
        trainer.config = config
        if torch.get_float32_matmul_precision() != original_math_precision:
            torch.set_float32_matmul_precision(original_math_precision)
        trainer.actor_optimizer.zero_grad(set_to_none=True)
        trainer.actor.train(actor_mode); trainer.world_model.train(wm_mode)

def select_verified_rollout_execution(trainer, batch, *, seed=731, progress=None):
    """Reject unequal candidates without blocking a verified training path.

    No optimizer step is executed. All ranks select the same path, using the
    intersection of their passed checks and the slowest rank's measured time.
    Only numerical-comparison assertions are recoverable; runtime errors fail.
    """
    original = trainer.config
    modules = [trainer.actor, trainer.world_model, trainer.critic, trainer.anchor_actor,
               getattr(trainer, 'target_critic', None), trainer.tracking.fk]
    modules = [module for module in modules if module is not None]
    parameters = [(parameter, parameter._version, parameter.requires_grad)
        for module in modules for parameter in module.parameters()]
    buffers = [(buffer, buffer.detach().clone()) for module in modules for buffer in module.buffers()]
    checked, error_message = {}, None
    def collect(event, **values):
        if event == 'checked':
            checked[values['execution_path']] = dict(values)
        if progress is not None:
            progress(event, **values)
    try:
        strict = verify_rollout_batching(trainer, batch, seed=seed, progress=collect)
    except AssertionError as error:
        strict = None
        error_message = str(error)[:3000]
    if any(parameter._version != version or parameter.requires_grad != requires_grad
           for parameter, version, requires_grad in parameters):
        raise RuntimeError('Execution probe mutated training parameters or gradient flags')
    if any(not torch.equal(buffer, before) for buffer, before in buffers):
        raise RuntimeError('Execution probe mutated training buffers')
    names = ('legacy', 'batched', 'fk_reuse', 'compiled_fk')
    flags = ({'batched_rollout_values': False, 'reuse_rollout_fk': False, 'compile_rollout_fk': False},
             {'batched_rollout_values': True, 'reuse_rollout_fk': False, 'compile_rollout_fk': False},
             {'batched_rollout_values': True, 'reuse_rollout_fk': True, 'compile_rollout_fk': False},
             {'batched_rollout_values': True, 'reuse_rollout_fk': True, 'compile_rollout_fk': True})
    required = (('legacy',), ('batched',), ('fk_reuse',), ('compiled_fk_cold', 'compiled_fk_warm'))
    if original.depth_rollout_fk:
        names += ('depth_fk',)
        flags = tuple(dict(item, depth_rollout_fk=False) for item in flags) + ({
            'batched_rollout_values': True, 'reuse_rollout_fk': True,
            'compile_rollout_fk': False, 'depth_rollout_fk': True},)
        required += (('depth_fk',),)
    eligible = [all(checked.get(key, {}).get('passed') is True for key in keys) for keys in required]
    times = [checked.get(keys[-1], {}).get('path_seconds', float('inf')) for keys in required]
    parameter = next(trainer.actor.parameters())
    accepted = parameter.new_tensor(eligible, dtype=torch.int32)
    durations = parameter.new_tensor(times, dtype=torch.float64)
    distributed = trainer.distributed
    synchronized = distributed.is_available() and distributed.is_initialized()
    if synchronized:
        distributed.all_reduce(accepted, op=distributed.ReduceOp.MIN)
        distributed.all_reduce(durations, op=distributed.ReduceOp.MAX)
    accepted, durations = accepted.tolist(), durations.tolist()
    choices = [index for index, ok in enumerate(accepted) if ok and math.isfinite(durations[index])]
    if not choices:
        raise RuntimeError('No globally verified rollout execution path is available')
    selected = min(choices, key=lambda index: durations[index])
    trainer.config = replace(original, **flags[selected])
    return dict(schema='verified_rollout_execution_selection_v1',
        selected_mode=names[selected], selected_execution_flags=flags[selected],
        selected_path_passed=True, all_requested_paths_passed=strict is not None,
        rejected_candidate_error=error_message, actor_optimizer_steps=0, persistent_actor_updates=0,
        state_preserved=True, ranks=distributed.get_world_size() if synchronized else 1,
        globally_accepted={name: bool(ok) for name, ok in zip(names, accepted)},
        slowest_rank_warm_seconds={name: value if math.isfinite(value) else None for name, value in zip(names, durations)},
        execution_path_checks=list(checked.values()), strict_probe=strict)
