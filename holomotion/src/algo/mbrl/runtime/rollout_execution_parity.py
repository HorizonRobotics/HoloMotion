"""Shared actual-rollout numerical gate for execution-only optimizations."""
import torch

def verify_rollout_execution(trainer, batch, select):
    """Check an execution-only rollout change, without any optimizer update.

    This opt-in first-batch gate preserves RNG, configuration and optimizer
    state. Large reference gradients are held on the execution node's CPU,
    rather than retaining two full Actor gradient sets in CUDA memory.
    """
    import time
    device = next(trainer.actor.parameters()).device
    devices = [device.index] if device.type == 'cuda' else []
    parameters = tuple(p for p in trainer.actor.parameters() if p.requires_grad)
    durations, baseline, expected_grads = [], None, None
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if devices else None
    def snapshot(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: snapshot(v) for k,v in value.items()}
        return value
    def compare(old, new):
        if isinstance(old, torch.Tensor):
            torch.testing.assert_close(new.detach().cpu(), old)
        elif isinstance(old, dict):
            assert old.keys() == new.keys()
            for k in old:
                compare(old[k], new[k])
    maximum = 0.
    try:
        with torch.random.fork_rng(devices=devices):
            for enabled in [False, True]:
                torch.random.set_rng_state(cpu_rng)
                if devices:
                    torch.cuda.set_rng_state(cuda_rng, device)
                select(enabled)
                if devices:
                    torch.cuda.synchronize(device)
                started = time.monotonic()
                result = trainer._rollout_for_update(batch, True)
                grads = torch.autograd.grad(result[0], parameters, allow_unused=True)
                if devices:
                    torch.cuda.synchronize(device)
                durations.append(time.monotonic() - started)
                selected = {'loss': result[0], 'critic_features': result[1], 'critic_rollout': result[2],
                            'metrics': {k:v for k,v in result[3].items() if not k.startswith('fk_')}}
                if not enabled:
                    baseline = snapshot(selected)
                    expected_grads = tuple(None if g is None else snapshot(g) for g in grads)
                    rng_after = torch.random.get_rng_state()
                    cuda_after = torch.cuda.get_rng_state(device) if devices else None
                else:
                    compare(baseline, selected)
                    for a,b in zip(expected_grads, grads):
                        if (a is None) != (b is None):
                            raise AssertionError('Actor gradient coverage changed')
                        if a is not None:
                            actual = b.detach().cpu()
                            torch.testing.assert_close(actual,a)
                            maximum = max(maximum,float((actual-a).abs().max()))
                    torch.testing.assert_close(torch.random.get_rng_state(),rng_after,atol=0,rtol=0)
                    if devices:
                        torch.testing.assert_close(torch.cuda.get_rng_state(device),cuda_after,atol=0,rtol=0)
                del grads, result, selected
        return dict(passed=True,scope='actual Actor rollout objective, Critic features/targets, all Actor gradients and RNG',
            original_fp32_tolerance=True,maximum_actor_gradient_difference=maximum,
            baseline_forward_backward_seconds=durations[0],candidate_forward_backward_seconds=durations[1],
            actor_optimizer_steps=0,optimizer_state_preserved=True,random_state_preserved=True)
    finally:
        select(None)
