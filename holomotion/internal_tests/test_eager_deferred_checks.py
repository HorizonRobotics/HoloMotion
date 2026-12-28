"""Opt-in eager tensor assertions preserve synthetic MLP learning updates."""
from dataclasses import asdict, replace
import importlib.util
from pathlib import Path

import pytest
import torch

from holomotion.src.models.policies.flow.baselines.mlp import MLPConfig
from holomotion.src.models.policies.flow.baselines.mlp import MLPTracker
from holomotion.src.utils.tensor_checks import DeferredTensorChecks, require_tensor


def fixture(horizon=3):
    spec = importlib.util.spec_from_file_location(
        'eager_check_fixture', Path(__file__).with_name('_mbrl_accumulation_fixture.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trainer = module.make_trainer(horizon=horizon)
    trainer.config = replace(trainer.config, flow_steps=5,
        critic_target_mode='none', batched_rollout_values=True, reuse_rollout_fk=True,
        max_grad_norm=1., actor_coordinate_grad_clip=.1)
    torch.manual_seed(974)
    trainer.actor = MLPTracker(trainer.actor.contract, MLPConfig(width=24, depth=1))
    with torch.no_grad():
        trainer.actor.output_projection.weight.normal_(0., .002)
        trainer.actor.output_projection.bias.add_(.003)
    trainer.actor_optimizer = torch.optim.Adam(trainer.actor.parameters(),
        lr=trainer.config.actor_lr, betas=trainer.config.actor_adam_betas)
    return trainer, module.make_batch(trainer, count=2)


def record_steps(trainer):
    called = []
    trainer.actor_optimizer.step = lambda *a, **kw: called.append('actor')
    trainer.critic_optimizer.step = lambda *a, **kw: called.append('critic')
    return called


def test_eager_loss_all_actor_gradients_and_learning_state_equal(monkeypatch):
    torch.set_num_threads(1)
    from holomotion.src.utils import tensor_checks
    # This candidate must never activate the existing capture-only derivative.
    monkeypatch.setattr(tensor_checks._CaptureProduct, 'apply',
        lambda *args: (_ for _ in ()).throw(AssertionError('custom capture derivative activated')))
    immediate, batch = fixture()
    deferred, _ = fixture()
    deferred.defer_rollout_tensor_checks = True
    gradients = [None, None]
    for index, trainer in enumerate((immediate, deferred)):
        original = trainer.actor_optimizer.step
        def capture(*args, _index=index, _trainer=trainer, _original=original, **kwargs):
            gradients[_index] = [None if p.grad is None else p.grad.detach().clone()
                                for p in _trainer.actor.parameters()]
            return _original(*args, **kwargs)
        trainer.actor_optimizer.step = capture
    torch.manual_seed(198)
    expected = immediate.update(batch)
    torch.manual_seed(198)
    actual = deferred.update(batch)
    assert actual['actor_loss'] == expected['actor_loss']
    assert actual['deferred_rollout_checks'] is True
    assert actual['deferred_rollout_check_count'] > 0
    assert immediate.updates == deferred.updates == 1
    for a, b in zip(*gradients, strict=True):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    for left, right in ((immediate.actor, deferred.actor),
                        (immediate.world_model, deferred.world_model),
                        (immediate.critic, deferred.critic)):
        for key, value in left.state_dict().items():
            torch.testing.assert_close(value, right.state_dict()[key], atol=0, rtol=0)


@pytest.mark.parametrize('enabled', [False, True])
def test_real_invalid_mask_is_rejected_before_either_optimizer(enabled):
    torch.set_num_threads(1)
    trainer, batch = fixture()
    trainer.defer_rollout_tensor_checks = enabled
    batch['reference'].mask.zero_()
    batch['reference'].mask[:, :2] = 1.
    called = record_steps(trainer)
    with pytest.raises(ValueError, match='Only pelvis-only and 3/5/14-link modes'):
        trainer.update(batch)
    assert called == [] and trainer.updates == 0
    assert all(p.grad is None for p in trainer.actor.parameters())


@pytest.mark.parametrize('enabled', [False, True])
def test_injected_invalid_arithmetic_condition_stops_before_backward(enabled):
    torch.set_num_threads(1)
    trainer, batch = fixture()
    trainer.defer_rollout_tensor_checks = enabled
    original = trainer.world_model.forward
    calls = []
    def invalid(state, *args, **kwargs):
        calls.append(1)
        require_tensor(state.new_zeros((), dtype=torch.bool), 'synthetic invalid arithmetic')
        return original(state, *args, **kwargs)
    trainer.world_model.forward = invalid
    steps = record_steps(trainer)
    with pytest.raises(ValueError, match='synthetic invalid arithmetic'):
        trainer.update(batch)
    assert len(calls) == (trainer.config.horizon if enabled else 1)
    assert steps == [] and trainer.updates == 0
    assert all(p.grad is None for p in trainer.actor.parameters())


def test_shape_and_index_preconditions_remain_immediate():
    trainer, batch = fixture()
    trainer.defer_rollout_tensor_checks = True
    batch['initial_history'] = batch['initial_history'][:, :1]
    calls = []
    original = trainer.world_model.forward
    def forward(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    trainer.world_model.forward = forward
    steps = record_steps(trainer)
    with pytest.raises(ValueError, match='Issued-action history'):
        trainer.update(batch)
    assert calls == steps == []
    checks = DeferredTensorChecks()
    with checks.collect(), pytest.raises(IndexError, match='unsafe index'):
        require_tensor(torch.tensor(False), 'unsafe index', IndexError, defer=False)
    assert checks.conditions == []


class RemoteFailure:
    ReduceOp = torch.distributed.ReduceOp
    is_available = staticmethod(lambda: True)
    is_initialized = staticmethod(lambda: True)
    def __init__(self):
        self.calls = 0
    def all_reduce(self, value, **kwargs):
        self.calls += 1
        value.zero_()


def test_remote_rank_failure_stops_local_optimizer():
    torch.set_num_threads(1)
    trainer, batch = fixture()
    trainer.defer_rollout_tensor_checks = True
    trainer.distributed = RemoteFailure()
    steps = record_steps(trainer)
    with pytest.raises(ValueError, match='another distributed rank'):
        trainer.update(batch)
    assert steps == [] and trainer.updates == 0
    assert trainer.distributed.calls == 1


def test_empty_rank_still_joins_distributed_check():
    dist = RemoteFailure()
    with pytest.raises(ValueError, match='another distributed rank'):
        DeferredTensorChecks().validate(dist, device='cpu')
    assert dist.calls == 1


def test_execution_option_preserves_learning_checkpoint_compatibility():
    trainer, _ = fixture()
    assert trainer.defer_rollout_tensor_checks is False
    state = trainer.state_dict()
    assert 'defer_rollout_tensor_checks' not in asdict(trainer.config)
    assert 'defer_rollout_tensor_checks' not in state
    trainer.defer_rollout_tensor_checks = True
    trainer.load_state_dict(state)
    assert trainer.defer_rollout_tensor_checks is True


@pytest.mark.parametrize('value', [1, None, 'true'])
def test_invalid_execution_flag_and_graph_combination_rejected(value):
    trainer, batch = fixture()
    trainer.defer_rollout_tensor_checks = value
    with pytest.raises(ValueError, match='must be boolean'):
        trainer.update(batch)
    trainer.defer_rollout_tensor_checks = True
    trainer._rollout_graph = object()
    with pytest.raises(ValueError, match='rollout CUDA graph'):
        trainer.update(batch)


def test_strict_probe_preserves_rng_state_and_compares_all_three_pairs():
    from copy import deepcopy
    from holomotion.src.algo.mbrl.runtime.eager_checks import verify_deferred_eager_checks
    torch.set_num_threads(1)
    trainer, batch = fixture()
    before = deepcopy(trainer.actor.state_dict())
    rng = torch.random.get_rng_state().clone()
    proof = verify_deferred_eager_checks(trainer, batch, require_cuda=False)
    assert proof['passed'] and proof['actor_optimizer_steps'] == 0
    assert proof['learning_state_preserved'] and proof['rng_restored']
    assert proof['comparisons'] == len(proof['checks']) == 3
    assert all(z['passed'] and z['maximum_actor_gradient_difference'] == 0 for z in proof['checks'])
    assert all(count>0 for count in proof['deferred_check_counts'])
    assert torch.equal(rng, torch.random.get_rng_state())
    assert trainer.updates == 0 and trainer.defer_rollout_tensor_checks is False
    assert all(p.grad is None for p in trainer.actor.parameters())
    for key, value in before.items():
        torch.testing.assert_close(value, trainer.actor.state_dict()[key], atol=0, rtol=0)


def test_real_gloo_failed_rank_and_empty_rank_both_stop(tmp_path):
    import json
    import os
    import subprocess
    import sys
    script = tmp_path/'gloo_checks.py'
    script.write_text('''from pathlib import Path
import json,sys
import torch
from holomotion.src.utils.tensor_checks import DeferredTensorChecks,require_tensor
torch.set_num_threads(1)
dist=torch.distributed;dist.init_process_group('gloo');rank=dist.get_rank()
p=torch.nn.Parameter(torch.ones(1));optimizer=torch.optim.SGD([p],lr=.1)
checks=DeferredTensorChecks();steps=[];failure=None
with checks.collect():
    if rank==0:require_tensor(torch.tensor(False),'rank0 sentinel')
try:
    checks.validate(dist,device='cpu')
    steps.append(1);p.grad=torch.ones_like(p);optimizer.step()
except ValueError as error:failure=str(error)
count=torch.tensor(int(failure is not None));dist.all_reduce(count)
assert int(count)==2 and not steps and float(p)==1.
Path(sys.argv[1],f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,failure=failure,steps=len(steps))))
dist.destroy_process_group()
''')
    root=Path(__file__).resolve().parents[2]
    env=dict(os.environ,PYTHONPATH=str(root),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
    result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
        '--nproc_per_node','2',str(script),str(tmp_path)],cwd=root,env=env,
        capture_output=True,text=True,timeout=60)
    assert result.returncode==0, (result.stdout+result.stderr)[-3000:]
    outcomes=[json.loads((tmp_path/f'rank{rank}.json').read_text()) for rank in range(2)]
    assert outcomes[0]['failure']=='rank0 sentinel'
    assert 'another distributed rank' in outcomes[1]['failure']
    assert all(z['steps']==0 for z in outcomes)


def test_strict_probe_preserves_resumed_adam_moments_and_existing_gradients():
    from copy import deepcopy
    from holomotion.src.algo.mbrl.runtime.eager_checks import verify_deferred_eager_checks
    torch.set_num_threads(1)
    trainer, batch = fixture()
    trainer.update(batch)
    saved = deepcopy(trainer.actor_optimizer.state_dict())
    gradients = [p.grad for p in trainer.actor.parameters()]
    proof = verify_deferred_eager_checks(trainer, batch, require_cuda=False)
    assert proof['passed'] and trainer.updates == 1
    assert all(p.grad is old for p, old in zip(trainer.actor.parameters(), gradients, strict=True))
    actual = trainer.actor_optimizer.state_dict()
    assert actual['param_groups'] == saved['param_groups']
    for key, values in saved['state'].items():
        for name, value in values.items():
            torch.testing.assert_close(value, actual['state'][key][name], atol=0, rtol=0)


def test_strict_probe_rejects_changed_gradient_and_restores_rng_and_grads():
    from holomotion.src.algo.mbrl.runtime.eager_checks import verify_deferred_eager_checks
    from holomotion.src.utils.tensor_checks import _active_checks
    torch.set_num_threads(1)
    trainer, batch = fixture()
    original = trainer._rollout_for_update
    def wrong(*args, **kwargs):
        loss, features, targets, metrics = original(*args, **kwargs)
        if _active_checks.get() is not None:
            loss.register_hook(lambda gradient: gradient*1000)
        return loss, features, targets, metrics
    trainer._rollout_for_update = wrong
    rng = torch.random.get_rng_state().clone()
    events = []
    with pytest.raises(AssertionError):
        verify_deferred_eager_checks(trainer, batch, require_cuda=False,
            progress=lambda stage, **values: events.append((stage,values)))
    assert trainer.updates == 0 and all(p.grad is None for p in trainer.actor.parameters())
    assert torch.equal(rng,torch.random.get_rng_state())
    assert any(stage=='checked' and not z['passed'] and z['maximum_actor_gradient_difference']>0
               for stage,z in events)


@pytest.mark.parametrize('forced', [False, True])
def test_zero_validation_interval_disables_first_final_and_force(forced):
    torch.set_num_threads(1)
    trainer, batch = fixture()
    trainer.config = replace(trainer.config, validation_every=0)
    trainer.set_validation_batch(batch)
    def forbidden():
        raise AssertionError('disabled fixed-state validation was executed')
    trainer._evaluate_validation = forbidden
    metrics = trainer.update(batch, force_validation=forced)
    assert metrics['fixed_initial_validation_executed'] is False
    assert not any(key.startswith('heldout_') for key in metrics)
    assert metrics['finite'] is True and trainer.updates == 1
