"""Tiny interleaved RNG oracle for the existing check-only verifier."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from holomotion.src.algo.mbrl.runtime.eager_checks import verify_deferred_eager_checks
from holomotion.src.utils.tensor_checks import require_tensor

class Trainer:
    def __init__(self):
        self.actor=nn.Linear(3,3);self.world_model=nn.Linear(3,3);self.critic=None;self.target_critic=None
        self.tracking=SimpleNamespace(fk=nn.Linear(3,3));self.config=SimpleNamespace(actor_accumulation_steps=1)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters());self.critic_optimizer=None
        self.updates=0;self.critic_only_updates=0;self.defer_rollout_tensor_checks=False;self.distributed=None
    def _rollout_for_update(self,batch,*args,**kwargs):
        x=batch['initial_state'];require_tensor(torch.isfinite(x).all(),'bad synthetic input')
        for _ in range(5):
            x=self.actor(x+torch.rand_like(x)*.1)+torch.randn_like(x)*.01
        loss=x.square().mean();return loss,x.detach(),dict(rewards=x.detach(),values=x.detach(),discounts=x.detach()),{}
    def _finite(self,losses,modules):
        return all(torch.isfinite(x).all()for x in losses)and all(torch.isfinite(p.grad).all()for m in modules for p in m.parameters()if p.grad is not None)

def test_interleaved_uniform_randn_three_pairs_keep_caller_rng_and_state():
    trainer=Trainer();before=torch.random.get_rng_state().clone();params=[x.detach().clone()for x in trainer.actor.parameters()]
    report=verify_deferred_eager_checks(trainer,{'initial_state':torch.ones(2,3)},require_cuda=False)
    assert report['passed']and report['rng_restored']and len(report['checks'])==3
    assert all(r['maximum_loss_difference']==0 and r['maximum_actor_gradient_difference']==0 for r in report['checks'])
    assert torch.equal(before,torch.random.get_rng_state())
    assert all(torch.equal(a,b)for a,b in zip(params,trainer.actor.parameters()))
    assert trainer.actor_optimizer.state=={}and trainer.updates==0

def test_invalid_input_blocks_backward_optimizer_and_restores_rng():
    trainer=Trainer();before=torch.random.get_rng_state().clone()
    with pytest.raises(ValueError,match='bad synthetic input'):
        verify_deferred_eager_checks(trainer,{'initial_state':torch.full((2,3),float('nan'))},require_cuda=False)
    assert torch.equal(before,torch.random.get_rng_state())and trainer.actor_optimizer.state=={}
    assert all(x.grad is None for x in trainer.actor.parameters())


@pytest.mark.parametrize("failure", [False, True])
def test_native_MoE_diagnostics_restore_on_success_and_error(failure):
    from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
    trainer = Trainer()
    block = GroupedMoEBlock(d_model=4, n_heads=1, num_fine_experts=4,
        num_shared_experts=1, top_k=2)
    trainer.actor.add_module("native_MoE", block)
    names = ("last_routed_expert_usage", "last_routed_active_expert_count",
        "last_routed_max_expert_frac", "last_dense_expert_usage",
        "last_selected_expert_margin_to_unselected")
    original = trainer._rollout_for_update
    saved = {name: block._buffers[name].clone() for name in names}
    state = {name: value.clone() for name, value in trainer.actor.state_dict().items()}
    before = torch.random.get_rng_state().clone()
    def rollout(*args, **kwargs):
        # Match native forward's original diagnostic writes, including eval mode.
        with torch.no_grad():
            for name in names:
                block._buffers[name].fill_(.5)
        if failure:
            raise RuntimeError("synthetic failure after diagnostic writes")
        return original(*args, **kwargs)
    trainer._rollout_for_update = rollout
    if failure:
        with pytest.raises(RuntimeError, match="synthetic failure"):
            verify_deferred_eager_checks(trainer, {'initial_state':torch.ones(2,3)}, require_cuda=False)
    else:
        report = verify_deferred_eager_checks(trainer, {'initial_state':torch.ones(2,3)}, require_cuda=False)
        assert report['passed'] and report['diagnostic_buffers_restored']
        assert set(report['temporary_MoE_diagnostic_buffer_names']) == set(names)
    assert all(torch.equal(block._buffers[name], saved[name]) for name in names)
    assert all(torch.equal(value, state[name]) for name, value in trainer.actor.state_dict().items())
    assert torch.equal(before, torch.random.get_rng_state())
    assert trainer.actor_optimizer.state == {} and trainer.updates == 0
    assert all(value.grad is None for value in trainer.actor.parameters())


@pytest.mark.parametrize("kind", ["normalizer", "unlisted_nonpersistent", "persistent_diagnostic_name"])
def test_only_proven_nonpersistent_MoE_diagnostics_are_exempt(kind):
    trainer = Trainer()
    if kind == "persistent_diagnostic_name":
        from holomotion.src.models.layers.moe_layers import GroupedMoEBlock
        block = GroupedMoEBlock(d_model=4, n_heads=1, num_fine_experts=4,
            num_shared_experts=1, top_k=2)
        block._non_persistent_buffers_set.remove("last_routed_expert_usage")
        trainer.actor.add_module("native_MoE", block)
        with pytest.raises(ValueError, match="became persistent"):
            verify_deferred_eager_checks(trainer, {'initial_state':torch.ones(2,3)}, require_cuda=False)
        return
    trainer.actor.register_buffer("history_mean" if kind == "normalizer" else "other_debug",
        torch.zeros(1), persistent=(kind == "normalizer"))
    name = "history_mean" if kind == "normalizer" else "other_debug"
    original = trainer._rollout_for_update
    def rollout(*args, **kwargs):
        with torch.no_grad():
            getattr(trainer.actor, name).add_(1)
        return original(*args, **kwargs)
    trainer._rollout_for_update = rollout
    with pytest.raises(RuntimeError, match="mutated buffers"):
        verify_deferred_eager_checks(trainer, {'initial_state':torch.ones(2,3)}, require_cuda=False)
