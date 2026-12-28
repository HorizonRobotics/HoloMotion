from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.utils.tensor_checks import DeferredTensorChecks, require_tensor
from holomotion.src.algo.mbrl.runtime.rollout_cuda_graph import clone_tree, copy_tree, rollout_noise


def test_default_validation_raises_immediately_and_restores_after_context_error():
    with pytest.raises(ValueError, match="immediate"):
        require_tensor(torch.tensor(False), "immediate")
    collector = DeferredTensorChecks()
    with pytest.raises(RuntimeError, match="body"):
        with collector.collect():
            require_tensor(torch.tensor(True), "valid")
            raise RuntimeError("body")
    with pytest.raises(ValueError, match="restored"):
        require_tensor(torch.tensor(False), "restored")


def test_deferred_check_observes_updated_capture_output_and_first_error():
    condition = torch.tensor(True)
    collector = DeferredTensorChecks()
    with collector.collect():
        require_tensor(condition, "first", FloatingPointError)
        require_tensor(torch.tensor(False), "second")
    condition.fill_(False)
    with pytest.raises(FloatingPointError, match="first"):
        collector.validate()


def test_collector_rejects_nested_scopes_and_nonboolean_values():
    with DeferredTensorChecks().collect():
        with pytest.raises(RuntimeError, match="nonnested"):
            with DeferredTensorChecks().collect():
                pass
    for value in [True, torch.tensor(1), torch.ones(2, dtype=torch.bool)]:
        with pytest.raises(TypeError):
            require_tensor(value, "bad")


@dataclass(frozen=True)
class Reference:
    value: torch.Tensor
    names: tuple


def test_tree_storage_stays_fixed_and_changed_shapes_or_metadata_rejected():
    source = {"reference": Reference(torch.ones(2, 3), ("pelvis",)), "optional": None}
    target = clone_tree(source)
    pointer = target["reference"].value.data_ptr()
    source["reference"].value.fill_(2)
    copy_tree(target, source)
    assert target["reference"].value.data_ptr() == pointer
    assert torch.equal(target["reference"].value, torch.full((2, 3), 2.))
    with pytest.raises(ValueError, match="static value"):
        copy_tree(target, dict(source, optional=1))
    with pytest.raises(ValueError, match="shape"):
        copy_tree(target, dict(source, reference=Reference(torch.ones(1, 3), ("pelvis",))))


def test_noise_preparation_preserves_original_draws_and_final_rng_state():
    trainer = SimpleNamespace(config=SimpleNamespace(horizon=3),
        actor=SimpleNamespace(contract=SimpleNamespace(horizon=5, token_dim=7)))
    batches = tuple({"initial_state": torch.zeros(n, 71)} for n in [2, 3, 2])
    torch.manual_seed(71)
    expected = [torch.stack([torch.randn(b["initial_state"].shape[0], 5, 7)
        for _ in range(3)], 1) for b in batches]
    expected_rng = torch.random.get_rng_state()
    torch.manual_seed(71)
    actual = rollout_noise(trainer, batches)
    for left, right in zip(expected, actual):
        assert torch.equal(left, right["noise"])
        assert all(right['noise'][:, step].is_contiguous() for step in range(3))
        cloned = clone_tree(right)
        assert all(cloned['noise'][:, step].is_contiguous() for step in range(3))
    assert torch.equal(expected_rng, torch.random.get_rng_state())


def test_explicit_noise_draws_no_rng_and_is_preserved():
    trainer = SimpleNamespace(config=SimpleNamespace(horizon=3))
    noise = torch.zeros(2, 3, 5, 7)
    before = torch.random.get_rng_state()
    actual = rollout_noise(trainer, ({"noise": noise},))
    assert actual[0]["noise"] is noise
    assert torch.equal(before, torch.random.get_rng_state())


def test_runtime_graph_branch_preserves_three_batch_optimizer_and_critic_update():
    from copy import deepcopy
    from dataclasses import replace
    from holomotion.internal_tests._mbrl_accumulation_fixture import make_trainer, make_batch, NoDistributed
    torch.set_num_threads(1)
    eager = make_trainer(accumulation=3, critic=True, horizon=2, distributed=NoDistributed())
    eager.config = replace(eager.config, reuse_rollout_fk=True, batched_rollout_values=True)
    graphed = deepcopy(eager)
    batches = tuple(make_batch(eager) for _ in range(3))
    batches = rollout_noise(eager, batches)

    class ReferenceReplay:
        def replay(self, prepared, denominators):
            result = []
            counts = [b['initial_state'].shape[0] for b in prepared]
            for batch, count in zip(prepared, counts):
                loss, features, targets, metrics = graphed._rollout_for_update(batch, True,
                    sample_weight=count/sum(counts), bc_denominators=denominators)
                loss.backward()
                result.append((loss.detach(), features, targets, metrics))
            return result

    graphed._rollout_graph = ReferenceReplay()
    torch.manual_seed(141)
    expected = eager.update(batches)
    torch.manual_seed(141)
    actual = graphed.update(batches)
    for name in ('actor_loss', 'critic_loss', 'actor_grad_norm', 'imagined_objective'):
        assert actual[name] == pytest.approx(expected[name], abs=1e-10)
    for left, right in zip(eager.actor.parameters(), graphed.actor.parameters()):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    for left, right in zip(eager.critic.parameters(), graphed.critic.parameters()):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert actual['updates'] == expected['updates'] == 1


def test_reference_validation_is_preserved_when_explicitly_deferred():
    from holomotion.internal_tests._mbrl_accumulation_fixture import make_trainer, make_batch, NoDistributed
    trainer = make_trainer(critic=False, distributed=NoDistributed())
    reference = make_batch(trainer)['reference']
    from holomotion.src.algo.mbrl.motion_tracking.tracking_task import TrackingReference
    if isinstance(reference, dict):
        reference = TrackingReference(**reference)
    from dataclasses import replace
    invalid = replace(reference, mask=torch.full((reference.root_pos.shape[0],14), .5))
    with pytest.raises(ValueError, match='binary'):
        invalid.validate(reference.root_pos.shape[0], 1)
    checks = DeferredTensorChecks()
    with checks.collect():
        invalid.validate(reference.root_pos.shape[0], 1)
    with pytest.raises(ValueError, match='binary'):
        checks.validate()


def test_static_host_constants_are_prepared_once_and_frozen_storage_is_reused():
    from holomotion.src.utils.tensor_checks import StaticTensorConstants, static_indices, static_tensor
    value = torch.randn(2, 5, requires_grad=True)
    ids = [3, 1, 3]
    assert static_indices(value, ids) is ids
    expected = value[:, ids]
    expected_gradient = torch.autograd.grad(expected.square().sum(), value)[0]
    cache = StaticTensorConstants()
    with cache.activate():
        index = static_indices(value, ids)
        offset = static_tensor(value, [[1., 2.], [3., 4.]])
        actual = value[:, index]
    assert index.dtype == torch.long
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    torch.testing.assert_close(expected_gradient, torch.autograd.grad(actual.square().sum(), value)[0], atol=0, rtol=0)
    with cache.activate(frozen=True):
        assert static_indices(value, ids) is index
        assert static_tensor(value, [[1., 2.], [3., 4.]]) is offset
        with pytest.raises(RuntimeError, match='unwarmed'):
            static_indices(value, [4])
    assert static_indices(value, ids) is ids


def test_static_constant_context_restores_after_exception():
    from holomotion.src.utils.tensor_checks import StaticTensorConstants, static_indices
    value = torch.zeros(2, 4)
    ids = [1, 2]
    with pytest.raises(RuntimeError, match='body'):
        with StaticTensorConstants().activate():
            assert isinstance(static_indices(value, ids), torch.Tensor)
            raise RuntimeError('body')
    assert static_indices(value, ids) is ids


def test_complete_accumulated_cpu_gradients_match_with_prepared_static_indices():
    from dataclasses import replace
    from holomotion.internal_tests._mbrl_accumulation_fixture import make_trainer, make_batch, NoDistributed
    from holomotion.src.utils.tensor_checks import StaticTensorConstants
    trainer = make_trainer(accumulation=3, critic=True, horizon=2, distributed=NoDistributed())
    trainer.config = replace(trainer.config, reuse_rollout_fk=True, batched_rollout_values=True)
    trainer.actor.eval(); trainer.world_model.eval()
    batches = rollout_noise(trainer, tuple(make_batch(trainer) for _ in range(3)))
    denominator = trainer._bc_accumulation_denominators(batches)
    def evaluate():
        trainer.actor_optimizer.zero_grad(set_to_none=True)
        outputs = []
        for batch in batches:
            loss, features, targets, _ = trainer._rollout_for_update(batch, True,
                sample_weight=1/3, bc_denominators=denominator)
            loss.backward()
            outputs.append((loss.detach().clone(), features.clone()))
        return outputs, [None if p.grad is None else p.grad.clone() for p in trainer.actor.parameters()]
    expected, expected_gradients = evaluate()
    constants = StaticTensorConstants()
    with constants.activate():
        evaluate()
    with constants.activate(frozen=True):
        actual, actual_gradients = evaluate()
    for left, right in zip(expected, actual):
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    for left, right in zip(expected_gradients, actual_gradients):
        assert (left is None) == (right is None)
        if left is not None:
            torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_computed_indices_and_scalar_lookup_preserve_advanced_index_values_and_gradients():
    from holomotion.src.utils.tensor_checks import StaticTensorConstants, static_indices
    value = torch.randn(2, 4, 3, requires_grad=True)
    names = ('pelvis', 'left', 'right', 'head')
    def lookup(requested):
        return tuple(names.index(name) for name in requested)
    expected = value[:, lookup(('head', 'pelvis'))]
    expected_gradient = torch.autograd.grad(expected.square().sum(), value)[0]
    cache = StaticTensorConstants()
    with cache.activate():
        actual = value[:, static_indices(value, lookup(('head', 'pelvis')))]
        scalar = value[:, static_indices(value, names.index('left'))]
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    torch.testing.assert_close(expected_gradient, torch.autograd.grad(actual.square().sum(), value)[0], atol=0, rtol=0)
    torch.testing.assert_close(scalar, value[:, 1], atol=0, rtol=0)
    with cache.activate(frozen=True):
        torch.testing.assert_close(value[:, static_indices(value, lookup(('head', 'pelvis')))], expected, atol=0, rtol=0)


def test_prepared_noise_matches_original_implicit_three_microbatch_loss_and_gradients():
    from dataclasses import replace
    from holomotion.internal_tests._mbrl_accumulation_fixture import make_trainer, make_batch, NoDistributed
    trainer = make_trainer(accumulation=3, critic=True, horizon=2, distributed=NoDistributed())
    trainer.config = replace(trainer.config, reuse_rollout_fk=True, batched_rollout_values=True)
    trainer.actor.eval(); trainer.world_model.eval()
    batches = tuple({key: value for key, value in make_batch(trainer).items() if key != 'noise'} for _ in range(3))
    denominators = trainer._bc_accumulation_denominators(batches)
    def evaluate(items):
        trainer.actor_optimizer.zero_grad(set_to_none=True)
        losses = []
        for item in items:
            loss, _, _, _ = trainer._rollout_for_update(item, True,
                sample_weight=1/3, bc_denominators=denominators)
            loss.backward(); losses.append(loss.detach().clone())
        return losses, [None if p.grad is None else p.grad.clone() for p in trainer.actor.parameters()]
    torch.manual_seed(823)
    expected, expected_gradients = evaluate(batches)
    expected_rng = torch.random.get_rng_state()
    torch.manual_seed(823)
    actual, actual_gradients = evaluate(rollout_noise(trainer, batches))
    assert torch.equal(expected_rng, torch.random.get_rng_state())
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    for left, right in zip(expected_gradients, actual_gradients):
        assert (left is None) == (right is None)
        if left is not None:
            torch.testing.assert_close(left, right, atol=0, rtol=0)


@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("zero_case", ["none", "one", "multiple", "signed", "empty", "singleton"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_capture_product_matches_native_forward_and_global_zero_backward(dim, zero_case, dtype):
    from holomotion.src.utils.tensor_checks import StaticTensorConstants, capture_safe_prod
    torch.manual_seed(319)
    value = torch.randn(4, 7, dtype=dtype)
    if zero_case == 'one': value[0, 2] = 0
    if zero_case == 'multiple': value[0, 2:4] = 0; value[2, 1] = 0
    if zero_case == 'signed': value[0, 2] = -0.
    if zero_case == 'empty': value = value[:0]
    if zero_case == 'singleton': value = value[:, :1]
    value.requires_grad_()
    reference = value.prod(dim)
    weight = torch.randn_like(reference)
    reference_gradient = torch.autograd.grad(reference, value, weight)[0]
    with StaticTensorConstants().activate():
        actual = capture_safe_prod(value, dim)
    gradient = torch.autograd.grad(actual, value, weight)[0]
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.testing.assert_close(gradient, reference_gradient, atol=0, rtol=0)
    native = capture_safe_prod(value, dim)
    assert type(native.grad_fn) is type(reference.grad_fn)


def test_capture_product_rejects_higher_order_gradients_explicitly():
    from holomotion.src.utils.tensor_checks import StaticTensorConstants, capture_safe_prod
    value = torch.rand(3, 4, requires_grad=True)
    with StaticTensorConstants().activate():
        result = capture_safe_prod(value, -1)
    with pytest.raises(RuntimeError, match='first-order'):
        torch.autograd.grad(result.sum(), value, create_graph=True)



def test_microbatch_capture_body_preserves_full_original_accumulation_and_parameters():
    from copy import deepcopy
    from dataclasses import replace
    from holomotion.internal_tests._mbrl_accumulation_fixture import make_trainer, make_batch, NoDistributed
    from holomotion.src.algo.mbrl.runtime.rollout_cuda_graph import AccumulatedRolloutGraph
    from holomotion.src.utils.tensor_checks import StaticTensorConstants
    reference = make_trainer(accumulation=3, critic=True, horizon=2, distributed=NoDistributed())
    reference.config = replace(reference.config, reuse_rollout_fk=True, batched_rollout_values=True)
    reference.actor.eval(); reference.world_model.eval()
    candidate = deepcopy(reference)
    batches = rollout_noise(reference, tuple(make_batch(reference) for _ in range(3)))
    counts = [b['initial_state'].shape[0] for b in batches]
    weights = [n / sum(counts) for n in counts]
    denominators = reference._bc_accumulation_denominators(batches)
    expected = []
    for batch, weight in zip(batches, weights):
        loss, features, targets, metrics = reference._rollout_for_update(
            batch, True, sample_weight=weight, bc_denominators=denominators)
        loss.backward()
        expected.append((loss.detach(), features, targets, metrics))
    before = [p.detach().clone() for p in candidate.actor.parameters()]
    body = AccumulatedRolloutGraph.__new__(AccumulatedRolloutGraph)
    body.trainer, body.batches, body.weights, body.denominators = candidate, batches, weights, denominators
    with StaticTensorConstants().activate():
        actual = body._body()
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left[0], right[0], atol=0, rtol=0)
        torch.testing.assert_close(left[1], right[1], atol=0, rtol=0)
        for key in ('rewards', 'values', 'discounts'):
            torch.testing.assert_close(left[2][key], right[2][key], atol=0, rtol=0)
    for old, left, right in zip(before, reference.actor.parameters(), candidate.actor.parameters()):
        torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
        torch.testing.assert_close(old, right, atol=0, rtol=0)
