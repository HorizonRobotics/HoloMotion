"""Opt-in capture of the original accumulated rollout and backward only.

No optimizer, collective, clipping or Critic fit is captured. Explicit dynamic
validation results are checked after every replay, before returning gradients.
"""
from dataclasses import fields, is_dataclass

import torch

from holomotion.src.utils.tensor_checks import DeferredTensorChecks, StaticTensorConstants, require_tensor


def clone_tree(value):
    if isinstance(value, torch.Tensor):
        if value.requires_grad:
            raise ValueError("Replay inputs must be detached")
        return value.clone()
    if is_dataclass(value):
        return type(value)(**{f.name: clone_tree(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {k: clone_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(clone_tree(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unsupported static input: " + type(value).__name__)


def copy_tree(destination, source):
    if isinstance(destination, torch.Tensor):
        if not isinstance(source, torch.Tensor) or (source.shape, source.dtype, source.device) != (destination.shape, destination.dtype, destination.device) or source.requires_grad:
            raise ValueError("CUDA graph input shape/dtype/device changed")
        destination.copy_(source)
    elif is_dataclass(destination):
        if type(source) is not type(destination):
            raise TypeError("CUDA graph input dataclass changed")
        for f in fields(destination):
            copy_tree(getattr(destination, f.name), getattr(source, f.name))
    elif isinstance(destination, dict):
        if not isinstance(source, dict) or source.keys() != destination.keys():
            raise ValueError("CUDA graph input keys changed")
        for k in destination:
            copy_tree(destination[k], source[k])
    elif isinstance(destination, (list, tuple)):
        if type(source) is not type(destination) or len(source) != len(destination):
            raise ValueError("CUDA graph sequence changed")
        for left, right in zip(destination, source):
            copy_tree(left, right)
    elif type(source) is not type(destination) or source != destination:
        raise ValueError("CUDA graph static value changed")


def rollout_noise(trainer, batches):
    """Use the original number, order, shape and dtype of normal RNG calls."""
    prepared = []
    for batch in batches:
        if batch.get("noise") is not None:
            prepared.append(batch)
            continue
        state = batch.get("initial_state")
        state = batch["states"][:, 0] if state is None else state
        contract = trainer.actor.contract
        # Stack time first: each noise[:, step] retains the original contiguous
        # [B, flow_horizon, token_dim] layout, including after clone_tree().
        noise = torch.stack([torch.randn(state.shape[0], contract.horizon, contract.token_dim,
            device=state.device, dtype=state.dtype) for _ in range(trainer.config.horizon)], 0).transpose(0, 1)
        prepared.append(dict(batch, noise=noise))
    return tuple(prepared)


class AccumulatedRolloutGraph:
    def __init__(self, trainer, batches, bc_denominators=None, *, warmup=3):
        self.trainer = trainer
        self.config = trainer.config
        self.parameters = tuple(trainer.actor.parameters())
        device = self.parameters[0].device
        if device.type != "cuda":
            raise ValueError("CUDA rollout capture requires CUDA")
        if self.config.critic_target_mode == "ema" and not trainer.target_critic_ready:
            raise ValueError("Initialize the EMA target before capture; never capture an online fallback")
        if self.config.cold_anchor_coef or self.config.critic_fit_source != "imagined":
            raise ValueError("Capture supports imagined Critic targets without cold anchor")
        if len(batches) != self.config.actor_accumulation_steps or any(b.get("noise") is None for b in batches):
            raise ValueError("Capture requires the complete accumulation and explicit noise")
        self.batches = clone_tree(tuple(batches))
        self.denominators = clone_tree(bc_denominators)
        self.counts = [b["initial_state"].shape[0] if b.get("initial_state") is not None else b["states"].shape[0] for b in batches]
        self.weights = [n / sum(self.counts) for n in self.counts]
        modules = [trainer.actor, trainer.anchor_actor, trainer.world_model, trainer.critic,
                   getattr(trainer, "target_critic", None), trainer.tracking.fk]
        self.modules = tuple(m for m in modules if m is not None)
        self.storage = self._storage_signature()
        self.modes = tuple(m.training for m in self.modules)
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(current)
        self.constants = StaticTensorConstants()
        with torch.cuda.stream(side), self.constants.activate():
            for _ in range(warmup):
                trainer.actor_optimizer.zero_grad(set_to_none=True)
                self._body()
        current.wait_stream(side)
        torch.cuda.synchronize(device)
        trainer.actor_optimizer.zero_grad(set_to_none=True)
        self.checks = DeferredTensorChecks()
        # Preserve the original microbatch forward/backward sequence, but keep
        # each launch graph smaller. Share the private pool only in the same
        # capture/replay order; live outputs and gradient buffers stay referenced.
        self.graphs = []
        self.outputs = []
        with self.checks.collect(), self.constants.activate(frozen=True):
            for batch, weight in zip(self.batches, self.weights):
                graph = torch.cuda.CUDAGraph()
                pool = self.graphs[0].pool() if self.graphs else None
                with torch.cuda.graph(graph, stream=side, pool=pool):
                    self.outputs.append(self._microbatch_body(batch, weight))
                self.graphs.append(graph)
        self.graphs = tuple(self.graphs)
        self.gradients = tuple(p.grad for p in self.parameters)
        # Capture records kernels without running them. Guard tensors become
        # valid only after replay; replay() validates before returning to callers.
        torch.cuda.synchronize(device)

    def _storage_signature(self):
        return tuple((id(t), t.data_ptr(), tuple(t.shape), t.dtype, t.device)
            for m in self.modules for t in (*m.parameters(), *m.buffers()))

    def _microbatch_body(self, batch, weight):
        loss, features, targets, metrics = self.trainer._rollout_for_update(
            batch, True, sample_weight=weight, bc_denominators=self.denominators)
        require_tensor(torch.isfinite(loss).all(), "Non-finite imagined rollout; no Actor optimizer step", FloatingPointError)
        loss.backward()
        return loss.detach(), features, targets, metrics

    def _body(self):
        return [self._microbatch_body(batch, weight)
                for batch, weight in zip(self.batches, self.weights)]

    def replay(self, batches, bc_denominators=None):
        if self.trainer.config != self.config or self._storage_signature() != self.storage or tuple(m.training for m in self.modules) != self.modes:
            raise RuntimeError("CUDA graph model/config storage or mode changed")
        copy_tree(self.batches, tuple(batches))
        copy_tree(self.denominators, bc_denominators)
        for parameter, gradient in zip(self.parameters, self.gradients):
            parameter.grad = gradient
        for graph in self.graphs:
            graph.replay()
        try:
            self.checks.validate()
        except BaseException:
            self.trainer.actor_optimizer.zero_grad(set_to_none=True)
            raise
        return self.outputs


def verify_accumulated_rollout_graph(trainer, batches, *, seed=731, progress=None):
    """Real complete-batch gate; returns the verified graph with zero steps."""
    import math
    import time

    batches = (batches,) if isinstance(batches, dict) else tuple(batches)
    device = next(trainer.actor.parameters()).device
    if device.type != "cuda":
        raise ValueError("GPU graph verification requires CUDA")
    modules = [trainer.actor, trainer.anchor_actor, trainer.world_model, trainer.critic,
               getattr(trainer, "target_critic", None), trainer.tracking.fk]
    modules = tuple(m for m in modules if m is not None)
    parameters = [(p, p._version, p.requires_grad, p.grad)
                  for m in modules for p in m.parameters()]
    buffers = [(b, b.detach().clone()) for m in modules for b in m.buffers()]
    modes = [(m, m.training) for root in modules for m in root.modules()]
    precision = torch.get_float32_matmul_precision()
    original_config = trainer.config
    report = dict(schema="accumulated_original_arithmetic_cuda_graph_probe_v1",
        passed=False, actor_optimizer_steps=0, microbatches=len(batches), checks=[],
        loss_features_actor_gradient_atol=2e-6, detached_targets_atol=2e-4, rtol=2e-5)

    def event(stage, **values):
        if progress is not None:
            progress(stage, **values)

    def eager(prepared, denominators):
        trainer.actor_optimizer.zero_grad(set_to_none=True)
        counts = [b["initial_state"].shape[0] if b.get("initial_state") is not None else b["states"].shape[0] for b in prepared]
        result = []
        for batch, count in zip(prepared, counts):
            loss, features, targets, metrics = trainer._rollout_for_update(batch, True,
                sample_weight=count / sum(counts), bc_denominators=denominators)
            require_tensor(torch.isfinite(loss).all(), "Non-finite eager reference", FloatingPointError)
            loss.backward()
            result.append((loss.detach(), features, targets, metrics))
        return result

    def compare(expected, actual, reference_gradients, name):
        row = dict(name=name, passed=True, maximum_actor_gradient_difference=0.,
            actor_gradient_relative_l2=0., maximum_loss_difference=0., maximum_feature_difference=0.,
            maximum_detached_target_difference=0.)
        squared_reference = squared_difference = 0.
        current = [p.grad for p in trainer.actor.parameters()]
        for left, right in zip(reference_gradients, current):
            if (left is None) != (right is None):
                raise AssertionError("Actor gradient coverage differs")
            if left is not None:
                require_tensor(torch.isfinite(right).all(), "Non-finite graph Actor gradient", FloatingPointError)
                diff = left - right
                row["maximum_actor_gradient_difference"] = max(row["maximum_actor_gradient_difference"], float(diff.abs().max()))
                squared_reference += float(left.square().sum())
                squared_difference += float(diff.square().sum())
        row["actor_gradient_relative_l2"] = math.sqrt(squared_difference / max(squared_reference, 1e-30))
        for left, right in zip(expected, actual):
            row["maximum_loss_difference"] = max(row["maximum_loss_difference"], float((left[0]-right[0]).abs()))
            if left[1] is not None:
                row["maximum_feature_difference"] = max(row["maximum_feature_difference"], float((left[1]-right[1]).abs().max()))
            if left[2] is not None:
                for key in ("rewards", "values", "discounts"):
                    row["maximum_detached_target_difference"] = max(row["maximum_detached_target_difference"], float((left[2][key]-right[2][key]).abs().max()))
        report["checks"].append(row)
        try:
            for left, right in zip(expected, actual):
                torch.testing.assert_close(left[0], right[0], atol=2e-6, rtol=2e-5)
                if left[1] is not None:
                    torch.testing.assert_close(left[1], right[1], atol=2e-6, rtol=2e-5)
                    for key in ("rewards", "values", "discounts"):
                        torch.testing.assert_close(left[2][key], right[2][key], atol=2e-4, rtol=2e-5)
            for left, right in zip(reference_gradients, current):
                if left is not None:
                    torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
            if torch.get_float32_matmul_precision() != precision:
                raise AssertionError("Matrix precision mode changed")
        except AssertionError as error:
            row.update(passed=False, error=str(error)[:1600])
            event("checked", **row)
            raise
        event("checked", **row)

    graph = None
    try:
        trainer.actor.eval(); trainer.world_model.eval()
        # Exercise both branches of the graph-safe first-order product on the
        # actual GPU, including a mixed batch whose zero predicate is global.
        product_maximum_gradient_difference = 0.
        from holomotion.src.utils.tensor_checks import capture_safe_prod
        for zero_case in (False, True):
            value = torch.linspace(.13, .91, 28, device=device).reshape(4, 7)
            if zero_case:
                value[0, 2] = 0.; value[2, 1:3] = 0.
            value.requires_grad_()
            expected_product = value.prod(-1)
            weights = torch.arange(1, 5, device=device, dtype=value.dtype)
            expected_gradient = torch.autograd.grad(expected_product, value, weights)[0]
            with StaticTensorConstants().activate():
                actual_product = capture_safe_prod(value, -1)
            actual_gradient = torch.autograd.grad(actual_product, value, weights)[0]
            torch.testing.assert_close(actual_product, expected_product, atol=0, rtol=0)
            torch.testing.assert_close(actual_gradient, expected_gradient, atol=0, rtol=0)
            product_maximum_gradient_difference = max(product_maximum_gradient_difference,
                float((actual_gradient - expected_gradient).abs().max()))
        product_check = dict(name="capture_product_zero_and_nonzero_gpu", passed=True,
            maximum_product_gradient_difference=product_maximum_gradient_difference)
        report["checks"].append(product_check)
        event("checked", **product_check)
        denominators = trainer._bc_accumulation_denominators(batches)
        with torch.random.fork_rng(devices=[device.index]):
            torch.default_generator.manual_seed(seed)
            torch.cuda.default_generators[device.index].manual_seed(seed)
            cpu_before_noise = torch.random.get_rng_state()
            cuda_before_noise = torch.cuda.get_rng_state(device)
            prepared = rollout_noise(trainer, batches)
            implicit_reference = implicit_gradients = None
            if any(batch.get('noise') is None for batch in batches):
                # Compare against the actual original training path, including
                # stochastic interleaving and per-step memory layout.
                with torch.random.fork_rng(devices=[device.index]):
                    torch.random.set_rng_state(cpu_before_noise)
                    torch.cuda.set_rng_state(cuda_before_noise, device)
                    implicit_reference = clone_tree(eager(batches, denominators))
                    implicit_gradients = [None if p.grad is None else p.grad.detach().clone() for p in trainer.actor.parameters()]
            event("eager_reference_start")
            eager_times = []
            for _ in range(3):
                torch.cuda.synchronize(device); started = time.monotonic()
                expected = clone_tree(eager(prepared, denominators))
                torch.cuda.synchronize(device); eager_times.append(time.monotonic()-started)
            report["eager_complete_accumulation_seconds"] = eager_times
            if implicit_reference is not None:
                compare(implicit_reference, expected, implicit_gradients, 'materialized_noise_vs_original_training')
                report['original_training_noise_layout_and_interleaving_checked'] = True
                del implicit_reference, implicit_gradients
            gradients = [None if p.grad is None else p.grad.detach().clone() for p in trainer.actor.parameters()]
            event("capture_start")
            torch.cuda.reset_peak_memory_stats(device); started = time.monotonic()
            graph = AccumulatedRolloutGraph(trainer, prepared, denominators)
            report["warmup_and_capture_seconds"] = time.monotonic() - started
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["captured_validation_count"] = len(graph.checks.conditions)
            report["captured_graph_count"] = len(graph.graphs)
            report["capture_unit"] = "one original microbatch forward/backward"
            report["original_gradient_accumulation_order_preserved"] = True
            event("capture_ready", warmup_and_capture_seconds=report["warmup_and_capture_seconds"],
                peak_allocated_bytes=report["peak_allocated_bytes"], captured_validation_count=report["captured_validation_count"])
            replay_times = []
            for repeat in range(3):
                event("replay_prepare", repeat=repeat)
                trainer.actor_optimizer.zero_grad(set_to_none=True)
                event("replay_gradients_cleared", repeat=repeat)
                torch.cuda.synchronize(device); started = time.monotonic()
                actual = graph.replay(prepared, denominators)
                torch.cuda.synchronize(device); replay_times.append(time.monotonic()-started)
                report["replay_complete_accumulation_seconds"] = list(replay_times)
                event("replay_computed", repeat=repeat, seconds=replay_times[-1])
                compare(expected, actual, gradients, "same_input_replay_" + str(repeat))
            # Change actual static input data and stochastic draws without changing
            # weights. Eager and graph must agree again, including all gradients.
            second = rollout_noise(trainer, tuple({k:v for k,v in b.items() if k != "noise"} for b in batches))
            expected_second = clone_tree(eager(second, denominators))
            gradients_second = [None if p.grad is None else p.grad.detach().clone() for p in trainer.actor.parameters()]
            actual_second = graph.replay(second, denominators)
            torch.cuda.synchronize(device)
            compare(expected_second, actual_second, gradients_second, "changed_noise_replay")
            invalid = clone_tree(prepared)
            reference = invalid[0]['reference']
            mask = reference.get('mask') if isinstance(reference, dict) else reference.mask
            if mask is not None:
                mask[0].zero_()
                try:
                    graph.replay(invalid, denominators)
                except ValueError as error:
                    if '3/5/14' not in str(error):
                        raise
                    report['changed_input_validation_rejected_before_optimizer'] = True
                else:
                    raise AssertionError('Captured reference guard ignored invalid new input')
            else:
                report['changed_input_validation_rejected_before_optimizer'] = None
        if trainer.config != original_config:
            raise AssertionError("Probe mutated trainer config")
        for parameter, version, requires_grad, _ in parameters:
            if parameter._version != version or parameter.requires_grad != requires_grad:
                raise AssertionError("Probe mutated model weights or gradient flags")
        for buffer, value in buffers:
            if not torch.equal(buffer, value):
                raise AssertionError("Probe mutated model buffer")
        import statistics
        report.update(passed=True, learning_state_preserved=True, rng_restored=True,
            measured_replay_faster=statistics.median(report['replay_complete_accumulation_seconds']) < statistics.median(report['eager_complete_accumulation_seconds']))
        return graph, report
    except BaseException as error:
        report.update(error_type=type(error).__name__, error=str(error)[:2000])
        event("failed", **report)
        raise
    finally:
        for parameter, _, _, gradient in parameters:
            parameter.grad = gradient
        for module, training in modes:
            module.training = training
