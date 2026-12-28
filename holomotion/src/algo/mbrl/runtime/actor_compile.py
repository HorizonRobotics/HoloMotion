"""Standard nn.Module.compile for Actor forwards, with original rollout gates.

The production optimization is PyTorch's public module compile API, as used
for network forwards by rl_games. No manual CUDA graph or derivative is used.
"""
import statistics
import time

import torch

from holomotion.src.algo.mbrl.runtime.rollout_cuda_graph import clone_tree


def _rng_snapshot(device):
    return dict(cpu=torch.random.get_rng_state().clone(),
        cuda=torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None)


def _restore_rng_snapshot(state,device):
    torch.random.set_rng_state(state['cpu'])
    if device.type=='cuda':torch.cuda.set_rng_state(state['cuda'],device)


def _same_rng_snapshot(left,right):
    return (torch.equal(left['cpu'],right['cpu']) and
        ((left['cuda'] is None and right['cuda'] is None) or
         (left['cuda'] is not None and right['cuda'] is not None and torch.equal(left['cuda'],right['cuda']))))


def verify_actor_forward_compile(trainer, batches, *, seed=731, progress=None,
                                 backend="inductor", require_cuda=True):
    batches = (batches,) if isinstance(batches, dict) else tuple(batches)
    device = next(trainer.actor.parameters()).device
    if require_cuda and device.type != "cuda":
        raise ValueError("Actor forward compile acceptance requires CUDA")
    roots = [m for m in (trainer.actor, trainer.anchor_actor, trainer.world_model,
             trainer.critic, getattr(trainer, "target_critic", None), trainer.tracking.fk) if m is not None]
    modules = [trainer.actor, trainer.anchor_actor]
    modules = [m for m in modules if m is not None]
    old = [(m, m._compiled_call_impl) for m in modules]
    if any(call is not None for _, call in old):
        raise ValueError("Compile comparison must start from eager modules")
    modes = [(m, m.training) for root in roots for m in root.modules()]
    parameters = [(p, p._version, p.requires_grad, p.grad) for root in roots for p in root.parameters()]
    buffers = [(b, b.detach().clone()) for root in roots for b in root.buffers()]
    precision = torch.get_float32_matmul_precision()
    entry_rng = _rng_snapshot(device)
    report = dict(schema="standard_actor_forward_compile_v2_rng_replay", passed=False,
        backend=backend, manual_cuda_graph=False, automatic_cuda_graph=False,
        compiled_scope="Actor network forward only; no frozen reference policy",
        microbatches=len(batches), actor_optimizer_steps=0, checks=[],
        rng_strategy="complete-rollout CPU/CUDA RNG snapshot replay; original observation/Flow draw interleaving",
        prefetched_flow_noise=False, changed_rng_source="end of original eager full accumulation, no seed stride",
        loss_features_actor_gradient_atol=2e-6, detached_targets_atol=2e-4, rtol=2e-5)
    def event(stage, **values):
        if progress is not None:
            progress(stage, **values)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def gradients():
        return [None if p.grad is None else p.grad.detach().clone() for p in trainer.actor.parameters()]
    def run(prepared, denominators, rng):
        # Replay the WHOLE accumulation, not each microbatch. Observation noise
        # and Flow latents keep their normal uniform/randn call order.
        with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []):
            _restore_rng_snapshot(rng,device)
            trainer.actor_optimizer.zero_grad(set_to_none=True)
            counts = [b["initial_state"].shape[0] if b.get("initial_state") is not None else b["states"].shape[0] for b in prepared]
            out=[]
            sync(); started=time.monotonic()
            for batch, count in zip(prepared, counts):
                loss, features, targets, _ = trainer._rollout_for_update(batch, True,
                    sample_weight=count/sum(counts), bc_denominators=denominators)
                if not bool(torch.isfinite(loss).all()):
                    raise FloatingPointError("Nonfinite rollout compile probe loss")
                loss.backward()
                out.append(clone_tree((loss.detach(), features, targets)))
            sync(); elapsed=time.monotonic()-started
            return out, gradients(), elapsed, _rng_snapshot(device)
    def compare(reference, actual, name):
        row=dict(name=name, passed=False, maximum_actor_gradient_difference=0.,
                 maximum_loss_difference=0., maximum_feature_difference=0., maximum_target_difference=0.)
        report["checks"].append(row)
        try:
            for left,right in zip(reference[0],actual[0]):
                row["maximum_loss_difference"]=max(row["maximum_loss_difference"],float((left[0]-right[0]).abs()))
                torch.testing.assert_close(left[0],right[0],atol=2e-6,rtol=2e-5)
                if left[1] is not None:
                    row["maximum_feature_difference"]=max(row["maximum_feature_difference"],float((left[1]-right[1]).abs().max()))
                    torch.testing.assert_close(left[1],right[1],atol=2e-6,rtol=2e-5)
                    for key in ("rewards","values","discounts"):
                        row["maximum_target_difference"]=max(row["maximum_target_difference"],float((left[2][key]-right[2][key]).abs().max()))
                        torch.testing.assert_close(left[2][key],right[2][key],atol=2e-4,rtol=2e-5)
            for left,right in zip(reference[1],actual[1]):
                if (left is None)!=(right is None):
                    raise AssertionError("Actor gradient coverage changed")
                if left is not None:
                    if not bool(torch.isfinite(right).all()):
                        raise FloatingPointError("Nonfinite compiled Actor gradient")
                    row["maximum_actor_gradient_difference"]=max(row["maximum_actor_gradient_difference"],float((left-right).abs().max()))
                    torch.testing.assert_close(left,right,atol=2e-6,rtol=2e-5)
            row["passed"]=True
        except (AssertionError,FloatingPointError) as error:
            row["error"]=str(error)[:2000];event("checked",**row);raise
        event("checked",**row)
    compiled=[];accepted=False
    try:
        trainer.actor.eval();trainer.world_model.eval()
        with torch.random.fork_rng(devices=[device.index] if device.type=="cuda" else []):
            torch.default_generator.manual_seed(seed)
            if device.type=="cuda":torch.cuda.default_generators[device.index].manual_seed(seed)
            denominators=trainer._bc_accumulation_denominators(batches)
            rng=_rng_snapshot(device)
            event("original_implicit_noise_reference")
            original=run(batches,denominators,rng)
            event("original_eager_reference")
            references=[run(batches,denominators,rng) for _ in range(3)]
            reference=references[-1];compare(original,reference,"complete_rng_replay_matches_original")
            report["eager_complete_accumulation_seconds"]=[r[2] for r in references]
            event("standard_module_compile_cold")
            for module in modules:
                module.compile(backend=backend,fullgraph=True,dynamic=False,
                               options={"triton.cudagraphs":False} if backend=="inductor" else None)
                compiled.append((module,module._compiled_call_impl))
            cold=run(batches,denominators,rng);report["cold_compile_and_accumulation_seconds"]=cold[2]
            compare(reference,cold,"compiled_cold_full_accumulation")
            measured=[]
            for index in range(3):
                actual=run(batches,denominators,rng);measured.append(actual[2]);compare(reference,actual,f"compiled_warm_{index}")
            report["compiled_complete_accumulation_seconds"]=measured
            event("changed_noise_input")
            # Use the next naturally reached RNG state, with no invented seed
            # increment and no pre-materialized latent/observation tensors.
            changed_rng=original[3]
            report["changed_rng_state_differs"] = not _same_rng_snapshot(rng,changed_rng)
            for module,original_call in old:module._compiled_call_impl=original_call
            changed_reference=run(batches,denominators,changed_rng)
            for module,compiled_call in compiled:module._compiled_call_impl=compiled_call
            compare(changed_reference,run(batches,denominators,changed_rng),"compiled_changed_noise_full_accumulation")
        if torch.get_float32_matmul_precision()!=precision:
            raise AssertionError("Matrix precision changed")
        if any(p._version!=version or p.requires_grad!=requires_grad for p,version,requires_grad,_ in parameters):
            raise RuntimeError("Compile probe mutated parameters or gradient flags")
        if any(not torch.equal(buffer,before) for buffer,before in buffers):
            raise RuntimeError("Compile probe mutated buffers")
        if not _same_rng_snapshot(entry_rng,_rng_snapshot(device)):
            raise RuntimeError("Compile probe advanced caller RNG state")
        eager=statistics.median(report["eager_complete_accumulation_seconds"])
        candidate=statistics.median(report["compiled_complete_accumulation_seconds"])
        report.update(passed=True,rng_restored=True,learning_state_preserved=True,
            original_training_noise_checked=True,measured_compile_faster=candidate<eager,
            eager_median_seconds=eager,compiled_median_seconds=candidate,
            raw_actor_speed_factor=eager/candidate,raw_actor_time_reduction_fraction=1-candidate/eager,
            excludes_collection_world_model_optimizer_and_validation=True)
        accepted=True
        return report
    finally:
        if torch.get_float32_matmul_precision() != precision:
            torch.set_float32_matmul_precision(precision)
        if not accepted:
            for module,original_call in old:module._compiled_call_impl=original_call
        for module,mode in modes:module.train(mode)
        for parameter,_,_,gradient in parameters:parameter.grad=gradient
