"""Standard larger-microbatch comparison at unchanged effective batch size."""
from copy import deepcopy
from dataclasses import fields, is_dataclass
import statistics
import time

import torch

from holomotion.src.algo.mbrl.runtime.rollout_cuda_graph import clone_tree, rollout_noise


def slice_batch(value, ids, total):
    if isinstance(value, torch.Tensor):
        return value[ids] if value.ndim and value.shape[0] == total else value
    if is_dataclass(value):
        return type(value)(**{f.name:slice_batch(getattr(value,f.name),ids,total) for f in fields(value)})
    if isinstance(value,dict):return {k:slice_batch(v,ids,total) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(slice_batch(v,ids,total) for v in value)
    return value


def vector_comparison(reference, candidate):
    """Aggregate errors; observational metrics, never an acceptance threshold."""
    aa = bb = ab = difference = 0.0
    maximum = 0.0
    for a, b in zip(reference, candidate, strict=True):
        if (a is None) != (b is None):
            raise AssertionError("Vector coverage changed")
        if a is None:
            continue
        a, b = a.detach().double(), b.detach().double()
        if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise FloatingPointError("Nonfinite diagnostic vector")
        delta = b - a
        aa += float(a.square().sum())
        bb += float(b.square().sum())
        ab += float((a * b).sum())
        difference += float(delta.square().sum())
        maximum = max(maximum, float(delta.abs().max()))
    return dict(reference_l2=aa**0.5, candidate_l2=bb**0.5,
        difference_l2=difference**0.5,
        relative_l2=(difference / aa)**0.5 if aa else (0.0 if difference == 0 else None),
        cosine=ab / (aa * bb)**0.5 if aa and bb else None,
        maximum_absolute_difference=maximum)


def shadow_adam_comparison(trainer, reference, candidate):
    """Apply real resumed Adam state to disposable parameter copies only.

    This is a numerical diagnostic, with no policy/model instance, optimizer
    mutation, learning step or regularizer in the training algorithm.
    """
    original = trainer.actor_optimizer
    if type(original) not in (torch.optim.Adam, torch.optim.AdamW):
        raise ValueError("Shadow optimizer diagnostic supports Adam and AdamW")
    parameters = list(trainer.actor.parameters())
    if {id(p) for g in original.param_groups for p in g['params']} != {id(p) for p in parameters}:
        raise ValueError("Actor optimizer parameter coverage changed")
    gradients = [[None if g is None else g.detach().clone() for g in side]
        for side in (reference, candidate)]
    dist = trainer.distributed
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if world > 1:
        active = [i for i, p in enumerate(parameters) if p.requires_grad]
        for side in gradients:
            flat = torch.cat([(torch.zeros_like(parameters[i]) if side[i] is None else side[i]).reshape(-1)
                for i in active])
            dist.all_reduce(flat)
            flat.div_(world)
            offset = 0
            for i in active:
                n = parameters[i].numel()
                side[i] = flat[offset:offset+n].view_as(parameters[i]).clone()
                offset += n
    result = dict(distributed_world_size=world,
        averaged_gradient=vector_comparison(*gradients),
        max_grad_norm=trainer.config.max_grad_norm,
        coordinate_grad_clip=trainer.config.actor_coordinate_grad_clip)
    all_clipped = []
    all_updates = []
    all_parameters = []
    norms = []
    for side in gradients:
        shadows = [torch.nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad) for p in parameters]
        mapping = {id(p): q for p, q in zip(parameters, shadows, strict=True)}
        groups = [{**{k: v for k, v in group.items() if k != 'params'},
                   'params': [mapping[id(p)] for p in group['params']]} for group in original.param_groups]
        optimizer = type(original)(groups)
        optimizer.load_state_dict(deepcopy(original.state_dict()))
        for p, g in zip(shadows, side, strict=True):
            p.grad = g
        norms.append(float(torch.nn.utils.clip_grad_norm_(shadows, trainer.config.max_grad_norm)))
        if trainer.config.actor_coordinate_grad_clip is not None:
            torch.nn.utils.clip_grad_value_(shadows, trainer.config.actor_coordinate_grad_clip)
        all_clipped.append([None if p.grad is None else p.grad.detach().clone() for p in shadows])
        optimizer.step()
        all_updates.append([p.detach() - q.detach() for p, q in zip(shadows, parameters, strict=True)])
        all_parameters.append([p.detach().clone() for p in shadows])
        del optimizer, shadows
    result.update(reference_preclip_norm=norms[0], candidate_preclip_norm=norms[1],
        clipped_gradient=vector_comparison(*all_clipped),
        adam_parameter_update=vector_comparison(*all_updates),
        parameters_after_shadow_step=vector_comparison(*all_parameters),
        live_optimizer_steps=0)
    return result


def verify_actor_batching(trainer,batch,*,reference_size,seed=731,progress=None,require_cuda=True,update_error_budget=None):
    if update_error_budget is not None and (type(update_error_budget) not in (float,int) or not 0 < update_error_budget <= .01):
        raise ValueError("Experimental update error budget must be explicit and at most 1 percent")
    if not isinstance(batch,dict) or trainer.config.actor_accumulation_steps != 1:
        raise ValueError("Batching probe currently requires one full candidate batch")
    if any(getattr(trainer.config,k) for k in ("bc_coef","anchor_coef","cold_anchor_coef")):
        raise ValueError("Batching probe requires the return-only policy objective")
    if trainer.actor._compiled_call_impl is not None or getattr(trainer,"_rollout_graph",None) is not None:
        raise ValueError("Batching comparison must use eager execution")
    state=batch.get("initial_state");state=batch["states"][:,0] if state is None else state
    total=state.shape[0];device=state.device
    if type(reference_size) is not int or reference_size<1 or total%reference_size or reference_size>=total:
        raise ValueError("Reference microbatch must exactly divide the larger batch")
    if require_cuda and device.type!="cuda":raise ValueError("Batching runtime acceptance requires CUDA")
    roots=[m for m in (trainer.actor,trainer.world_model,trainer.critic,getattr(trainer,"target_critic",None),trainer.tracking.fk) if m is not None]
    params=[(p,p._version,p.requires_grad,p.grad) for m in roots for p in m.parameters()]
    buffers=[(b,b.detach().clone()) for m in roots for b in m.buffers()]
    modes=[(m,m.training) for root in roots for m in root.modules()]
    precision=torch.get_float32_matmul_precision()
    report=dict(schema="larger_microbatch_same_population_v1",passed=False,actor_optimizer_steps=0,
        update_error_budget=update_error_budget,
        validation_mode="strict" if update_error_budget is None else "bounded_short_training_trial",
        strict_pointwise_passed=False,bounded_update_trial_passed=False,
        reference_microbatch_size=reference_size,reference_accumulation_steps=total//reference_size,
        candidate_microbatch_size=total,candidate_accumulation_steps=1,local_logical_batch=total,
        loss_features_actor_gradient_atol=2e-6,detached_targets_atol=2e-4,rtol=2e-5,checks=[])
    def event(stage,**values):
        if progress is not None:progress(stage,**values)
    def sync():
        if device.type=="cuda":torch.cuda.synchronize(device)
    def run(prepared,size):
        trainer.actor_optimizer.zero_grad(set_to_none=True);rows=[]
        sync()
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        started=time.monotonic()
        for lo in range(0,total,size):
            part=slice_batch(prepared,slice(lo,lo+size),total)
            loss,features,targets,_=trainer._rollout_for_update(part,True,sample_weight=size/total)
            if not bool(torch.isfinite(loss).all()):raise FloatingPointError("Nonfinite batch probe loss")
            loss.backward();rows.append(clone_tree((loss.detach(),features,targets)))
        sync();seconds=time.monotonic()-started
        combined_loss=rows[0][0]
        for row in rows[1:]:combined_loss=combined_loss+row[0]
        features=torch.cat([r[1] for r in rows],0) if rows[0][1] is not None else None
        targets={key:torch.cat([r[2][key] for r in rows],0) for key in ("rewards","values","discounts")} if rows[0][2] is not None else None
        gradients=[None if p.grad is None else p.grad.detach().clone() for p in trainer.actor.parameters()]
        return dict(loss=combined_loss,features=features,targets=targets,gradients=gradients,seconds=seconds,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None)
    def compare(left,right,name):
        row=dict(name=name,passed=False,maximum_actor_gradient_difference=None,maximum_loss_difference=float((left["loss"]-right["loss"]).abs()))
        report["checks"].append(row)
        try:
            maximum=0.
            for a,b in zip(left["gradients"],right["gradients"]):
                if (a is None)!=(b is None):raise AssertionError("Actor gradient coverage changed")
                if a is not None:
                    if not bool(torch.isfinite(b).all()):raise FloatingPointError("Nonfinite candidate Actor gradient")
                    maximum=max(maximum,float((a-b).abs().max()))
            row["maximum_actor_gradient_difference"]=maximum
            row["raw_gradient"]=vector_comparison(left["gradients"],right["gradients"])
            row["shadow_adam"]=shadow_adam_comparison(trainer,left["gradients"],right["gradients"])
            row["reference_seconds"]=left["seconds"]
            row["candidate_seconds"]=right["seconds"]
            row["relative_loss_difference"]=float((left["loss"]-right["loss"]).abs()/left["loss"].abs().clamp_min(1e-6))
            for result in (left,right):
                tensors=([result["features"]] if result["features"] is not None else [])
                tensors+=list((result["targets"] or {}).values())
                if not all(bool(torch.isfinite(x).all()) for x in tensors):
                    raise FloatingPointError("Nonfinite batch features or targets")
            torch.testing.assert_close(left["loss"],right["loss"],atol=2e-6,rtol=2e-5)
            if left["features"] is not None:
                row["maximum_feature_difference"]=float((left["features"]-right["features"]).abs().max())
                torch.testing.assert_close(left["features"],right["features"],atol=2e-6,rtol=2e-5)
                for key in ("rewards","values","discounts"):
                    torch.testing.assert_close(left["targets"][key],right["targets"][key],atol=2e-4,rtol=2e-5)
            for a,b in zip(left["gradients"],right["gradients"]):
                if a is not None:torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
            row["passed"]=True
        except FloatingPointError as error:
            row["error"]=str(error)[:2000];event("checked",**row);raise
        except AssertionError as error:
            row["error"]=str(error)[:2000]
            if update_error_budget is None:
                event("checked",**row);raise
        if update_error_budget is not None:
            errors=[row["relative_loss_difference"]]+[row["shadow_adam"][key]["relative_l2"]
                for key in ("averaged_gradient","clipped_gradient","adam_parameter_update")]
            row["bounded_update_trial_passed"]=all(x is not None and x <= update_error_budget for x in errors)
            if not row["bounded_update_trial_passed"]:
                event("checked",**row)
                raise AssertionError("Explicit short-training update error budget exceeded")
        event("checked",**row)
    try:
        trainer.actor.eval();trainer.world_model.eval()
        with torch.random.fork_rng(devices=[device.index] if device.type=="cuda" else []):
            torch.default_generator.manual_seed(seed)
            if device.type=="cuda":torch.cuda.default_generators[device.index].manual_seed(seed)
            prepared=rollout_noise(trainer,(batch,))[0]
            event("reference_accumulation")
            reference_runs=[run(prepared,reference_size) for _ in range(3)];reference=reference_runs[-1]
            event("larger_microbatch")
            candidates=[run(prepared,total) for _ in range(3)]
            event("timings", reference_seconds=[r["seconds"] for r in reference_runs],
                candidate_seconds=[r["seconds"] for r in candidates],
                reference_peak_allocated_bytes=max((r["peak_allocated_bytes"] or 0) for r in reference_runs),
                candidate_peak_allocated_bytes=max((r["peak_allocated_bytes"] or 0) for r in candidates),
                strict_gate_passed=None, actor_optimizer_steps=0)
            for index,result in enumerate(candidates):compare(reference,result,f"larger_microbatch_{index}")
            changed=dict(batch);changed.pop("noise",None);changed=rollout_noise(trainer,(changed,))[0]
            compare(run(changed,reference_size),run(changed,total),"changed_noise_larger_microbatch")
        if any(p._version!=version or p.requires_grad!=required for p,version,required,_ in params):raise RuntimeError("Batching probe mutated learning parameters")
        if any(not torch.equal(b,before) for b,before in buffers):raise RuntimeError("Batching probe mutated buffers")
        if torch.get_float32_matmul_precision()!=precision:raise RuntimeError("Batching probe changed precision")
        eager=[r["seconds"] for r in reference_runs];fast=[r["seconds"] for r in candidates]
        strict_passed=all(row["passed"] for row in report["checks"])
        bounded_passed=update_error_budget is not None and all(row["bounded_update_trial_passed"] for row in report["checks"])
        report.update(passed=strict_passed,strict_pointwise_passed=strict_passed,bounded_update_trial_passed=bounded_passed,rng_restored=True,learning_state_preserved=True,reference_seconds=eager,candidate_seconds=fast,
            measured_candidate_faster=statistics.median(fast)<statistics.median(eager),raw_actor_speed_factor=statistics.median(eager)/statistics.median(fast),
            reference_peak_allocated_bytes=max((r["peak_allocated_bytes"] or 0) for r in reference_runs),
            candidate_peak_allocated_bytes=max((r["peak_allocated_bytes"] or 0) for r in candidates))
        return report
    finally:
        for m,mode in modes:m.train(mode)
        for p,_,_,gradient in params:p.grad=gradient
