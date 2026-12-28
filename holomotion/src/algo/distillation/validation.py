"""Fixed held-out windows for flow loss and integrated state/action diagnostics."""
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate


@torch.no_grad()
def evaluate_fixed_windows(model, dataset, indices, *, device, seed=12345, batch_size=32, integration_windows=64, solver_steps=8, kl_step=0, prior_diagnostics=False):
    if type(prior_diagnostics) is not bool or (
        prior_diagnostics and getattr(model.config, "architecture", None) != "sparse_moe_flow"
    ):
        raise ValueError("Prior diagnostics require a sparse student")
    previous_training = model.training
    model.eval()
    result, source_metrics = {}, defaultdict(lambda: defaultdict(float))
    cuda_devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for mode_index, mode in enumerate(["WholeBody-14", "VR-5", "VR-3", "Pelvis-1"]):
                if dataset.mode_weights.get(mode, 0) <= 0:
                    continue
                items = []
                for index in indices:
                    try:
                        items.append(dataset.get_item(int(index), mode=mode))
                    except ValueError as error:
                        if mode != "Pelvis-1" or "not eligible" not in str(error):
                            raise
                if not items:
                    result[mode] = {"windows": 0, "unavailable": "No eligible held-out locomotion windows"}
                    continue
                totals = defaultdict(float)
                for start in range(0, len(items), batch_size):
                    batch = default_collate(items[start:start + batch_size])
                    values = {name: batch[name].to(device) for name in ["target", "history", "commands", "valid"]}
                    if "prior_commands" in batch:
                        values["prior_commands"] = batch["prior_commands"].to(device)
                        values["latent_noise"] = batch["latent_noise"].to(device)
                        values["kl_step"] = kl_step
                    torch.manual_seed(seed + mode_index * 1009 + start)
                    loss = model.flow_loss(**values)
                    if not all(torch.isfinite(value) for value in loss.values()):
                        raise FloatingPointError("Nonfinite held-out flow loss")
                    n = len(values["target"])
                    for name, value in loss.items():
                        totals[name] += float(value) * n
                    take = min(n, max(0, integration_windows - start))
                    if take:
                        extra = {"prior_commands": values["prior_commands"][:take]} if "prior_commands" in values else {}
                        if prior_diagnostics:
                            # Give both priors the same Flow noise without advancing the posterior RNG.
                            history, goals = values["history"][:take], values["commands"][:take]
                            def prior(condition):
                                with torch.random.fork_rng(devices=cuda_devices):
                                    result = model.sample(history, condition, steps=solver_steps, posterior=False)
                                if not torch.isfinite(result).all():
                                    raise FloatingPointError("Nonfinite prior validation prediction")
                                return result[..., model.contract.state_dim:]
                            action, shuffled = prior(goals), prior(goals.roll(1, 0))
                            target_action = values["target"][:take, ..., model.contract.state_dim:]
                            totals["dense_prior_action_mse"] += float((action - target_action).square().mean((1, 2)).sum())
                            totals["dense_prior_goal_response_mse"] += float((action[:, 0] - shuffled[:, 0]).square().mean(-1).sum())
                        prediction = model.sample(values["history"][:take], values["commands"][:take], steps=solver_steps, **extra)
                        target = values["target"][:take]
                        if not torch.isfinite(prediction).all():
                            raise FloatingPointError("Nonfinite integrated validation prediction")
                        errors = {"action_mse": (prediction[..., 199:] - target[..., 199:]).square().mean((1, 2)), "joint_mse": (prediction[..., 15:44] - target[..., 15:44]).square().mean((1, 2)), "root_position_error_m": torch.linalg.vector_norm(prediction[..., :3] - target[..., :3], dim=-1).mean(1), "link_position_error_m": torch.linalg.vector_norm(prediction[..., 73:199].reshape(take, model.contract.horizon, model.contract.num_links, 9)[..., :3] - target[..., 73:199].reshape(take, model.contract.horizon, model.contract.num_links, 9)[..., :3], dim=-1).mean((1, 2))}
                        for name, value in errors.items():
                            totals[name] += float(value.sum())
                        totals["integrated_windows"] += take
                        for i, source in enumerate(batch["source_id"][:take]):
                            source_metrics[source]["windows"] += 1
                            for name, value in errors.items():
                                source_metrics[source][name] += float(value[i])
                record = {"windows": len(items), **{name: totals[name] / len(items) for name in ["loss", "state_loss", "action_loss"]}}
                integrated = int(totals["integrated_windows"])
                if integrated:
                    record.update(integrated_windows=integrated, action_rmse=(totals["action_mse"] / integrated) ** .5, joint_rmse_rad=(totals["joint_mse"] / integrated) ** .5, root_position_error_m=totals["root_position_error_m"] / integrated, link_position_error_m=totals["link_position_error_m"] / integrated)
                    if prior_diagnostics:
                        record["dense_prior_action_rmse"] = (totals["dense_prior_action_mse"] / integrated) ** .5
                        record["dense_prior_goal_action_delta_rms"] = (totals["dense_prior_goal_response_mse"] / integrated) ** .5
                result[mode] = record
    finally:
        model.train(previous_training)
    active = [value for value in result.values() if value.get("windows", 0)]
    if not active:
        raise ValueError("Validation contains no eligible modes")
    sources = {}
    for source, value in source_metrics.items():
        n = value["windows"]
        sources[source] = {"integrated_windows": int(n), "action_rmse": (value["action_mse"] / n) ** .5, "joint_rmse_rad": (value["joint_mse"] / n) ** .5, "root_position_error_m": value["root_position_error_m"] / n, "link_position_error_m": value["link_position_error_m"] / n}
    return {"loss": float(np.mean([value["loss"] for value in active])), "state_loss": float(np.mean([value["state_loss"] for value in active])), "action_loss": float(np.mean([value["action_loss"] for value in active])), "mode_macro_average": True, "modes": result, "sources": sources, "solver_steps": solver_steps, "scope": "fixed held-out family windows; supervised/integrated diagnostics, not closed-loop success"}
