"""BC/SFT implementation, including DAgger dataset aggregation.

CLI: holomotion.src.training.train_distillation.
"""
import copy
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, WeightedRandomSampler
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.data.rollout.windows import RolloutWindows
from holomotion.src.models.policies.flow.factory import build_student
from holomotion.src.utils.runtime_inputs import require_new_output
from holomotion.src.utils.runtime_inputs import verify_input_file


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def fit_statistics(dataset, count=1024, seed=0, source_probabilities=None):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.multinomial(sampler_weights(dataset, source_probabilities), min(count, len(dataset)), replacement=False, generator=generator).numpy()
    targets, histories = [], []
    for index in indices:
        item = dataset[int(index)]
        targets.append(item["target"])
        histories.append(item["history"])
    y, h = torch.cat(targets), torch.cat(histories)
    return y.mean(0), y.std(0, unbiased=False).clamp_min(.01), h.mean(0), h.std(0, unbiased=False).clamp_min(.01)


def sampler_weights(dataset, source_probabilities=None, new_data_fraction=None, dagger_round=None,
                    condition_profile_probabilities=None):
    if hasattr(dataset, "window_counts"):
        row_counts = dataset.window_counts
    else:
        row_counts = np.bincount([row for row, _ in dataset.index], minlength=len(dataset.rows))
    groups, counts = [], {}
    for (_, meta), number in zip(dataset.rows, row_counts):
        group = meta["source_id"], "new" if dagger_round is not None and meta.get("dagger_round") == dagger_round else "old"
        groups.append(group)
        counts[group] = counts.get(group, 0) + int(number)
    available = {group[0] for group, number in counts.items() if number}
    if source_probabilities is not None and available != set(source_probabilities):
        raise ValueError("Training sources do not match the configured source probabilities")
    if new_data_fraction is not None and not 0 <= new_data_fraction <= 1:
        raise ValueError("Invalid DAgger replay fraction")
    per_row = []
    for group in groups:
        source, stage = group
        if not counts[group]:
            per_row.append(0.)
            continue
        source_weight = source_probabilities[source] if source_probabilities else 1 / len(available)
        if new_data_fraction is None:
            stage_weight = counts[group] / sum(n for (s, _), n in counts.items() if s == source)
        else:
            stages = {g[1] for g, n in counts.items() if g[0] == source and n}
            stage_weight = (new_data_fraction if stage == "new" else 1 - new_data_fraction) if len(stages) == 2 else 1
        per_row.append(source_weight * stage_weight / counts[group])
    weights = np.repeat(np.asarray(per_row, dtype=np.float64), row_counts)
    if condition_profile_probabilities is not None:
        from holomotion.src.core.representation.sparse_goals import profile_probabilities
        desired = np.asarray(profile_probabilities(condition_profile_probabilities))
        labels = dataset.condition_profiles()
        if (labels.shape != weights.shape or not np.isfinite(labels).all()
                or not np.isin(labels, [0, 1, 2]).all()):
            raise ValueError("Invalid sparse condition profile labels")
        labels = labels.astype(np.int64)
        # Preserve each source/replay-stage mass while adjusting its profile mix.
        for group in set(groups):
            selected = np.repeat(np.asarray([g == group for g in groups]), row_counts)
            mass = np.bincount(labels[selected], weights=weights[selected], minlength=3)
            total = mass.sum()
            if not total:
                continue
            if np.any((desired > 0) & (mass == 0)):
                raise ValueError("Requested condition profile missing from replay group")
            factors = np.divide(desired * total, mass, out=np.zeros(3), where=mass > 0)
            weights[selected] *= factors[labels[selected]]
    return torch.from_numpy(weights)


def save_checkpoint(path, model, optimizer, ema, step, config):
    bare = model.module if isinstance(model, DistributedDataParallel) else model
    payload = {**bare.configuration(), "state_dict": bare.state_dict(), "ema_state_dict": ema.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "training_config": config, "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}}
    if getattr(bare.config, "architecture", None) == "sparse_moe_flow":
        payload["optimizer_updates"] = int(config.get("kl_step_offset", 0)) + step
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_student(path, device="cpu", use_ema=True):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_student(TrajectoryContract(**payload["contract"]), payload["model"])
    model.load_state_dict(payload["ema_state_dict"] if use_ema else payload["state_dict"], strict=True)
    return model.to(device).eval(), payload


def initialize_for_finetune(model, checkpoint, *, use_ema=True, expected_step=None,
                            expected_bytes=None, expected_sha256=None, expected_optimizer_updates=None):
    """Load a parent policy and its normalizers; optimizer and step counter restart."""
    identity = verify_input_file("finetune_checkpoint", checkpoint, expected_bytes=expected_bytes,
                                 expected_sha256=expected_sha256, attest=True)
    payload = torch.load(identity["path"], map_location="cpu", weights_only=False)
    expected = model.configuration()
    if payload["contract"] != expected["contract"] or payload["model"] != expected["model"]:
        raise ValueError("Fine-tune checkpoint contract or model configuration differs")
    if expected_step is not None and int(payload["step"]) != int(expected_step):
        raise ValueError("Fine-tune parent is not the requested training step")
    parent_updates = int(payload.get("optimizer_updates", payload["step"]))
    if expected_optimizer_updates is not None and parent_updates != expected_optimizer_updates:
        raise ValueError("Fine-tune parent does not match the requested cumulative optimizer updates")
    key = "ema_state_dict" if use_ema else "state_dict"
    model.load_state_dict(payload[key], strict=True)
    return {"type": "finetune", "checkpoint": str(checkpoint),
            "sha256": identity["verified_sha256"],
            "parent_training_step": int(payload["step"]), "weight_source": key,
            "parent_optimizer_updates": parent_updates,
            "normalization_preserved": True, "optimizer_reset": True, "new_step_start": 0}


def open_replay(config, *, split):
    """Use the same window and schema checks for preflight and training."""
    from holomotion.src.data.rollout.packed_data import PackedRolloutWindows

    sparse = config.get("model", {}).get("architecture") == "sparse_moe_flow"
    packed = config.get("packed_root")
    if sparse and not packed:
        raise ValueError("Sparse training requires verified packed replay")
    arguments = dict(split=split, stride=config.get("stride", 2),
                     mode_weights=config.get("mode_weights"), seed=config.get("seed", 0))
    if split == "val":
        arguments.update(stride=config.get("validation_stride", 30), deterministic_modes=True)
    if sparse:
        from holomotion.src.core.representation.sparse_goals import require_goal_origin

        arguments.update(time_sparse=True,
                         posterior_uses_full_body=config["model"].get("posterior_uses_full_body", False))
    loader = PackedRolloutWindows if packed else RolloutWindows
    dataset = loader(packed or config["data_roots"], **arguments)
    if sparse:
        require_goal_origin(dataset)
    if "required_sparse_localization_noise_m" in config:
        if not sparse:
            raise ValueError("Localization noise contract requires sparse training")
        from holomotion.src.core.representation.sparse_goals import require_localization_noise

        require_localization_noise(dataset, config["required_sparse_localization_noise_m"])
    if config.get("prediction_horizon", dataset.contract.horizon) != dataset.contract.horizon:
        raise ValueError("Training target horizon differs from the requested student horizon")
    return dataset


def preflight_run(config):
    """Read replay schemas and check local weights without loading a model or CUDA."""
    require_new_output(Path(config["output"]))
    if config.get("resume") and config.get("finetune_checkpoint"):
        raise ValueError("Resume and fine-tune initialization are mutually exclusive")
    files = {}
    for key in ("resume", "finetune_checkpoint"):
        if config.get(key):
            files[key] = verify_input_file(key, config[key], expected_bytes=config.get(f"{key}_bytes"),
                                           expected_sha256=config.get(f"{key}_sha256"))
    trainset = open_replay(config, split="train")
    counts = {"train": len(trainset)}
    if config.get("validation_every"):
        valset = open_replay(config, split="val")
        counts["val"] = len(valset)
        if ({meta["origin_motion_family_id"] for _, meta in trainset.rows}
                & {meta["origin_motion_family_id"] for _, meta in valset.rows}):
            raise ValueError("Motion-family leakage into validation")
    return dict(status="preflight_passed", windows=counts, files=files, gpu_runtime_verified=False)


def train(config):
    import math
    from holomotion.src.algo.distillation.validation import evaluate_fixed_windows
    config = dict(config)
    time_sparse = config.get("model", {}).get("architecture") == "sparse_moe_flow"
    if time_sparse:
        if config.get("bf16", False):
            raise ValueError("Sparse V1 preserves FP32 training")
        if not config.get("packed_root"):
            raise ValueError("Sparse A requires the verified packed replay")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != int(config.get("expected_world_size", world)):
        raise ValueError("Runtime world size differs from the single-source training topology")
    use_cuda = config.get("device", "cuda").startswith("cuda")
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    if world > 1:
        torch.distributed.init_process_group("nccl" if use_cuda else "gloo")
    seed = config.get("seed", 0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(config.get("cpu_threads", 1))
    output = Path(config["output"])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / "resolved_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    if world > 1:
        torch.distributed.barrier()
    dataset = open_replay(config, split="train")
    bare = build_student(dataset.contract, config.get("model", {})).to(device)
    checkpoint_obs_embed = config.get("checkpoint_obs_embed", False)
    reuse_router = config.get("reuse_flow_router_encoding", False)
    expert_backend = config.get("expert_gemm_backend", "torch")
    if type(checkpoint_obs_embed) is not bool or type(reuse_router) is not bool:
        raise ValueError("Supervised execution options must be booleans")
    if expert_backend not in ("torch", "cublas_fp32"):
        raise ValueError("Unknown supervised expert GEMM backend")
    if checkpoint_obs_embed or reuse_router or expert_backend != "torch":
        if bare.config.architecture not in ("moe_flow", "sparse_moe_flow"):
            raise ValueError("Selected supervised execution options require a MoE Flow actor")
        bare.backbone.checkpoint_obs_embed = checkpoint_obs_embed
        bare.reuse_flow_router_encoding = reuse_router
        if expert_backend != "torch":
            from holomotion.src.models.layers.ops.fp32_grouped_mm import configure_expert_backend
            configure_expert_backend(bare, expert_backend)
    if config.get("resume") and config.get("finetune_checkpoint"):
        raise ValueError("Resume and fine-tune initialization are mutually exclusive")
    initialization = {"type": "scratch"}
    if config.get("finetune_checkpoint"):
        initialization = initialize_for_finetune(bare, config["finetune_checkpoint"],
            use_ema=config.get("finetune_use_ema", True), expected_step=config.get("required_initial_step"),
            expected_bytes=config.get("finetune_checkpoint_bytes"),
            expected_sha256=config.get("finetune_checkpoint_sha256"),
            expected_optimizer_updates=config.get("kl_step_offset") if time_sparse else None)
        if time_sparse:
            config["kl_step_offset"] = initialization["parent_optimizer_updates"]
    else:
        bare.set_statistics(*[value.to(device) for value in fit_statistics(dataset, config.get("statistics_windows", 1024), seed, config.get("source_probabilities"))])
    if rank == 0:
        initialization.update(prediction_horizon=bare.contract.horizon, command_frames=bare.contract.command_frames,
            policy_hz=bare.contract.policy_hz, solver_steps=config.get("solver_steps", 8),
            target_token_dim=bare.contract.token_dim)
        (output / "initialization_receipt.json").write_text(json.dumps(initialization, indent=2) + "\n")
    optimizer = torch.optim.AdamW(bare.parameters(), lr=config.get("learning_rate", 1e-4), weight_decay=config.get("weight_decay", .01))
    start, resume_payload = 0, None
    if config.get("resume"):
        _, resume_payload = load_student(config["resume"], use_ema=False)
        if resume_payload["contract"] != bare.configuration()["contract"] or resume_payload["model"] != bare.configuration()["model"]:
            raise ValueError("Resume configuration is incompatible")
        bare.load_state_dict(resume_payload["state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer"])
        start = int(resume_payload["step"])
        if time_sparse:
            config["kl_step_offset"] = int(resume_payload["optimizer_updates"]) - start
    if rank == 0:
        (output / "resolved_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    ema = copy.deepcopy(bare).eval()
    if resume_payload is not None:
        ema.load_state_dict(resume_payload["ema_state_dict"])
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    model = DistributedDataParallel(bare, device_ids=[local_rank] if use_cuda else None) if world > 1 else bare
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)
    weights = sampler_weights(dataset, config.get("source_probabilities"), config.get("new_data_fraction"), config.get("dagger_round"), config.get("condition_profile_probabilities"))
    generator = torch.Generator().manual_seed(seed + rank)
    steps = int(config.get("steps", 100000))
    if steps <= start:
        raise ValueError("Training steps must exceed resumed step")
    batch_size = int(config.get("batch_size", 64))
    sampler = WeightedRandomSampler(weights, num_samples=(steps - start) * batch_size, replacement=True, generator=generator)
    workers = config.get("workers", 0)
    worker_options = {"prefetch_factor": 1, "persistent_workers": True} if workers else {}
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=workers, worker_init_fn=seed_worker, generator=generator, pin_memory=use_cuda, **worker_options)
    profile_counts = (torch.zeros(3, dtype=torch.long)
                      if config.get("condition_profile_probabilities") is not None else None)
    writer, log_file, valset, val_indices = None, None, None, None
    validation_every = int(config.get("validation_every", 0))
    best = float("inf")
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output / "tensorboard"))
        log_file = (output / "metrics.jsonl").open("a")
        (output / "model_contract.json").write_text(json.dumps({**bare.configuration(), "parameters": sum(p.numel() for p in bare.parameters()), "dataset_fingerprint": getattr(dataset, "fingerprint", None), "physics_results": "not assessed by BC loss"}, indent=2) + "\n")
        if validation_every:
            valset = open_replay(config, split="val")
            available = {meta["source_id"] for _, meta in valset.rows}
            priors = config.get("validation_source_probabilities", config.get("source_probabilities"))
            if config.get("require_all_validation_sources", False) and priors and available != set(priors):
                raise ValueError("Held-out validation is missing a required source")
            present = {source: priors[source] for source in available} if priors else None
            validation_strategy = config.get("validation_sampling_strategy", "source_balanced")
            if validation_strategy not in {"source_balanced", "uniform_window"}:
                raise ValueError("Unknown validation sampling strategy")
            val_weights = torch.ones(len(valset), dtype=torch.float64) if validation_strategy == "uniform_window" else sampler_weights(valset, present, config.get("validation_new_data_fraction"), config.get("dagger_round"))
            val_indices = torch.multinomial(val_weights, min(len(valset), config.get("validation_windows", 256)), replacement=False, generator=torch.Generator().manual_seed(seed + 9871)).tolist()
            train_families = {meta["origin_motion_family_id"] for _, meta in dataset.rows}
            val_families = {meta["origin_motion_family_id"] for _, meta in valset.rows}
            if train_families & val_families:
                raise ValueError("Motion-family leakage into validation")
            plan = {"indices": val_indices, "family_split_disjoint": True, "available_sources": sorted(available), "sampling_strategy": validation_strategy, "missing_sources": sorted(set(priors or {}) - available), "dataset_fingerprint": getattr(dataset, "fingerprint", None), "validation_stride": config.get("validation_stride", 30), "seed": seed + 12345, "mode_average": "macro across available control modes; Pelvis1 only eligible locomotion"}
            (output / "validation_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    amp = bool(config.get("bf16", False) and use_cuda)
    started = time.monotonic()

    def validate(step):
        nonlocal best
        if world > 1:
            torch.distributed.barrier()
        if rank == 0:
            record = {"kind": "validation", "step": step, "seconds": time.monotonic() - started, **evaluate_fixed_windows(ema, valset, val_indices, device=device, seed=seed + 12345, batch_size=config.get("validation_batch_size", 32), integration_windows=config.get("integration_windows", 64), solver_steps=config.get("solver_steps", 8), kl_step=int(config.get("kl_step_offset", 0)) + step, prior_diagnostics=config.get("validation_prior_diagnostics", False))}
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            for name in ["loss", "state_loss", "action_loss"]:
                writer.add_scalar("validation/" + name, record[name], step)
            for mode, metrics in record["modes"].items():
                for name, value in metrics.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar("validation/" + mode + "/" + name, value, step)
            (output / "validation_latest.json").write_text(json.dumps(record, indent=2) + "\n")
            if record["action_loss"] < best:
                best = record["action_loss"]
                save_checkpoint(output / "best_validation.pt", model, optimizer, ema, step, config)
                (output / "best_validation.json").write_text(json.dumps({"step": step, "selection": "fixed held-out family mode-macro action flow loss", "value": best, "checkpoint": "best_validation.pt"}, indent=2) + "\n")
            print(json.dumps({"kind": "validation", "step": step, "loss": record["loss"], "action_loss": record["action_loss"]}), flush=True)
        if world > 1:
            torch.distributed.barrier()

    model.train()
    try:
        if validation_every:
            validate(start)
        if rank == 0 and config.get("save_initial", False):
            save_checkpoint(output / f"model_{start}.pt", model, optimizer, ema, start, config)
        for step, batch in enumerate(loader, start + 1):
            if profile_counts is not None:
                profile_counts += torch.bincount(batch["condition_profile"], minlength=3)
            warmup = int(config.get("warmup_steps", 0))
            base_lr = config.get("learning_rate", 1e-4)
            if warmup and step <= warmup:
                lr = base_lr * step / warmup
            elif config.get("cosine_decay", False):
                progress = min(1., max(0., (step - warmup) / max(1, steps - warmup)))
                minimum = config.get("minimum_learning_rate", base_lr * .1)
                lr = minimum + (base_lr - minimum) * .5 * (1 + math.cos(math.pi * progress))
            else:
                lr = base_lr
            for group in optimizer.param_groups:
                group["lr"] = lr
            fields = ["target", "history", "commands", "valid"] + (["prior_commands", "latent_noise"] if time_sparse else [])
            values = {name: batch[name].to(device, non_blocking=True) for name in fields}
            if time_sparse:
                values["kl_step"] = int(config.get("kl_step_offset", 0)) + step - 1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = bare.flow_loss(**values, velocity_model=model)
            if not torch.isfinite(loss["loss"]):
                raise FloatingPointError("Nonfinite flow matching loss")
            loss["loss"].backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("gradient_clip", 1.0))
            if not torch.isfinite(grad):
                raise FloatingPointError("Nonfinite gradients")
            optimizer.step()
            with torch.no_grad():
                for target, value in zip(ema.parameters(), bare.parameters()):
                    target.lerp_(value, 1 - config.get("ema_decay", .999))
                for target, value in zip(ema.buffers(), bare.buffers()):
                    target.copy_(value)
            if step == start + 1 or step % config.get("log_every", 50) == 0 or step == steps:
                loss_names = ["loss", "state_loss", "action_loss"]
                if time_sparse:
                    loss_names += ["flow_loss", "kl_loss", "kl_coefficient",
                                   "prior_mean_unit_norm_loss", "prior_mean_norm"]
                if bare.config.action_smooth_weight > 0:
                    loss_names += ["flow_loss", "smooth_loss", "weighted_smooth_loss"]
                reduced = torch.stack([loss[name].detach().float() for name in loss_names])
                if world > 1:
                    torch.distributed.all_reduce(reduced)
                    reduced /= world
                if profile_counts is not None:
                    profile_totals = profile_counts.to(device).clone()
                    if world > 1:
                        torch.distributed.all_reduce(profile_totals)
                if rank == 0:
                    record = {"kind": "train", "step": step, **dict(zip(loss_names, reduced.tolist())), "grad_norm": float(grad), "learning_rate": lr, "seconds": time.monotonic() - started, "windows": len(dataset), "world_size": world, "batch_size_per_rank": batch_size, "sampled_windows": step * world * batch_size}
                    if profile_counts is not None:
                        record["condition_profiles"] = dict(
                            order=["dense", "intermediate", "sparse"],
                            requested=config["condition_profile_probabilities"],
                            sampled_windows=profile_totals.tolist(),
                        )
                    log_file.write(json.dumps(record) + "\n")
                    log_file.flush()
                    for name in loss_names + ["grad_norm", "learning_rate"]:
                        writer.add_scalar("train/" + name, record[name], step)
                    (output / "progress.json").write_text(json.dumps(record, indent=2) + "\n")
                    print(json.dumps(record), flush=True)
            if validation_every and (step % validation_every == 0 or step == steps):
                validate(step)
            if rank == 0 and (step % config.get("save_every", 5000) == 0 or step == steps):
                save_checkpoint(output / f"model_{step}.pt", model, optimizer, ema, step, config)
            if step >= steps:
                break
        if world > 1:
            torch.distributed.barrier()
        if rank == 0:
            (output / "COMPLETE.json").write_text(json.dumps({"status": "completed", "last_step": steps, "windows": len(dataset), "wall_seconds": time.monotonic() - started, "world_size": world, "dataset_fingerprint": getattr(dataset, "fingerprint", None), "validation_enabled": bool(validation_every), "best_validation_action_loss": best if validation_every else None, "validation_scope": "supervised/integrated held-out diagnostics; closed-loop physics acceptance required"}, indent=2) + "\n")
            if profile_counts is not None:
                (output / "condition_profile_samples.json").write_text(json.dumps(
                    dict(order=["dense", "intermediate", "sparse"],
                         requested=config["condition_profile_probabilities"],
                         sampled_windows=profile_totals.tolist(),
                         optimizer_updates_this_segment=steps - start), indent=2) + "\n")
    finally:
        if writer:
            writer.close()
        if log_file:
            log_file.close()
        if world > 1:
            torch.distributed.destroy_process_group()
