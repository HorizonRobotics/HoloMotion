"""Repeatability controls for a fixed software/device/shape contract."""

import os
import random
import hashlib
import struct
from contextlib import contextmanager

import numpy as np
import torch


def configure(options):
    """Configure before the first CUDA allocation or compiled update."""
    enabled = getattr(options, "deterministic", False)
    if enabled:
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace is None:
            if torch.cuda.is_initialized():
                raise RuntimeError(
                    "Deterministic cuBLAS must be configured before CUDA initialization"
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        elif workspace not in (":4096:8", ":16:8"):
            raise RuntimeError("Unsupported deterministic cuBLAS workspace")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Compiled random calls use the explicitly seeded Torch streams.
        from torch._inductor import config as inductor_config

        inductor_config.fallback_random = True
        # Inductor's pad_mm pass benchmarks aligned versus unaligned GEMMs,
        # even with deterministic algorithms enabled. Padding the reduction
        # dimension changes BF16 gradients. Pin the choice before compilation
        # so independent cold caches select the same numerical program.
        inductor_config.shape_padding = True
        inductor_config.force_shape_pad = True
    random.seed(options.seed)
    np.random.seed(options.seed % (2**32))
    torch.manual_seed(options.seed)
    return dict(
        enabled=enabled,
        guarantee_scope="Same software, GPU architecture, parallel shapes and recipe",
        budget_mode=getattr(options, "budget_mode", "wall"),
        seed=options.seed,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        compiler_controls=(
            dict(
                fallback_random=True,
                shape_padding=True,
                force_shape_pad=True,
            )
            if enabled
            else None
        ),
        training_randomization_preserved=True,
        exact_resume_supported=False,
    )


@contextmanager
def isolated_rng(device):
    """Evaluation and diagnostics cannot advance any training RNG stream."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = []
    selected = torch.device(device)
    if selected.type == "cuda":
        devices = [
            torch.cuda.current_device()
            if selected.index is None
            else selected.index
        ]
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def keep_training(options, schedule, wall_seconds):
    """Step budgets have no wall-time dependent numerical stopping point."""
    return (
        schedule.vector_steps < options.max_vector_steps
        and schedule.world_updates < options.max_updates
        and (
            getattr(options, "budget_mode", "wall") == "steps"
            or wall_seconds < options.max_hours * 3600
        )
    )


def iteration_due(step, interval):
    return interval > 0 and step > 0 and step % interval == 0


def numerical_digest(value):
    """Canonical bytes of numerical state, excluding object IDs and files."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(
                repr(
                    ("tensor", str(tensor.dtype), tuple(tensor.shape))
                ).encode()
            )
            digest.update(
                memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
            )
        elif isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            digest.update(
                repr(("numpy", array.dtype.str, array.shape)).encode()
            )
            digest.update(memoryview(array).cast("B"))
        elif isinstance(item, dict):
            digest.update(b"dict[")
            for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))):
                visit(key)
                visit(item[key])
            digest.update(b"]")
        elif isinstance(item, (list, tuple)):
            digest.update(repr((type(item).__name__, len(item))).encode())
            for child in item:
                visit(child)
        elif isinstance(item, float):
            digest.update(b"float" + struct.pack("!d", item))
        elif isinstance(item, (str, int, bool, type(None))):
            digest.update(repr((type(item).__name__, item)).encode())
        else:
            raise TypeError(f"Unfingerprinted numerical state: {type(item)}")

    visit(value)
    return digest.hexdigest()


def capture_repeatability_state(env, policy, history):
    """Hash live rollout state once at a checkpoint, outside the hot path."""
    import warp as wp

    if hasattr(env, "worlds"):
        domains = {w.domain: capture_repeatability_state(w, policy, history) for w in env.worlds}
        return {key: numerical_digest({name: state[key] for name, state in domains.items()})
                for key in next(iter(domains.values()))}
    physical = {
        name: wp.to_torch(getattr(env.data, name))
        for name in (
            "qpos",
            "qvel",
            "qacc",
            "qacc_warmstart",
            "ctrl",
            "time",
            "act",
        )
    }
    if getattr(env, "unitree", None) is not None:
        physical["position_target"] = env.position_target
    environment = {
        name: getattr(env, name)
        for name in (
            "xi",
            "f",
            "ep_step",
            "a_prev",
            "start_bin",
            "ep_disc_ret",
            "ep_ret",
            "bin_G",
            "bin_w_avg",
        )
    }
    sampler = getattr(env, "reset_sampler", None)
    if sampler is not None:
        environment["official_return_sampler"] = sampler.state_dict()
    return {
        name: numerical_digest(value)
        for name, value in dict(
            physics=physical,
            sampling=environment,
            observation_history=history,
            policy_rollout=getattr(policy, "_rollout", None),
        ).items()
    }
