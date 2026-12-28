"""Versioned learning-state recovery at physical episode boundaries."""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

# These affect execution placement, reporting or stopping, rather than updates.
RESUME_OVERRIDES = {
    "resume",
    "output",
    "device",
    "max_hours",
    "max_vector_steps",
    "max_updates",
    "checkpoint_minutes",
    "policy_snapshot_minutes",
    "policy_snapshot_active_minutes",
    "evaluate_minutes",
    "log_steps",
    "skip_evaluation",
    "policy_eval_ema_paired",
    "checkpoint_steps",
    "evaluate_steps",
    "warmstart_models",
}
FORMAT = "supermimic_episode_boundary_v1"

MIGRATION_FILES = {
    "holomotion/scripts/training/holomotion_1_5_runner.py",
    "holomotion/src/algo/supermimic/runtime/checkpoint.py",
    "holomotion/src/algo/supermimic/config.py",
    "holomotion/src/algo/supermimic/models/frozen_moe.py",
    "holomotion/src/algo/supermimic/learner/learner.py",
    "holomotion/src/algo/supermimic/learner/policy_ema.py",
    "holomotion/src/algo/supermimic/training.py",
    "holomotion/src/models/layers/attention.py",
    "holomotion/src/models/layers/moe_layers.py",
    "holomotion/src/models/policies/ppo/moe.py",
}


def compatible_protected_sources(previous, current):
    """Allow only the reviewed v1 protection transition from pinned sources."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    contract = json.loads(
        Path(__file__).with_name("physical_sanity_resume_v1.json").read_text()
    )
    added = set(contract["added_files"])
    changed = contract["allowed_parent_changed_file_sha256"]
    if set(current) - set(previous) != added or set(previous) - set(current):
        return False
    for name, digest in previous.items():
        if name in changed:
            if digest not in changed[name]:
                return False
        elif current[name] != digest:
            return False
    return True


def compatible_host_layout_sources(previous, current):
    """Allow only the reviewed allocation-only reference storage transition.

    Trust this validator through the current pinned code release.
    Keep every other source exact, including reset, learner and physics.
    """
    compact = "holomotion/src/env/reference_tracking/compact_motion.py"
    validator = "holomotion/src/algo/supermimic/runtime/checkpoint.py"
    separate = (
        "7f0edceb4c5b473b9305cba603ff626b6fc50c99cf5a0ea6c6de6e3488095957"
    )
    packed = "22a05a5d16f3bd8975b77938a3cc354cebe7c04f06f5b4517af9afa95afe63f6"
    old_validator = (
        "35fd5da6b7110391ed1a7b82957766254d4a0b8a70a1f007791ce9c9be80bbb5"
    )
    this_validator = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if previous.keys() != current.keys():
        return False
    if not (
        previous.get(compact) in {separate, packed}
        and current.get(compact) == packed
        and previous.get(validator) == old_validator
        and current.get(validator) == this_validator
    ):
        return False
    return all(
        previous[name] == digest
        for name, digest in current.items()
        if name not in {compact, validator}
    )


FINETUNE_SOURCE_FILES = {
    "holomotion/scripts/training/holomotion_1_5_runner.py",
    "holomotion/scripts/training/holomotion_1_5_recipe.py",
    "holomotion/src/algo/supermimic/config.py",
    "holomotion/src/algo/supermimic/training.py",
    "holomotion/src/algo/supermimic/runtime/checkpoint.py",
}


def optimizer_learning_rates(state, prefix=""):
    """Read every Adam/Muon/native optimizer group without changing state."""
    rates = {}
    if "param_groups" in state:
        rates[prefix] = [float(group["lr"]) for group in state["param_groups"]]
    for name, value in state.items():
        if isinstance(value, dict) and name != "state":
            child = optimizer_learning_rates(value, prefix + ("/" if prefix else "") + name)
            rates.update(child)
    return rates


def continuing_finetune(bundle, specification):
    """An FT child resumes its own recipe without reapplying its parent's plan."""
    saved = bundle["specification"]
    before, after = saved["arguments"], specification["arguments"]
    previous = before.get("resume_finetune_manifest")
    requested = after.get("resume_finetune_manifest")
    if previous is None or requested not in (None, previous):
        return False
    record = saved.get("finetune_resume")
    if (
        not isinstance(record, dict)
        or record.get("format") != "supermimic_finetune_resume_v1"
        or record.get("target", {}).get("optimization_schedule") != before.get("optimization_schedule")
        or record.get("target", {}).get("lr") != before.get("lr")
    ):
        raise ValueError("FT checkpoint lacks its validated transition record")
    return True


def validate_finetune_manifest(bundle, specification):
    """Opt-in reviewed LR/target transition; keep ordinary resume strict."""
    after = specification["arguments"]
    manifest_path = after.get("resume_finetune_manifest")
    if manifest_path is None or continuing_finetune(bundle, specification):
        return None
    path = Path(manifest_path)
    raw = path.read_bytes()
    contract = json.loads(raw)
    if contract.get("format") != "supermimic_finetune_resume_v1":
        raise ValueError("Unsupported fine-tune resume manifest")
    parent, target = contract["parent_checkpoint"], contract["target"]
    keys = ("vector_steps", "world_updates", "actor_updates")
    if parent["clock"] != {key: bundle["schedule"][key] for key in keys}:
        raise ValueError("Fine-tune parent clock differs")
    if (
        type(target["max_vector_steps"]) is not int
        or target["max_vector_steps"] <= bundle["schedule"]["vector_steps"]
        or after["max_vector_steps"] != target["max_vector_steps"]
        or target["optimization_schedule"] != "constant"
        or after["optimization_schedule"] != "constant"
        or type(target["lr"]) not in (int, float)
        or not math.isfinite(target["lr"])
        or target["lr"] <= 0
        or after["lr"] != target["lr"]
    ):
        raise ValueError("Fine-tune target/LR differs from the reviewed manifest")
    previous = bundle["specification"]["source_sha256"]
    current = specification["source_sha256"]
    transition = contract["source_transition"]
    if transition["previous"] != previous or transition["current"] != current:
        raise ValueError("Fine-tune source fingerprints differ")
    changed = {name for name in previous.keys() | current.keys()
               if previous.get(name) != current.get(name)}
    reviews = transition["reviewed_changes"]
    if previous.keys() != current.keys() or set(reviews) != changed or not changed <= FINETUNE_SOURCE_FILES:
        raise ValueError("Unreviewed fine-tune source transition")
    for name in changed:
        row = reviews[name]
        if row["before"] != previous[name] or row["after"] != current[name] or not row.get("reason"):
            raise ValueError("Fine-tune source review differs")
    expected_groups = contract["parent_optimizer_learning_rates"]
    if set(expected_groups) != {"opt_wm", "opt_pi", "opt_v"}:
        raise ValueError("Fine-tune optimizer LR inventory incomplete")
    for name in ("opt_wm", "opt_pi", "opt_v"):
        actual = optimizer_learning_rates(bundle[name])
        if not actual or not all(actual.values()) or actual != expected_groups[name] or not all(
            math.isfinite(value) and value > 0 for values in actual.values() for value in values
        ):
            raise ValueError("Fine-tune parent optimizer LR differs")
    # Production checkpoint identity belongs to the submitted manifest, not code.
    digest = hashlib.sha256()
    with Path(after["resume"]).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != parent["sha256"]:
        raise ValueError("Fine-tune parent checkpoint SHA differs")
    return dict(
        format=contract["format"],
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        parent_checkpoint=parent,
        target=target,
        reviewed_source_changes=reviews,
        parent_optimizer_learning_rates=expected_groups,
        semantics="Restore complete learning state; reset physical episodes under the existing native resume contract",
    )


def validate_checkpoint(bundle, specification):
    """Reject inference bundles and incompatible data, sources or recipes."""
    if bundle.get("format") != FORMAT:
        raise ValueError(
            "Checkpoint lacks complete episode-boundary learning state"
        )
    saved = bundle["specification"]
    before, after = saved["arguments"], specification["arguments"]
    if before.get("reference_storage") == "async":
        from holomotion.src.algo.supermimic.reference.async_checkpoint import validate_learning_closure

        validate_learning_closure(bundle)
    migrating = bool(after.get("frozen_moe")) and not before.get(
        "frozen_moe", False
    )
    shared_continuation = (
        bool(after.get("continue_shared"))
        and not before.get("continue_shared", False)
    ) or bool(after.get("warmstart_models"))
    if (migrating or shared_continuation) and (
        before.get("actor_fine_experts") != 0 or before.get("actor_top_k") != 0
    ):
        raise ValueError("Migration source must be a shared-only actor")
    protected_transition = bool(
        after.get("physics_sanity_v1")
    ) and not before.get("physics_sanity_v1", False)
    if before.get("physics_sanity_v1", False) and not after.get(
        "physics_sanity_v1", False
    ):
        raise ValueError(
            "Protected learning state cannot revert to unprotected sampling"
        )
    continued_finetune = continuing_finetune(bundle, specification)
    finetune = validate_finetune_manifest(bundle, specification)
    if continued_finetune:
        specification["finetune_resume"] = dict(saved["finetune_resume"])
    if finetune is not None and (migrating or shared_continuation or protected_transition):
        raise ValueError("Fine-tune cannot combine with another resume migration")
    keys = (before.keys() | after.keys()) - RESUME_OVERRIDES
    if after.get("resume_finetune_manifest") is None or continued_finetune:
        keys -= {"resume_finetune_manifest"}
    if finetune is not None:
        keys -= {"resume_finetune_manifest", "lr", "optimization_schedule"}
    if (
        protected_transition
        or not before.get("physics_sanity_v1")
        and not after.get("physics_sanity_v1")
    ):
        keys -= {"physics_sanity_v1"}
    reference_relocated = (
        not migrating
        and not shared_continuation
        and before.get("reference_compact") is True
        and after.get("reference_compact") is True
        and before.get("reference_residency") == "host"
        and after.get("reference_residency") == "gpu"
        and (
            saved["source_sha256"] == specification["source_sha256"]
            or compatible_host_layout_sources(
                saved["source_sha256"], specification["source_sha256"]
            )
        )
    )
    if reference_relocated:
        keys -= {"reference_residency"}
    if not before.get("policy_eval_ema") and not after.get("policy_eval_ema"):
        keys -= {"policy_eval_ema", "policy_eval_ema_decay"}
    if migrating:
        keys -= {
            "frozen_moe",
            "continue_shared",
            "train_shared_moe",
            "actor_fine_experts",
            "actor_top_k",
        }
    elif shared_continuation:
        keys -= {"frozen_moe", "continue_shared"}
    changed = sorted(key for key in keys if before.get(key) != after.get(key))
    if changed:
        raise ValueError(f"Resume recipe changed: {changed}")
    for field in (
        "source_sha256",
        "input_sha256",
        "generated_model_sha256",
        "schedule",
        "parameters",
        "actor_observation_dim",
        "goal_dim",
        "physics",
    ):
        previous, current = saved[field], specification[field]
        if field == "source_sha256" and finetune is not None:
            specification["finetune_resume"] = finetune
            continue
        if (migrating or shared_continuation) and field == "source_sha256":
            previous = {
                k: v for k, v in previous.items() if k not in MIGRATION_FILES
            }
            current = {
                k: v for k, v in current.items() if k not in MIGRATION_FILES
            }
        if migrating and field == "parameters":
            previous = {k: v for k, v in previous.items() if k != "actor"}
            current = {k: v for k, v in current.items() if k != "actor"}
        if field == "source_sha256" and protected_transition:
            if (
                migrating
                or shared_continuation
                or not compatible_protected_sources(previous, current)
            ):
                raise ValueError(
                    "Unreviewed protected-resume source transition"
                )
            specification["protected_recipe_resume"] = dict(
                repair_class="physics_sample_guard_v1",
                previous_source_sha256=previous,
                current_source_sha256=current,
                compatible_allocation_only=False,
                semantics="New protected recipe; retained replay is audited and quarantined, finite learned statistics preserved explicitly",
            )
            continue
        if (
            field == "source_sha256"
            and not migrating
            and not shared_continuation
            and compatible_host_layout_sources(previous, current)
        ):
            specification["reference_memory_layout_resume"] = dict(
                compatible_allocation_only=True,
                previous_source_sha256=previous,
                current_source_sha256=current,
                semantics="Same reference tensors and learning state",
            )
            continue
        if previous != current:
            raise ValueError(f"Resume contract changed: {field}")
    for field in ("torch", "mujoco", "warp", "mujoco_warp", "torch_cuda"):
        if saved["runtime"][field] != specification["runtime"][field]:
            raise ValueError(f"Resume runtime changed: {field}")
    if reference_relocated:
        specification["reference_residency_resume"] = dict(
            before="host",
            after="gpu",
            allocation_only=True,
            semantics="Identical float32 references, clips, indices and RNG; "
            "existing compact GPU loader, no resampling or precision change",
        )
    return migrating


def capture_learning_state(
    learner, buffer, schedule, env, *, reference_supply=None
):
    """Keep CPU replay; leave simulator internals outside this contract."""
    bundle = dict(
        format=FORMAT,
        exact_training_resume=False,
        resume_semantics=(
            "Restore learning state; reset all physical episodes "
            "and observation histories"
        ),
        **{
            name: getattr(learner, name).state_dict()
            for name in ("wm", "pi", "critic", "opt_wm", "opt_pi", "opt_v")
        },
        schedule=schedule.state_dict(),
        replay=buffer.state_dict(),
        curriculum={
            name: getattr(env, name).to("cpu", copy=True)
            for name in ("bin_G", "bin_w_avg")
        },
        torch_rng=torch.random.get_rng_state(),
        cuda_rng=(
            torch.cuda.get_rng_state(learner.dev)
            if torch.device(learner.dev).type == "cuda"
            else None
        ),
        python_rng=random.getstate(),
        # Primitive keys preserve the RNG state across NumPy1/2 pickle modules.
        numpy_rng=portable_numpy_rng_state(),
    )

    sampler = getattr(env, "reset_sampler", None)
    if sampler is not None:
        bundle["return_sampler"] = sampler.state_dict()

    if reference_supply is not None:
        from holomotion.src.algo.supermimic.reference.async_checkpoint import capture_reference_state

        if (
            reference_supply.replay is not buffer
            or reference_supply.sampler is not sampler
        ):
            raise ValueError(
                "Async checkpoint must capture the actual learner supply"
            )
        bundle["async_reference_resume"] = capture_reference_state(
            reference_supply,
            execution_leases=getattr(learner, "_execution_leases", ()),
        )
        bundle["resume_semantics"] = dict(
            bundle["async_reference_resume"]["semantics"]
        )
    policy_ema = getattr(learner, "policy_ema", None)
    if policy_ema is not None:
        bundle["pi_ema"] = policy_ema.state_dict(learner.pi)
    return bundle


def portable_numpy_rng_state():
    """Avoid NumPy2's private pickle module in otherwise native checkpoints."""
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return name, keys.tolist(), position, has_gauss, cached_gaussian


def load_model_weights(bundle, learner):
    """Load model parameters and buffers; preserve optimizer and replay."""
    for name in ("pi", "wm", "critic"):
        getattr(learner, name).load_state_dict(bundle[name], strict=True)
    policy_ema = getattr(learner, "policy_ema", None)
    if policy_ema is not None:
        policy_ema.load_state_dict(bundle["pi"])


def restore_learning_state(
    bundle,
    learner,
    buffer,
    schedule,
    env,
    *,
    migrate_shared=False,
    reference_supply=None,
):
    """Restore RNG after initialization, then draw fresh physical resets."""
    if (
        bundle.get("specification", {})
        .get("arguments", {})
        .get("reference_storage")
        == "async"
    ):
        from holomotion.src.algo.supermimic.reference.async_checkpoint import FORMAT as ASYNC_FORMAT, validate_learning_closure

        state = validate_learning_closure(bundle)
        restored = getattr(reference_supply, "_async_checkpoint_restored", {})
        if (
            restored.get("format") != ASYNC_FORMAT
            or restored.get("source_metadata_identity")
            != state["source"]["metadata_identity"]
            or restored.get("committed_source_pages")
            != state["source_cursor"]["committed"]
            or reference_supply.replay is not buffer
            or reference_supply.sampler
            is not getattr(env, "reset_sampler", None)
        ):
            raise ValueError(
                "Async supply must restore resident aliases before learning state"
            )
    target_cuda = torch.device(learner.dev).type == "cuda"
    if (bundle.get("cuda_rng") is not None) != target_cuda:
        raise ValueError(
            "Learning-state resume cannot change CPU/CUDA RNG domains"
        )
    policy_ema = getattr(learner, "policy_ema", None)
    if policy_ema is not None and "pi_ema" not in bundle:
        raise ValueError("Checkpoint lacks policy evaluation EMA state")
    sampler = getattr(env, "reset_sampler", None)
    if (sampler is None) != ("return_sampler" not in bundle):
        raise ValueError("Checkpoint return sampler mode changed")
    if sampler is not None:
        sampler.load_state_dict(bundle["return_sampler"])
        sampler.mark_physical_restart()
    # Validate schedule/replay before mutating model weights.
    schedule.load_state_dict(bundle["schedule"])
    buffer.load_state_dict(bundle["replay"])
    for name in ("bin_G", "bin_w_avg"):
        source, target = bundle["curriculum"][name], getattr(env, name)
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError("Curriculum shape or dtype changed")
        if not torch.isfinite(source).all():
            raise ValueError("Nonfinite curriculum")
        target.copy_(source)
    for name in ("wm", "critic"):
        getattr(learner, name).load_state_dict(bundle[name], strict=True)
    if migrate_shared:
        from holomotion.src.algo.supermimic.models.frozen_moe import migrate_shared_actor

        migrate_shared_actor(learner.pi, bundle["pi"])
    else:
        learner.pi.load_state_dict(bundle["pi"], strict=True)
    if policy_ema is not None:
        state = learner.pi.state_dict() if migrate_shared else bundle["pi_ema"]
        policy_ema.load_state_dict(state)
    if migrate_shared and getattr(learner.args, "train_shared_moe", False):
        restore_shared_actor_adam(bundle, learner)
    for name in (
        ("opt_wm", "opt_v")
        if migrate_shared
        else ("opt_wm", "opt_pi", "opt_v")
    ):
        getattr(learner, name).load_state_dict(bundle[name])
    torch.random.set_rng_state(bundle["torch_rng"])
    if target_cuda:
        torch.cuda.set_rng_state(bundle["cuda_rng"], learner.dev)
    random.setstate(bundle["python_rng"])
    np.random.set_state(bundle["numpy_rng"])
    buffer.mark_episode_boundary()
    env.reset(torch.arange(env.N, device=learner.dev))


def restore_shared_actor_adam(bundle, learner):
    """Map shared-only Adam state by original and migrated parameter names."""
    from holomotion.src.algo.supermimic.models.transformer import SharedTransformerPolicy

    args = learner.args
    # Original module enumeration defines serialized optimizer indices.
    with torch.random.fork_rng(devices=[]):
        original = SharedTransformerPolicy(
            learner.mdp.obs_dim,
            73 * args.goal_frames,
            hist=args.hist,
            kv_reuse=args.kv_reuse,
            options=dict(num_fine_experts=0, top_k=0),
            input_representation=args.actor_input,
        )
    old_names = [name for name, _ in original.named_parameters()]
    old_state = bundle["opt_pi"]
    new_state = learner.opt_pi.state_dict()
    if (
        len(old_state["param_groups"]) != 1
        or len(new_state["param_groups"]) != 1
    ):
        raise ValueError("Expected single Adam parameter group")
    old_group = old_state["param_groups"][0]
    new_group = new_state["param_groups"][0]
    if len(old_names) != len(old_group["params"]):
        raise ValueError(
            "Original actor optimizer does not match parameter ordering"
        )
    new_named = list(learner.pi.named_parameters())
    if len(new_named) != len(new_group["params"]):
        raise ValueError(
            "Target optimizer does not contain every actor parameter"
        )
    new_ids = {
        name: ident for (name, _), ident in zip(new_named, new_group["params"])
    }
    new_params = dict(new_named)
    mapped = {}
    for name, ident in zip(old_names, old_group["params"]):
        target = name.replace(".mlp.", ".shared_experts.")
        if target not in new_ids or ident not in old_state["state"]:
            raise ValueError(f"Missing old Adam state for {name}")
        entry = old_state["state"][ident]
        for moment in ("exp_avg", "exp_avg_sq"):
            if entry[moment].shape != new_params[target].shape:
                raise ValueError(f"Adam shape mismatch for {name}")
        mapped[new_ids[target]] = entry
    if len(mapped) != len(old_names):
        raise ValueError("Adam mapping is not one-to-one")
    target_group = dict(old_group, params=new_group["params"])
    learner.opt_pi.load_state_dict(
        {"state": mapped, "param_groups": [target_group]}
    )
