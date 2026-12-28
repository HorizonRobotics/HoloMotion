"""MBRL checkpoint identity, persistence and learning-state restoration."""
from dataclasses import asdict
import hashlib
from pathlib import Path

import torch

from holomotion.src.algo.mbrl.optimizers import validate_resume_schedule


def source_checkpoint_digest(path, *, expected=None, attest=False):
    """Optional streaming identity attestation; production calls follow CUDA guard."""
    if type(attest) is not bool:
        raise ValueError('attest_source_checkpoint_sha256 must be boolean')
    if not expected and not attest:
        return None
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected and actual != str(expected):
        raise ValueError('Source checkpoint SHA256 differs from pinned metadata')
    return actual

def save_actor(path, actor, trainer, world_model, wm_optimizer, source, counter, spec, receipt, *, actor_ema=None, failure_guidance=None, low_return_sampler=None):
    state = actor.state_dict()
    payload = {**actor.configuration(), "state_dict": state, "ema_state_dict": state if actor_ema is None else actor_ema.model.state_dict(),
        "optimizer": trainer.actor_optimizer.state_dict(), "step": int(counter),
        "source_checkpoint": source, "parent_training_step": int(spec.get("required_initial_step", 0 if spec.get("actor_initialization") == "scratch" else 100000)),
        "weight_source": ("new SuperMimic online actor; scratch initialized" if spec.get("actor_initialization") == "scratch"
            else "new SuperMimic online actor; source initialized from BC EMA"),
        "new_algorithm_optimizer": True, "training_config": spec,
        "supermimic": trainer.state_dict(), "world_model": world_model.state_dict(),
        "world_model_config": asdict(world_model.config), "world_model_optimizer": wm_optimizer.state_dict(),
        "fixed_physics": receipt,
        "runtime_execution": dict({key: getattr(trainer.config, key) for key in
            ('batched_rollout_values', 'batch_tracking_computations', 'critic_feature_chunk_steps', 'defer_critic_features', 'reuse_rollout_fk', 'compile_rollout_fk', 'depth_rollout_fk')},
            defer_rollout_tensor_checks=getattr(trainer,'defer_rollout_tensor_checks',False))}
    if actor_ema is not None:
        payload["actor_ema"] = actor_ema.metadata()
        payload["inference_weight_source"] = "ema_state_dict"
    if failure_guidance is not None:
        payload['failure_guidance'] = failure_guidance.state_dict()
    if low_return_sampler is not None:
        payload['low_return_sampling'] = low_return_sampler.state_dict()
    schedule = getattr(trainer, "learning_rate_schedule", None)
    if schedule is not None:
        payload["learning_rate_schedule"] = schedule.state_dict(int(counter))
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)

def restore_learning_state(payload, actor, trainer, world_model, wm_optimizer, *, source, spec, receipt):
    """Restore learning state; physics, replay and RNG explicitly start anew.

    This is a segment boundary, not an exact simulator/replay continuation.
    Preserve learning state and frozen WM normalizers. Legacy fixed-BC policy
    weights and additional imitation penalties are discarded only by explicit migration.
    """
    required = {'state_dict', 'supermimic', 'world_model', 'world_model_config',
                'world_model_optimizer', 'source_checkpoint', 'fixed_physics', 'step'}
    if required - payload.keys():
        raise ValueError('Incomplete native learning-state checkpoint')
    if payload['source_checkpoint'] != source:
        raise ValueError('Continuation initialization source differs from the pinned source')
    step = payload['step']
    if type(step) is not int or step < 1 or step != int(payload['supermimic']['updates']):
        raise ValueError('Continuation Actor/trainer counters disagree')
    if step != spec.get('required_resume_step'):
        raise ValueError('Continuation checkpoint step differs from pinned input')
    validate_resume_schedule(spec, payload.get('learning_rate_schedule'), step)
    saved_wm_config = dict(payload['world_model_config'])
    saved_wm_config.setdefault('reference_semantics', False)
    saved_wm_config.setdefault('prediction_mode', 'state_residual')
    saved_wm_config.setdefault('simulation_decimation', 1)
    if 'contact_prediction_enabled' not in saved_wm_config:
        legacy_contact = bool(saved_wm_config.get('contact_body_names'))
        if legacy_contact and spec.get('contact_prediction_enabled') is not True:
            raise ValueError('Legacy contact checkpoint requires explicit contact_prediction_enabled=True')
        saved_wm_config['contact_prediction_enabled'] = legacy_contact
    if saved_wm_config != asdict(world_model.config):
        raise ValueError('Continuation world-model architecture differs')
    for key in ('config_sha256', 'model_physics_sha256', 'policy_dt', 'action_clip'):
        if key not in receipt or payload['fixed_physics'].get(key) != receipt[key]:
            raise ValueError('Continuation fixed physics differs: ' + key)
    old_spec = payload.get('training_config', {})
    for key in ('wm_lr', 'wm_weight_decay', 'wm_horizon', 'wm_cycle_updates',
                'update_to_data_ratio', 'action_noise_std', 'actor_anchor_sampling',
                'reward_alignment', 'native_task_state_readback'):
        if old_spec.get(key) != spec.get(key):
            raise ValueError('Continuation learning/collection setting differs: ' + key)
    verify_batching = spec.get('verify_actor_batching', False)
    if type(verify_batching) is not bool:
        raise ValueError('verify_actor_batching must be boolean')
    if verify_batching:
        source_batch = old_spec.get('actor_batch_size')
        source_accum = payload['supermimic']['config'].get('actor_accumulation_steps', 1)
        if source_batch != spec.get('reference_actor_microbatch_size'):
            raise ValueError('Reference microbatch differs from checkpoint training config')
        if source_batch * source_accum != int(spec['actor_batch_size']) * trainer.config.actor_accumulation_steps:
            raise ValueError('Microbatch change must preserve effective batch per rank')
    actor.load_state_dict(payload['state_dict'], strict=True)
    world_model.load_state_dict(payload['world_model'], strict=True)
    wm_optimizer.load_state_dict(payload['world_model_optimizer'])
    trainer.load_state_dict(payload['supermimic'],
        runtime_overrides=('validation_every', 'batch_tracking_computations', 'critic_feature_chunk_steps', 'defer_critic_features', 'batched_rollout_values', 'reuse_rollout_fk', 'compile_rollout_fk', 'depth_rollout_fk') + (('actor_accumulation_steps',) if verify_batching else ()),
        remove_bc_policy_regularizers=spec.get('remove_bc_policy_regularizers', False))
    return dict(schema='native_learning_state_continuation_v1', resumed_actor_updates=step,
        actor=True, critic=True, target_critic=True, original_bc_anchor=False,
        bc_policy_regularizers_removed=True, bc_regularizer_migration=trainer.bc_regularizer_migration,
        actor_optimizer=True, critic_optimizer=True, world_model=True, world_model_optimizer=True,
        world_model_normalizers=('preserved cumulative statistics; update only from new collection'
            if world_model.config.reference_semantics else 'preserved; no refit'), physics='new instance', replay='new empty replay',
        random_state='new rank-local seed', exact_simulator_continuation=False)

def checkpoint_due(cycle, cycles, *, every=1):
    if any(type(value) is not int or value < 1 for value in (cycle, cycles, every)) or cycle > cycles:
        raise ValueError('Invalid checkpoint cycle or interval')
    return cycle == 1 or cycle == cycles or cycle % every == 0
