"""Explicit scratch Actor initialization for native Model-Based RL resource probes."""
from dataclasses import fields
import hashlib
import torch
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.models.policies.flow.factory import build_student


def actor_initialization_mode(spec):
    mode = spec.get('actor_initialization', 'checkpoint_ema')
    if mode not in ('checkpoint_ema', 'scratch'):
        raise ValueError('Actor initialization must be checkpoint_ema or scratch')
    if mode == 'scratch':
        for key in ('source_checkpoint', 'source_checkpoint_bytes', 'source_checkpoint_sha256',
                    'resume_checkpoint', 'continuation_checkpoint'):
            if spec.get(key) is not None:
                raise ValueError('Scratch Actor cannot reuse ' + key)
        if spec.get('required_initial_step', 0) != 0:
            raise ValueError('Scratch Actor initial step must be zero')
        if spec.get('attest_source_checkpoint_sha256', False):
            raise ValueError('Scratch Actor has no source checkpoint to attest')
    elif not spec.get('source_checkpoint'):
        raise ValueError('Checkpoint initialization requires source_checkpoint')
    return mode


def initialize_scratch_actor(recipe, spec, *, device, joint_names, link_names):
    if actor_initialization_mode(spec) != 'scratch':
        raise ValueError('Explicit scratch Actor initialization is required')
    student = recipe['student']
    allowed = {f.name for f in fields(TrajectoryContract)}
    values = {k:v for k,v in student.items() if k in allowed}
    values.update(joint_names=tuple(joint_names), link_names=tuple(link_names))
    contract = TrajectoryContract(**values).validate()
    # Actor construction is identical across ranks and does not consume the
    # caller's physics/collection RNG. No checkpoint is read here.
    seed = int(spec.get('seed', 20261101))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        actor = build_student(contract, student['model']).to(device)
    normalizers = {}
    for name, initial in [('target_mean',0.),('target_std',1.),('history_mean',0.),('history_std',1.)]:
        tensor = getattr(actor, name).detach().cpu().contiguous()
        if not torch.equal(tensor, torch.full_like(tensor, initial)):
            raise ValueError('Scratch Actor identity normalizer differs: ' + name)
        normalizers[name] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                                sha256=hashlib.sha256(tensor.numpy().tobytes()).hexdigest())
    receipt = dict(actor_initialization='scratch', source_checkpoint=None,
        parent_training_step=0, weight_source='scratch_random', normalizers_preserved=False,
        normalizers_source='new Actor constructor identity buffers; no BC statistics',
        normalizers=normalizers, optimizer='new SuperMimic Adam',
        actor_lr=float(spec.get('actor_lr',1e-5)), new_counter=0, seed=seed,
        parameters=sum(p.numel() for p in actor.parameters()),
        model=actor.configuration()['model'], contract=actor.configuration()['contract'],
        bc_executed=False, dagger_executed=False, pretrained_actor_loaded=False)
    return actor, receipt
