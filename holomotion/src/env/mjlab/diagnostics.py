# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Optional MJLab diagnostics and lightweight rollout safety checks."""

import hashlib
import json
from collections import deque
from collections.abc import Mapping
from pathlib import Path
import torch


def tensor_leaves(values):
    for value in values:
        if isinstance(value, torch.Tensor) or hasattr(value, '__torch_function__'):
            yield value
        elif isinstance(value, Mapping):
            yield from tensor_leaves(value.values())
        elif isinstance(value, (tuple, list)):
            yield from tensor_leaves(value)
        elif value is not None:
            raise TypeError('Finite diagnostics require tensor leaves')


def diagnostic_profile(value='production'):
    if value not in ('debug', 'production'):
        raise ValueError('Native diagnostic profile must be debug or production')
    return value


class StickyFiniteDiagnostics:
    def __init__(self, device):
        self.failed = torch.zeros((), dtype=torch.bool, device=device)
        # Bounded device masks, not live-state aliases. No per-step host read.
        self.recent_fields = deque(maxlen=128)
        self.sample_sequence = 0

    @torch.no_grad()
    def sample(self, values, *, phase='unspecified', physics_step=None):
        named = values.items() if isinstance(values, Mapping) else enumerate(values)
        flags, records = [], []
        for name, value in named:
            for leaf in tensor_leaves((value,)):
                finite = torch.isfinite(leaf)
                dimensions = tuple(range(1, leaf.ndim))
                row_bad = ~(finite.all(dim=dimensions) if dimensions else finite)
                row_bad = row_bad.reshape(-1)
                flags.append(row_bad.any())
                records.append((str(name), row_bad))
        if flags:
            self.failed.logical_or_(torch.stack(flags).any())
            self.recent_fields.append((self.sample_sequence, phase, physics_step, records))
            self.sample_sequence += 1

    @torch.no_grad()
    def failure_evidence(self):
        """Called only after the existing collective gate fails."""
        events = []
        for sequence, phase, physics_step, records in self.recent_fields:
            for name, mask in records:
                bad = mask.nonzero().flatten().cpu().tolist()
                if bad:
                    events.append(dict(sequence=sequence, phase=phase, physics_step=physics_step,
                        field=name, bad_environment_count=len(bad), environment_ids=bad[:32]))
            if events:
                break
        return dict(schema=1, earliest_retained_events=events, retained_samples=len(self.recent_fields),
            scope='First sampled policy-boundary fields, not first physical substep or exact cause',
            no_per_step_cpu_read=True, state_or_policy_changed=False)


def collective_safety_check(flags, *, distributed=None, message='Native rollout safety violation'):
    """One packed device result; every rank makes the same stop decision."""
    packed = torch.stack([flag.to(dtype=torch.int32) for flag in flags])
    if distributed is not None and distributed.is_initialized():
        distributed.all_reduce(packed, op=distributed.ReduceOp.MAX)
    if packed.any().item():
        raise FloatingPointError(message + ': ' + str(packed.cpu().tolist()))


class NativeCapacityDiagnostics:
    CONTACT_MATCH = 1 << 6

    def __init__(self, sim, *, contact_match_warning_only=False):
        if type(contact_match_warning_only) is not bool:
            raise TypeError('contact_match_warning_only must be bool')
        self.sim = sim
        self.contact_match_warning_only = contact_match_warning_only
        self._contact_match_warning_reported = False
        self._contact_match_warning_context = None
        data = sim.data
        self.sticky_overflow = torch.zeros_like(data.overflow)
        self.high_water = torch.zeros(3, dtype=torch.int64, device=data.overflow.device)
        self.actual = {name: int(getattr(sim.wp_data, name))
                       for name in ('nworld', 'naconmax', 'naccdmax', 'njmax')}
        self.numeric_limits = torch.tensor([self.actual['naconmax'], self.actual['naconmax'],
                                           self.actual['njmax']], device=data.overflow.device)
        self.sticky_numeric_overflow = torch.zeros(3, dtype=torch.bool, device=data.overflow.device)

    @torch.no_grad()
    def sample(self):
        data = self.sim.data
        self.sticky_overflow.bitwise_or_(data.overflow)
        values = torch.stack((data.nacon.max(), data.ncollision.max(), data.nefc.max())).to(torch.int64)
        self.high_water.copy_(torch.maximum(self.high_water, values))
        # Native pair insertion can increment ncollision then truncate without
        # setting overflow bits; numeric violations must survive later resets.
        self.sticky_numeric_overflow.logical_or_(values > self.numeric_limits)

    def hard_overflow_flags(self):
        # The warning-only option applies to sensor record truncation.
        # Contact/constraint pools and nonfinite physics remain fatal.
        return (self.sticky_overflow & ~self.CONTACT_MATCH
                if self.contact_match_warning_only else self.sticky_overflow)

    def raise_if_overflow(self):
        # Safety boundary readout, never a host read on each physics substep.
        if (self.hard_overflow_flags() != 0).any() | self.sticky_numeric_overflow.any():
            raise RuntimeError('Native collision/constraint/sensor capacity overflow: ' + str(self.snapshot()))

    def report_warnings(self):
        """Report sensor truncation independently of optional audit files."""
        if not self.contact_match_warning_only or self._contact_match_warning_reported:
            return
        warning_worlds = int(((self.sticky_overflow & self.CONTACT_MATCH) != 0).count_nonzero())
        if self.contact_match_warning_only and warning_worlds and not self._contact_match_warning_reported:
            import warnings
            ids = ((self.sticky_overflow & self.CONTACT_MATCH) != 0).nonzero().flatten()[:1]
            self._contact_match_warning_context = {
                'env_ids': ids.cpu().tolist(),
                'qpos': self.sim.data.qpos.index_select(0, ids).cpu().tolist(),
                'qvel': self.sim.data.qvel.index_select(0, ids).cpu().tolist(),
                'scope': 'first reporting boundary, not exact first overflow instant'}
            warnings.warn('CONTACT_MATCH record capacity exceeded; warning-only policy retains '
                          'native limit64 and may truncate extra contact sensor records for affected '
                          'frames. Net-force reward can be affected; physical/NaN guards remain fatal.',
                          RuntimeWarning, stacklevel=2)
            self._contact_match_warning_reported = True

    def snapshot(self):
        self.report_warnings()
        contacts, candidates, constraints = self.high_water.cpu().tolist()
        warning_worlds = int(((self.sticky_overflow & self.CONTACT_MATCH) != 0).count_nonzero())
        return {'actual_capacities': self.actual,
                'contact_sensor_maxmatch': int(self.sim.wp_model.opt.contact_sensor_maxmatch),
                'contact_match_policy': 'warning_only' if self.contact_match_warning_only else 'fatal',
                'contact_match_affected_worlds_lifetime': warning_worlds,
                'contact_match_first_report_context': self._contact_match_warning_context,
                'hard_overflow_worlds': int(self.hard_overflow_flags().count_nonzero()),
                'high_water_nacon_all_worlds': contacts,
                'high_water_ncollision_all_worlds': candidates,
                'high_water_nefc_per_world': constraints,
                'sticky_overflow_worlds': int(self.sticky_overflow.count_nonzero()),
                'sticky_overflow_bitmask_max': int(self.sticky_overflow.max()),
                'sticky_numeric_overflow': dict(zip(('nacon', 'ncollision', 'nefc'),
                                                   self.sticky_numeric_overflow.cpu().tolist())),
                'ccd_occupancy_scope': 'ncollision is broadphase candidates, not exact CCD occupancy; exact CCD instrumentation pending'}




def save_failure(output, rank, physics_step, before, after, actions, context, *, history=(), model_fields=None, native_model=None, state_writes=(), forced_env_ids=None, failure_cause=None):
    bad = torch.zeros(actions.shape[0], dtype=torch.bool, device=actions.device)
    for value in after.values():
        bad |= ~torch.isfinite(value).flatten(1).all(1)
    if forced_env_ids is not None:
        bad[forced_env_ids] = True
    all_ids = bad.nonzero().flatten()
    ids = all_ids[:16]
    payload = {'before': {k: v[ids].detach().cpu() for k, v in before.items()},
               'after': {k: v[ids].detach().cpu() for k, v in after.items()},
               'actions': actions[ids].detach().cpu(), 'env_ids': ids.cpu(),
               'context': context(ids)}
    payload['history'] = [{'physics_step': row['physics_step'],
        'state': {k: v[ids].detach().cpu() for k, v in row['state'].items()},
        'applied_ctrl': [value[ids].detach().cpu() for value in row['applied_ctrl']],
        **({'post_physics_root_link_state_w': row['post_physics_root_link_state_w'][ids].detach().cpu()}
           if 'post_physics_root_link_state_w' in row else {})}
        for row in history]
    payload['model_fields'] = {name: value[ids if value.shape[0] > 1 else torch.zeros_like(ids)].detach().cpu()
                               for name, value in (model_fields or {}).items()}
    for row, saved in zip(history, payload['history']):
        if 'reference_context' in row:
            ctx = row['reference_context']
            clips = ctx['clip_indices'][ids].detach().cpu().tolist()
            saved['reference_context'] = {
                'motion_keys': [ctx['cache_motion_keys'][index] for index in clips],
                'cache_swap_index': ctx['cache_swap_index'],
                **{name: ctx[name][ids].detach().cpu()
                   for name in ('clip_indices', 'frames', 'episode_steps', 'mode_indices')}}
    payload['state_writes'] = []
    for event in list(state_writes)[-64:]:
        selected = torch.isin(event['env_ids'], ids)
        payload['state_writes'].append({'kind': event['kind'], 'physics_step': event['physics_step'],
            'all_written_env_ids': event['env_ids'].detach().cpu(),
            'saved_env_ids': event['env_ids'][selected].detach().cpu(),
            'root_before': event['root_before'][selected].detach().cpu(),
            'root_after': event['root_after'][selected].detach().cpu()})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stem = f'rank_{rank:04d}_physics_{physics_step}'
    model_file = None
    if native_model is not None:
        import mujoco
        model_file = stem + '.mjb'
        mujoco.mj_saveModel(native_model, str(output / model_file))
    torch.save(payload, output / (stem + '.pt'))
    finite_velocity = payload['before']['qvel'][torch.isfinite(payload['before']['qvel'])]
    summary = {'rank': rank, 'physics_step': physics_step, 'bad_environment_count': len(all_ids),
               'saved_environment_ids': ids.cpu().tolist(), 'maximum_saved_environments': 16,
               'pre_state_all_finite': all(torch.isfinite(v).all().item() for v in payload['before'].values()),
               'pre_max_abs_finite_qvel': float(finite_velocity.abs().max()) if finite_velocity.numel() else None,
               'context': payload['context'], 'state_file': stem + '.pt',
               'model_file': model_file, 'history_policy_steps': len(history),
               'randomized_model_fields': sorted(payload['model_fields']),
               'state_write_events': len(payload['state_writes']),
               'behavior_changed': False, 'automatic_recovery_applied': False}
    if failure_cause is not None:
        summary['failure_cause'] = failure_cause
    (output / (stem + '.json')).write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return stem + '.json'


def collision_asset_summary(model, asset_path):
    """Startup-only CPU model metadata; no per-step host/device transfers."""
    import mujoco
    import numpy as np
    robot = []
    for i in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) or ''
        if body.startswith('robot/') and (model.geom_contype[i] or model.geom_conaffinity[i]):
            robot.append(i)
    counts = {kind: sum(int(model.geom_type[i]) == value for i in robot)
              for kind, value in [('sphere', int(mujoco.mjtGeom.mjGEOM_SPHERE)),
                                  ('capsule', int(mujoco.mjtGeom.mjGEOM_CAPSULE)),
                                  ('mesh', int(mujoco.mjtGeom.mjGEOM_MESH))]}
    path = Path(asset_path)
    return dict(status='recorded', asset_path=str(path),
        asset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        active_robot_geometries=len(robot), active_robot_geometry_types=counts,
        body_mass_sha256=hashlib.sha256(np.asarray(model.body_mass).tobytes()).hexdigest(),
        scope='Measured compiled model metadata; no physics equivalence claim')
