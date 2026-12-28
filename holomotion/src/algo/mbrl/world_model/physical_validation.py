"""Optional real-replay diagnostics in physical units; no training or gate changes."""
from __future__ import annotations

from dataclasses import fields, replace
import math

import torch

from holomotion.src.core.math.quaternion_wxyz import quat_conjugate
from holomotion.src.core.math.quaternion_wxyz import quat_multiply
from holomotion.src.core.math.quaternion_wxyz import unit_quaternion


class WorldModelPhysicalValidation:
    """Accumulate existing validation batches, preserving their masks and RNG.

    True actions drive an autoregressive model rollout. Errors include each real
    terminal transition, but never targets after a reset. Rewards use the same
    action, previous action, mask and reference frame on both sides. This checks
    reward values, not the correctness of their derivatives.
    """

    def __init__(self, model, tracking=None):
        self.model, self.tracking = model, tracking
        self.sums = {}
        self.reward_skipped = None
        self.term_weights = {}

    def _add(self, group, name, error):
        value = error.detach().double().reshape(-1)
        stats = torch.stack((value.sum(), value.abs().sum(), value.square().sum(),
                             value.new_tensor(value.numel())))
        key = (group, name)
        self.sums[key] = self.sums.get(key, torch.zeros_like(stats)) + stats

    @staticmethod
    def _reference_subset(reference, ids):
        return replace(reference, **{field.name: getattr(reference, field.name)[ids]
            for field in fields(reference) if isinstance(getattr(reference, field.name), torch.Tensor)})

    def _contact_approximation_active(self):
        return (self.tracking is not None
            and getattr(self.tracking, 'imagined_contact_mode', 'legacy_predict') == 'legacy_predict'
            and float(self.tracking.reward_specs.get('undesired_contacts', {}).get('weight', 0)) != 0)

    def _reward_availability(self, batch, horizon):
        if self.tracking is None:
            return 'tracking_not_provided'
        if 'reference' not in batch:
            return 'reference_not_recorded'
        if batch['reference'].root_pos.shape[1] <= horizon:
            return 'reference_horizon_insufficient'
        if self._contact_approximation_active():
            if self.model.contact_head is None or 'contact_labels' not in batch:
                return 'contact_supervision_unavailable'
            if tuple(self.model.config.contact_body_names) != tuple(self.tracking.contact_body_names):
                return 'contact_body_mapping_mismatch'
        try:
            self.tracking.assert_core_coverage(batch['reference'], require_native_core=False)
        except ValueError as error:
            return 'reference_incompatible: ' + str(error)
        return None

    @torch.no_grad()
    def add(self, batch):
        current, memory = batch['states'][:, 0], batch['initial_history']
        horizon = batch['actions'].shape[1]
        alive = torch.ones(current.shape[0], device=current.device, dtype=torch.bool)
        unavailable = self._reward_availability(batch, horizon)
        self.reward_skipped = unavailable
        physical_names = ('root_position_x_m', 'root_position_y_m', 'root_position_z_m',
            'root_position_norm_m', 'root_orientation_angle_deg', 'joint_position_rad',
            'joint_velocity_rad_s', 'root_linear_velocity_norm_m_s', 'root_angular_velocity_norm_rad_s')
        # Fixed keys on all ranks, including horizons with no surviving endpoint.
        keys = [(group, name) for group in ('trajectory', 'final_step') for name in physical_names]
        if unavailable is None:
            for name, spec in self.tracking.reward_specs.items():
                if name.startswith('_') or name == 'undesired_contacts' or float(spec.get('weight', 0)) == 0:
                    continue
                self.term_weights[name] = float(spec['weight']) * self.tracking.policy_dt
                keys += [('exact_reward_terms_raw', name), ('exact_reward_terms_weighted_dt', name),
                         ('reward_means', 'real/' + name), ('reward_means', 'predicted/' + name)]
            keys += [('reward_totals', name) for name in ('exact_terms_difference', 'real_exact_terms', 'predicted_exact_terms')]
            if self._contact_approximation_active():
                keys += [('contact', name) for name in ('predicted_expected_count', 'real_hard_count', 'expected_minus_hard_count', 'expected_minus_hard_weighted_dt')]
                keys += [('reward_totals', 'expected_contact_vs_real_hard_total_difference')]
        for key in keys:
            self.sums.setdefault(key, current.new_zeros(4, dtype=torch.float64))
        for step in range(horizon):
            active = alive & batch['valid'][:, step].bool()
            ids = active.nonzero().flatten()
            if ids.numel():
                contexts = batch.get('contexts')
                context = None if contexts is None else contexts[ids, step]
                actions, previous = batch['actions'][ids, step], memory[ids, -1]
                predicted = self.model(current[ids], actions, memory[ids], context)
                actual = batch['states'][ids, step + 1]
                relative = quat_multiply(quat_conjugate(unit_quaternion(actual[:, 3:7])),
                                         unit_quaternion(predicted[:, 3:7]))
                angle = 2 * torch.atan2(relative[:, 1:].norm(dim=-1), relative[:, 0].abs()) * (180 / math.pi)
                errors = {
                    'root_position_x_m': predicted[:, 0] - actual[:, 0],
                    'root_position_y_m': predicted[:, 1] - actual[:, 1],
                    'root_position_z_m': predicted[:, 2] - actual[:, 2],
                    'root_position_norm_m': (predicted[:, :3] - actual[:, :3]).norm(dim=-1),
                    'root_orientation_angle_deg': angle,
                    'joint_position_rad': predicted[:, 13:42] - actual[:, 13:42],
                    'joint_velocity_rad_s': predicted[:, 42:71] - actual[:, 42:71],
                    'root_linear_velocity_norm_m_s': (predicted[:, 7:10] - actual[:, 7:10]).norm(dim=-1),
                    'root_angular_velocity_norm_rad_s': (predicted[:, 10:13] - actual[:, 10:13]).norm(dim=-1),
                }
                for name, error in errors.items():
                    self._add('trajectory', name, error)
                    if step == horizon - 1:
                        self._add('final_step', name, error)
                if unavailable is None:
                    reference = batch['reference']
                    reward_valid = (torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)
                        if reference.valid is None else reference.valid[ids, step + 1].bool())
                    selected = reward_valid.nonzero().flatten()
                    if selected.numel():
                        ref = self._reference_subset(reference, ids[selected])
                        contact_active = self._contact_approximation_active()
                        contact = None if not contact_active else self.model.contact_logits(
                            current[ids], actions, memory[ids], context).sigmoid()[selected]
                        labels = batch['contact_labels'][ids[selected], step] if contact is not None else None
                        true_reward, _, true_terms = self.tracking.reward_and_survival(actual[selected], ref, step + 1,
                            action=actions[selected], previous_action=previous[selected], contact_probabilities=labels)
                        pred_reward, _, pred_terms = self.tracking.reward_and_survival(predicted[selected], ref, step + 1,
                            action=actions[selected], previous_action=previous[selected], contact_probabilities=contact)
                        exact_true, exact_pred = torch.zeros_like(true_reward), torch.zeros_like(pred_reward)
                        for key, value in true_terms.items():
                            if not key.startswith('reward/') or key == 'reward/undesired_contacts':
                                continue
                            name = key.removeprefix('reward/')
                            weight = float(self.tracking.reward_specs[name]['weight']) * self.tracking.policy_dt
                            self.term_weights[name] = weight
                            self._add('exact_reward_terms_raw', name, pred_terms[key] - value)
                            self._add('exact_reward_terms_weighted_dt', name, (pred_terms[key] - value) * weight)
                            self._add('reward_means', 'real/' + name, value * weight)
                            self._add('reward_means', 'predicted/' + name, pred_terms[key] * weight)
                            exact_true += value * weight
                            exact_pred += pred_terms[key] * weight
                        self._add('reward_totals', 'exact_terms_difference', exact_pred - exact_true)
                        self._add('reward_totals', 'real_exact_terms', exact_true)
                        self._add('reward_totals', 'predicted_exact_terms', exact_pred)
                        if contact is not None:
                            self._add('contact', 'predicted_expected_count', contact.sum(-1))
                            self._add('contact', 'real_hard_count', labels.sum(-1))
                            count_error = contact.sum(-1) - labels.sum(-1)
                            self._add('contact', 'expected_minus_hard_count', count_error)
                            self._add('contact', 'expected_minus_hard_weighted_dt', count_error * float(self.tracking.reward_specs['undesired_contacts']['weight']) * self.tracking.policy_dt)
                            self._add('reward_totals', 'expected_contact_vs_real_hard_total_difference', pred_reward - true_reward)
                current = current.index_copy(0, ids, predicted)
                memory = memory.index_copy(0, ids, self.model.advance_history(memory[ids], actions))
            alive = active & ~batch['terminated'][:, step].bool() & ~batch['truncated'][:, step].bool()

    def report(self, distributed=None):
        # One packed reduction, including counts, supports unequal valid lengths.
        keys = sorted(self.sums)
        values = torch.stack([self.sums[key] for key in keys]) if keys else None
        if values is not None and distributed is not None and distributed.is_initialized():
            distributed.all_reduce(values)
        result = dict(reward_available=self.reward_skipped is None,
            reward_unavailable_reason=self.reward_skipped, finite=True,
            conditioning='same initial state and issued real actions; autoregressive predictions; pre-reset targets only',
            aggregation='trajectory includes all valid transitions; final_step includes only rows reaching the requested horizon',
            reward_interpretation='retained imagined reward formulas on real versus predicted post-state; value agreement does not verify gradients',
            imagined_contact_mode=getattr(self.tracking, 'imagined_contact_mode', None),
            contact_approximation_evaluated=self._contact_approximation_active(),
            intentionally_omitted_reward_terms=(['undesired_contacts'] if self.tracking is not None
                and getattr(self.tracking, 'imagined_contact_mode', 'legacy_predict') == 'omit'
                and float(self.tracking.reward_specs.get('undesired_contacts', {}).get('weight', 0)) != 0 else []),
            statistics='mean is signed for differences; joint errors pool 29 joints; norm errors are Euclidean; samples=0 is unavailable',
            exact_reward_terms=sorted(self.term_weights), native_weight_times_policy_dt=self.term_weights,
            contact_body_names=list(self.tracking.contact_body_names) if self.tracking is not None else [],
            contact_weight_times_policy_dt=(float(self.tracking.reward_specs.get('undesired_contacts', {}).get('weight', 0)) * self.tracking.policy_dt) if self.tracking is not None else None)
        for (group, name), stats in zip(keys, [] if values is None else values.cpu().tolist()):
            count = stats[3]
            metrics = dict(mean=stats[0] / max(count, 1), mae=stats[1] / max(count, 1),
                           rmse=math.sqrt(max(stats[2] / max(count, 1), 0)), samples=int(count))
            for key, value in metrics.items():
                if key != 'samples' and count == 0:
                    metrics[key] = None
                elif not math.isfinite(value):
                    metrics[key] = None
                    result['finite'] = False
            result.setdefault(group, {})[name] = metrics
        observed = result.get('reward_totals', {}).get('exact_terms_difference', {}).get('samples', 0)
        result['reward_evaluated_transitions'] = observed
        if result['reward_available'] and observed == 0:
            result.update(reward_available=False, reward_unavailable_reason='no_valid_reference_transitions')
        return result
