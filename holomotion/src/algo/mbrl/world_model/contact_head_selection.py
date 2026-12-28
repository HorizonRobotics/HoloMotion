"""Optional real-heldout selection of only the supervised contact head.

Dynamics completes its original training budget. This is checkpoint selection,
not a replacement by a constant prior and not an alteration of native labels.
"""
from copy import deepcopy
import math

import torch
from holomotion.src.algo.mbrl.world_model.losses import validate_contact_targets
from torch.nn import functional as F


class ContactHeadSelector:
    """Fixed real transitions; Brier first, unweighted BCE breaks exact ties."""
    metric_names = ('bce', 'brier', 'prior_bce', 'prior_brier')

    def __init__(self, model, optimizer, batches, *, every=250, distributed=None):
        if model.contact_head is None or int(every) != every or every < 1:
            raise ValueError('Contact selection requires an enabled head and positive integer interval')
        if not bool(model.contact_prior_count > 0):
            raise ValueError('Fit the contact prior on real training data before head selection')
        self.model, self.optimizer, self.every, self.distributed = model, optimizer, int(every), distributed
        self.head = model.contact_head
        self.parameters = tuple(self.head.parameters())
        owned = {id(p) for group in optimizer.param_groups for p in group['params']}
        if not self.parameters or any(id(p) not in owned for p in self.parameters):
            raise ValueError('The WM optimizer must own every contact-head parameter')
        self.batches = [{key: value.detach().clone() for key, value in batch.items()} for batch in batches]
        if not self.batches:
            raise ValueError('Contact selection requires nonempty fixed real heldout batches')
        self.best_score, self.best_update, self.best, self.last_metrics = None, None, None, None

    @classmethod
    def from_replay(cls, model, optimizer, replay, spec, distributed=None):
        enabled = spec.get('contact_head_selection_enabled', False)
        if type(enabled) is not bool:
            raise ValueError('contact_head_selection_enabled must be boolean')
        if not enabled:
            return None
        keys = ('contact_head_selection_every', 'contact_head_selection_batches', 'contact_head_selection_batch_size')
        values = [spec.get(key, default) for key, default in zip(keys, (250, 8, 256))]
        if any(type(value) is not int or value < 1 for value in values):
            raise ValueError('Contact selection interval/batches/batch size must be positive integers')
        every, count, size = values
        device = torch.device(replay.device)
        # Never fork the default set of all visible GPUs: that creates contexts
        # on other ranks' devices. Preserve only this rank's CUDA and CPU RNG.
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        batches = []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            for _ in range(count):
                batch = replay.sample(size, 1, heldout=True)
                values = dict(state=batch['states'][:, 0], action=batch['actions'][:, 0],
                    history=batch['initial_history'], labels=batch['contact_labels'][:, 0], valid=batch['valid'][:, 0])
                if batch.get('contexts') is not None:
                    values['context'] = batch['contexts'][:, 0]
                batches.append(values)
        return cls(model, optimizer, batches, every=every, distributed=distributed)

    @torch.no_grad()
    def consider(self, update):
        bodies = len(self.model.config.contact_body_names)
        # Per-body scores and positive/total counts permit support diagnostics.
        totals = self.model.input_mean.new_zeros((6, bodies), dtype=torch.float64)
        modes = [(module, module.training) for module in self.head.modules()]
        self.head.eval()
        try:
            for batch in self.batches:
                selected = batch['valid'].bool()
                logits = self.model.contact_logits(batch['state'], batch['action'], batch['history'], batch.get('context'))
                values, labels = logits[selected], batch['labels'][selected].to(logits)
                labels = validate_contact_targets(self.model,labels, (values.shape[0],))
                if not bool(torch.isfinite(values).all()):
                    raise FloatingPointError('Nonfinite fixed-heldout contact logits')
                prior = self.model.contact_prior.to(values).expand_as(values)
                prior_logits = torch.logit(prior.clamp(1e-6, 1 - 1e-6))
                totals[0] += F.binary_cross_entropy_with_logits(values, labels, reduction='none').double().sum(0)
                totals[1] += (values.sigmoid() - labels).square().double().sum(0)
                totals[2] += F.binary_cross_entropy_with_logits(prior_logits, labels, reduction='none').double().sum(0)
                totals[3] += (prior - labels).square().double().sum(0)
                totals[4] += labels.double().sum(0)
                totals[5] += values.shape[0]
        finally:
            for module, mode in modes:
                module.training = mode
        if self.distributed is not None and self.distributed.is_initialized():
            self.distributed.all_reduce(totals)
        count = float(totals[5, 0])
        if count <= 0:
            raise ValueError('Fixed heldout contact selection has no valid real transitions')
        per_body = totals[:4] / count
        losses = per_body.mean(-1).cpu().tolist()
        if not all(math.isfinite(value) for value in losses):
            raise FloatingPointError('Nonfinite fixed-heldout contact score')
        positive, negative = totals[4], totals[5] - totals[4]
        supported = (positive > 0) & (negative > 0)
        metrics = dict(update=int(update), samples=int(count), conditioning='fixed real pre-state/action/issued history',
            criterion='Brier first; unweighted BCE breaks exact ties',
            **dict(zip(self.metric_names, losses)), body_names=list(self.model.config.contact_body_names),
            positive_labels_by_body=positive.cpu().tolist(), negative_labels_by_body=negative.cpu().tolist(),
            both_classes_body_names=[name for name, active in zip(self.model.config.contact_body_names, supported.cpu().tolist()) if active],
            both_classes_metrics=(dict(zip(self.metric_names, per_body[:, supported].mean(-1).cpu().tolist())) if bool(supported.any()) else None),
            prior_training_samples=int(self.model.contact_prior_count))
        score = (metrics['brier'], metrics['bce'])
        improved = self.best_score is None or score < self.best_score
        if improved:
            self.best_score, self.best_update = score, int(update)
            self.best = (deepcopy(self.head.state_dict()),
                         [(p in self.optimizer.state, deepcopy(self.optimizer.state.get(p))) for p in self.parameters],
                         deepcopy(metrics))
        self.last_metrics = metrics
        return dict(metrics, selected_as_best=improved, best_update=self.best_update)

    @torch.no_grad()
    def restore_best(self, budget):
        if self.best is None:
            raise ValueError('Evaluate a contact head before restoring selection')
        weights, states, metrics = self.best
        self.head.load_state_dict(weights)
        for parameter, (present, state) in zip(self.parameters, states):
            parameter.grad = None  # Final-budget gradients belong to the discarded head.
            if present:
                self.optimizer.state[parameter] = deepcopy(state)
            else:
                self.optimizer.state.pop(parameter, None)
        steps = [float(state['step']) for present, state in states if present and 'step' in state]
        return dict(contact_head_selection_enabled=True, contact_head_selection_budget=int(budget),
            contact_head_best_update=self.best_update, contact_head_selected_heldout=metrics,
            contact_head_final_before_restore_heldout=deepcopy(self.last_metrics),
            contact_head_optimizer_state_restored=True,
            contact_head_optimizer_parameter_states=sum(present for present, _ in states),
            contact_head_optimizer_step_min=min(steps) if steps else None,
            contact_head_optimizer_step_max=max(steps) if steps else None,
            contact_head_selection_scope='head weights and head optimizer slots only; dynamics and its optimizer slots retained',
            contact_head_training_loss_semantics='last training loss remains from final budget step, not the restored-head heldout score')
