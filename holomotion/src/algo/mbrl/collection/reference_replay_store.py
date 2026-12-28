"""Immutable per-cache reference snapshots for an indexed transition replay.

Only integer indexing and copies are used. Temporal root-velocity derivatives,
validity and command masks remain in the original transition storage.
"""
from __future__ import annotations

import torch

from holomotion.src.core.representation.reference_prefix import resolve_reference_tensor_key


REFERENCE_FIELDS = {
    'ref_root_pos': ('root_pos', None, False),
    'ref_link_pos': ('rg_pos', 'links', False),
    'ref_link_quat_wxyz': ('rb_rot', 'links', True),
    'ref_reward_link_pos': ('rg_pos', 'reward_links', False),
    'ref_reward_link_quat_wxyz': ('rb_rot', 'reward_links', True),
    'ref_link_lin_vel_world': ('body_vel', 'links', False),
    'ref_link_ang_vel_world': ('body_ang_vel', 'links', False),
    'ref_reward_link_lin_vel_world': ('body_vel', 'reward_links', False),
    'ref_reward_link_ang_vel_world': ('body_ang_vel', 'reward_links', False),
}


class ReferenceReplayStore:
    """Retain a snapshot until the final ring row that references it expires."""

    def __init__(self, capacity, num_envs, device):
        self.num_envs = num_envs
        self.device = torch.device(device)
        if self.device.type == 'cuda' and self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        self.banks = {}
        self.row_epochs = [None] * capacity
        self.schema = None

    @torch.no_grad()
    def capture(self, batch, epoch, clips, frames, link_ids, reward_link_ids, reference):
        fields = {name: getattr(reference, name[4:], None) for name in REFERENCE_FIELDS}
        fields = {name: value for name, value in fields.items() if value is not None}
        schema = {name: (tuple(value.shape[1:]), value.dtype) for name, value in fields.items()}
        if self.schema is None:
            self.schema = schema
        if schema != self.schema:
            raise ValueError('Reference replay field layout changed')
        if clips.shape != (self.num_envs,) or frames.shape != clips.shape:
            raise ValueError('Reference replay assignments must cover every environment')
        epoch = int(epoch)
        if epoch not in self.banks:
            tensors = {}
            ids = {'links': link_ids, 'reward_links': reward_link_ids}
            for name in fields:
                base_key, selection, quaternion = REFERENCE_FIELDS[name]
                key = resolve_reference_tensor_key(batch_tensors=batch.tensors,
                                                   base_key=base_key, prefix='ref_')
                value = batch.tensors[key]
                if selection is not None:
                    value = value.index_select(2, ids[selection])
                else:
                    value = value.clone()
                if quaternion:
                    value = value[..., [3, 0, 1, 2]]
                if value.device != self.device or value.dtype != schema[name][1]:
                    raise ValueError('Reference snapshot device/dtype differs from replay')
                tensors[name] = value
            # Independent tensors also protect replay from cache-buffer reuse.
            self.banks[epoch] = dict(batch_id=id(batch), tensors=tensors,
                                     lengths=batch.lengths.clone(), rows=0)
        elif self.banks[epoch]['batch_id'] != id(batch):
            raise ValueError('A reference epoch cannot identify two cache batches')
        return dict(epoch=epoch, clips=clips.clone(), frames=frames.clone())

    def encode(self, row, values, source):
        if source is None:
            raise ValueError('Indexed reference replay requires pre-step assignments')
        fields = {name for name in values if name in REFERENCE_FIELDS}
        if fields != set(self.schema or {}):
            raise ValueError('Reference replay fields differ from captured snapshot')
        epoch = source['epoch']
        bank = self.banks[epoch]
        old = self.row_epochs[row]
        bank['rows'] += 1
        self.row_epochs[row] = epoch
        if old is not None:
            self.banks[old]['rows'] -= 1
            if self.banks[old]['rows'] == 0:
                del self.banks[old]
        result = {name: value for name, value in values.items() if name not in fields}
        result.update(reference_cache_epoch=torch.full((self.num_envs,), epoch,
                           dtype=torch.long, device=self.device),
                      reference_clip_index=source['clips'],
                      reference_frame_index=source['frames'])
        return result

    @torch.no_grad()
    def gather(self, data, rows, envs):
        count = rows.numel()
        output = {name: torch.empty((count, *shape), dtype=dtype, device=self.device)
                  for name, (shape, dtype) in self.schema.items()}
        epochs = data['reference_cache_epoch'][rows, envs]
        for epoch, bank in self.banks.items():
            selected = (epochs == epoch).nonzero().flatten()
            if not selected.numel():
                continue
            clips = data['reference_clip_index'][rows[selected], envs[selected]]
            frames = data['reference_frame_index'][rows[selected], envs[selected]]
            lengths = bank['lengths'].index_select(0, clips)
            for name, value in bank['tensors'].items():
                offsets = torch.arange(self.schema[name][0][0], device=self.device)
                requested = frames[:, None] + offsets[None]
                safe = torch.minimum(requested.clamp(min=0), (lengths - 1).clamp(min=0)[:, None])
                output[name][selected] = value[clips[:, None], safe, ...]
        return output

    def storage_bytes(self):
        return sum(value.numel() * value.element_size()
                   for bank in self.banks.values()
                   for value in [*bank['tensors'].values(), bank['lengths']])
