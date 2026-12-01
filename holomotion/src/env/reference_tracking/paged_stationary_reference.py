"""Publish aligned stationary-compact reference fields with the existing bank copy event."""
import torch
from ._stationary_native_mma import NativeMmaState
from .reference_pool import CompactReferencePool
from .rotations import quat_to_mat
from .stationary_compact_reference import BODY_FIELDS, BLOCK_FRAMES, StationaryCompactReference, _BodyField


class PagedStationaryReference(CompactReferencePool):
    stationary_compact_reference = True
    frame_indices = StationaryCompactReference.frame_indices
    body_targets = StationaryCompactReference.body_targets
    local_actor_reference = StationaryCompactReference.local_actor_reference

    def __init__(self, source, kin, device, **options):
        super().__init__(source, kin, device, **options)
        capability = torch.cuda.get_device_capability(device)
        rounding = {(12, 0): "rne", (8, 9): "rna"}.get(capability)
        if rounding is None or not torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("Unsupported native arithmetic device/TF32 setting")
        shapes = {"root_p": (3,), "root_R": (3, 3), "root_v": (3,), "root_w": (3,),
                  "root_v_local": (3,), "root_w_local": (3,), "q": (29,), "qd": (29,)}
        for name, shape in shapes.items():
            setattr(self, name, torch.zeros((self.num_frames, *shape), device=device))
        self.native_critic_reference = {name: getattr(self, name) for name in
            ("root_p", "root_R", "root_v_local", "root_w_local", "q", "qd", "clip_id", "clip_end")}
        # XLA uses int32 indices. Publish into stable int32 storage so DLPack never
        # casts an int64 tensor to a stale copy at the first learner update.
        for name in ("clip_id", "clip_end"):
            self.native_critic_reference[name] = getattr(self, name).to(torch.int32)
        self.native_critic_reference["body_p"] = torch.zeros((self.num_frames, 14, 3), device=device)
        specials = [torch.zeros((self.num_frames//BLOCK_FRAMES, 14, *shape), device=device)
                    for shape in ((3,), (3, 3), (3,), (3,))]
        self._native_mma = NativeMmaState(self, kin, special_targets=specials, input_rounding=rounding, capture=True)
        for name in BODY_FIELDS:
            setattr(self, name, _BodyField(self, name))

    def body_positions(self, frames):
        return self.native_critic_reference["body_p"][frames]

    def _copy(self, reservation, bank):
        super()._copy(reservation, bank)
        start = reservation.frame_start
        end = start + bank.num_frames + self.lookahead
        region = slice(start, end)
        self.native_critic_reference["clip_id"][region].copy_(self.clip_id[region])
        clips = slice(reservation.clip_start, reservation.clip_stop)
        self.native_critic_reference["clip_end"][clips].copy_(self.clip_end[clips])
        packed = self._pack[region]
        for name, left, right in (("root_p", 0, 3), ("root_v", 7, 10), ("root_w", 10, 13),
                                  ("q", 13, 42), ("qd", 42, 71)):
            getattr(self, name)[region].copy_(packed[:, left:right])
        rotation = self.root_R[region]
        rotation.copy_(quat_to_mat(packed[:, 3:7]))
        for world, local in ((self.root_v, self.root_v_local), (self.root_w, self.root_w_local)):
            local[region].copy_((rotation.transpose(-1, -2) @ world[region].unsqueeze(-1)).squeeze(-1))
        # Refresh both the Critic anchor and cached block-tail corrections before stage() records copy completion.
        for first in range(start, end, BLOCK_FRAMES):
            stop = min(first + BLOCK_FRAMES, end)
            section = slice(first, stop)
            targets = self._kin.forward(*(v[section] for v in (self.root_p, self.root_R, self.root_v,
                                                                self.root_w, self.q, self.qd)))
            self.native_critic_reference["body_p"][section].copy_(targets[0])
            slot = first // BLOCK_FRAMES
            special = (slot + 1) * BLOCK_FRAMES - 1
            if first <= special < stop:
                for cache, value in zip(self._native_mma.special_targets, targets, strict=True):
                    cache[slot].copy_(value[special-first])
