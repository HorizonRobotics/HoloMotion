"""Nonblocking observations for safe reference-bank retirement.

These observations do not close reset admission or authorize a swap themselves.
A bank owner first excludes a retiring bank from resets while retaining another
ready bank. It then probes active frames, replay and pending return statistics
on the collection stream. No new admissions or restored checkpoints may revive
that bank between the observation and replacement. Whole-clip banks and the
configured imagination/future-read span must remain protected throughout.
"""

from dataclasses import dataclass

import torch


def eligible_reset_probabilities(motion, probabilities):
    """Condition reset weights without changing stored sampler history."""
    unique = getattr(motion, "unique_reset_bins", None)
    if unique is not None:
        if (unique.shape != probabilities.shape or unique.dtype != torch.bool
                or unique.device != probabilities.device):
            raise ValueError("Unique source mask must match sampler bins")
        probabilities = probabilities * unique
    mask = getattr(motion, "reset_bin_mask", None)
    if mask is None:
        return probabilities
    if (
        mask.shape != probabilities.shape
        or mask.dtype != torch.bool
        or mask.device != probabilities.device
    ):
        raise ValueError("Reference reset mask must match sampler bins")
    # multinomial accepts unnormalized weights. An empty eligible domain must
    # fail rather than silently resetting into a retired or unready bank.
    return probabilities * mask


@dataclass(frozen=True)
class ReferenceUse:
    active: bool
    replay: bool
    pending_return: bool
    consumers_pending: bool

    @property
    def clear(self):
        return not (
            self.active
            or self.replay
            or self.pending_return
            or self.consumers_pending
        )


class ReferenceUseWorkspace:
    """GPU reduction and pinned readback storage allocated before training."""

    def __init__(self, capacity, device):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Reference probe capacity must be positive")
        self.device = torch.device(device)
        self.first = torch.empty(capacity, dtype=torch.bool, device=device)
        self.second = torch.empty_like(self.first)
        self.flags = torch.empty(3, dtype=torch.bool, device=device)
        self.host = torch.empty(3, dtype=torch.bool, pin_memory=True)
        self.pending = None

    def capture(self, sources, frame_start, frame_stop, lookahead, leases):
        if self.pending is not None and self.pending._read_flags() is None:
            raise RuntimeError("Reference probe workspace is still in flight")
        for i, frames in enumerate(sources):
            count = frames.numel()
            if frames.device != self.device or count > self.first.numel():
                raise ValueError(
                    "Reference probe exceeds its prepared workspace"
                )
            if not count:
                self.flags[i].zero_()
                continue
            a = self.first[:count].view(frames.shape)
            b = self.second[:count].view(frames.shape)
            torch.ge(frames, frame_start - lookahead, out=a)
            torch.lt(frames, frame_stop, out=b)
            torch.logical_and(a, b, out=a)
            torch.any(a, out=self.flags[i])
        self.host.copy_(self.flags, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        probe = ReferenceUseSnapshot.__new__(ReferenceUseSnapshot)
        probe._leases = tuple(leases)
        probe._event, probe._host = event, self.host
        probe._flags = None
        probe._owners = (*sources, self)
        self.pending = probe
        return probe


class ReferenceUseSnapshot:
    """Usage observation; poll never waits for GPU work or allocates readback.

    Frame ranges are half-open. ``lookahead`` is the largest forward reference
    read relative to a stored physical frame, including preparation-only reads.
    This conservatively protects neighboring-bank reads in the dense C8 recipe.
    Every external compiled consumer existing at capture must supply its
    completion lease. Torch consumers must be ordered on the capture stream.
    CPU input is supported for contract tests and CPU-only reference training.
    CUDA callers must prepare a workspace before collection starts, since a
    first pinned allocation can synchronize outstanding device work.
    """

    @classmethod
    def capture(
        cls,
        sources,
        *,
        frame_start,
        frame_stop,
        lookahead,
        execution_leases=(),
        workspace=None,
    ):
        if (
            type(frame_start) is not int
            or type(frame_stop) is not int
            or not 0 <= frame_start < frame_stop
        ):
            raise ValueError("Reference frame range must be nonempty")
        if type(lookahead) is not int or lookahead < 0:
            raise ValueError(
                "Reference lookahead must be a nonnegative integer"
            )
        if len(sources) != 3:
            raise ValueError(
                "Expected active, replay and pending-return frames"
            )
        device = sources[0].device
        if any(x.dtype != torch.long or x.device != device for x in sources):
            raise ValueError("Reference frames must be int64 on one device")
        if sources[0].is_cuda:
            if workspace is None:
                raise ValueError(
                    "Prepare reference retirement before collection"
                )
            return workspace.capture(
                sources, frame_start, frame_stop, lookahead, execution_leases
            )
        result = cls.__new__(cls)
        result._leases = tuple(execution_leases)
        result._flags = tuple(
            bool(
                (
                    (frames >= frame_start - lookahead) & (frames < frame_stop)
                ).any()
            )
            for frames in sources
        )
        result._event, result._host, result._owners = None, None, ()
        return result

    def _read_flags(self):
        if self._flags is None:
            if not self._event.query():
                return None
            self._flags = tuple(self._host.tolist())
            self._owners = ()
        return self._flags

    def poll(self):
        """Return None while copying, otherwise immutable usage flags."""
        flags = self._read_flags()
        if flags is None:
            return None
        return ReferenceUse(
            *flags, consumers_pending=not all(x.ready() for x in self._leases)
        )
