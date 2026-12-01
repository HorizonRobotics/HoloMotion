"""Close bank reset admission and reclaim only after real consumers drain.

Installation is a producer responsibility. Registration requires its completion
and nonoverlapping free frame/bin regions. This owner controls admissions and
retirement evidence; it never resets physical episodes or edits replay labels.
Source statistics stay in one persistent official sampler across all banks.
"""

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class ReferenceBank:
    generation: int
    frame_start: int
    frame_stop: int
    physical_frame_stop: int
    bin_start: int
    bin_stop: int
    source_windows: tuple
    owners: tuple = field(default=(), repr=False, compare=False)
    clip_start: int | None = None
    clip_stop: int | None = None
    source_halos: tuple = ()


class ReferenceBankOwner:
    """Ready reset banks with closed cohorts retained until readers drain."""

    def __init__(self, motion, replay, sampler, *, lookahead):
        if type(lookahead) is not int or lookahead < 1:
            raise ValueError(
                "Bank retirement must cover forward reference reads"
            )
        if not getattr(motion, "source_metadata_identity", None):
            raise ValueError("Bank owner requires source metadata identity")
        if sampler.bin_count != motion.return_sampler_bins:
            raise ValueError("Persistent sampler does not match source bins")
        if (
            sampler.frame_count != motion.num_frames
            or sampler.frame_to_bin is None
        ):
            raise ValueError(
                "Sampler frame mapping differs from cache capacity"
            )
        self.motion, self.replay, self.sampler = motion, replay, sampler
        self.lookahead = lookahead
        self.current = None
        self._banks, self._probes, self._reservations = {}, {}, {}
        self._reset_banks, self._group_probes = set(), {}
        self._generation = 0
        # Construct before collection. CUDA allocation/warmup is setup only.
        motion.reset_bin_mask = torch.zeros(
            motion.num_bins, dtype=torch.bool, device=motion.device
        )
        replay.prepare_reference_retirement(
            pending_capacity=sampler.frames.numel()
        )

    def reserve(
        self,
        *,
        frame_start,
        frame_stop,
        physical_frame_stop,
        bin_start,
        bin_stop,
        source_windows=(),
        owners=(),
        clip_start=None,
        clip_stop=None,
        source_halos=(),
    ):
        """Reserve a free region before the background producer writes it."""
        values = (
            frame_start,
            frame_stop,
            physical_frame_stop,
            bin_start,
            bin_stop,
        )
        if (
            any(type(v) is not int for v in values)
            or not 0 <= frame_start < physical_frame_stop
            or physical_frame_stop + self.lookahead > frame_stop
            or frame_stop > self.motion.num_frames
            or not 0 <= bin_start < bin_stop <= self.motion.num_bins
        ):
            raise ValueError(
                "Invalid bank bounds or insufficient lookahead guard"
            )
        if not source_windows or any(
            type(v) is not int or v < 0 for v in source_windows
        ):
            raise ValueError("Reservation requires stable source window IDs")
        if any(
            type(index) is not int or index < 0
            or type(count) is not int or count < 1
            for index, count in source_halos
        ):
            raise ValueError("Invalid source-neighbor coverage identity")
        if clip_start is not None or clip_stop is not None:
            if (
                type(clip_start) is not int or type(clip_stop) is not int
                or not 0 <= clip_start < clip_stop
                or clip_stop > len(self.motion.clip_start)
            ):
                raise ValueError("Invalid reference clip metadata bounds")
        live = (*self._banks.values(), *self._reservations.values())
        for bank in live:
            if (clip_start is None) != (bank.clip_start is None):
                raise ValueError("Cannot prove mixed clip metadata ownership")
            if (
                frame_start < bank.frame_stop
                and bank.frame_start < frame_stop
                or bin_start < bank.bin_stop
                and bank.bin_start < bin_stop
                or clip_start is not None
                and clip_start < bank.clip_stop
                and bank.clip_start < clip_stop
            ):
                raise ValueError(
                    "Reserved region overlaps a live reference bank"
                )
        self._generation += 1
        bank = ReferenceBank(
            self._generation, *values, tuple(source_windows), tuple(owners),
            clip_start, clip_stop,
            tuple(source_halos),
        )
        self._reservations[bank.generation] = bank
        return bank

    def validate_reservation(self, bank):
        """Check producer write permission before touching the region."""
        if self._reservations.get(bank.generation) is not bank:
            raise ValueError("Bank has no current installation reservation")

    def admit_installed(
        self, bank, *, producer_event=None, retain_previous=False
    ):
        """Admit a completed reserved bank; return False while it is unready.

        The producer event covers payload, clip metadata and guard writes.
        CUDA requires the event. Registration and sampling use the collection
        stream. Only a previously reserved free region may be written.
        """
        if self._reservations.get(bank.generation) is not bank:
            raise ValueError("Bank has no current installation reservation")
        if (
            torch.device(self.motion.device).type == "cuda"
            and producer_event is None
        ):
            raise ValueError("CUDA bank requires a producer completion event")
        if producer_event is not None and not producer_event.query():
            return False
        # Persistent statistics are not reconstructed or reset. Only physical
        # slot -> global source-bin aliases change, after the region is free.
        self.sampler.frame_to_bin[bank.frame_start : bank.frame_stop].copy_(
            self.motion.return_sampler_frame_bin[
                bank.frame_start : bank.frame_stop
            ]
        )
        del self._reservations[bank.generation]
        self._banks[bank.generation] = bank
        self.current = bank.generation
        if not retain_previous:
            for generation in self._reset_banks:
                old = self._banks[generation]
                self.motion.reset_bin_mask[
                    old.bin_start : old.bin_stop
                ].zero_()
            self._reset_banks.clear()
        self.motion.reset_bin_mask[bank.bin_start : bank.bin_stop].fill_(True)
        self._reset_banks.add(bank.generation)
        return True

    def close_reset_admission(self, banks):
        """Close a cohort only after another installed reset source exists."""
        banks = tuple(banks)
        for bank in banks:
            self._validate_installed(bank)
        generations = {bank.generation for bank in banks}
        remaining = self._reset_banks - generations
        if not remaining:
            raise ValueError("Cannot close the last admitted reset source")
        for bank in banks:
            self.motion.reset_bin_mask[bank.bin_start : bank.bin_stop].zero_()
        self._reset_banks = remaining
        self.current = max(remaining)

    def retain_reset_banks(self, banks):
        """Retain complete installed regions before retirement can begin."""
        banks = tuple(banks)
        if not banks:
            raise ValueError("Cannot remove every admitted reset source")
        for bank in banks:
            self._validate_installed(bank)
            if bank.generation in self._probes or any(
                bank.generation in group for group in self._group_probes
            ):
                raise ValueError(
                    "Cannot revive a bank with a retirement probe"
                )
        selected = {bank.generation for bank in banks}
        for generation in self._reset_banks - selected:
            old = self._banks[generation]
            self.motion.reset_bin_mask[old.bin_start : old.bin_stop].zero_()
        for bank in banks:
            self.motion.reset_bin_mask[
                bank.bin_start : bank.bin_stop
            ].fill_(True)
        self._reset_banks = selected
        self.current = max(selected)

    def _validate_installed(self, bank):
        if self._banks.get(bank.generation) is not bank:
            raise ValueError("Stale or already reclaimed reference bank")

    def poll_reclaim_group(
        self, banks, active_frames, *, execution_leases=()
    ):
        """Observe a closed region once, using the existing shared workspace.

        Grouping avoids one concurrent retirement capture per ready page.
        It never clears replay, resets environments or overwrites aliases.
        All installed regions inside the observed span must join the cohort.
        """
        banks = tuple(banks)
        if not banks or len({b.generation for b in banks}) != len(banks):
            raise ValueError("Retirement cohort must be nonempty and unique")
        for bank in banks:
            self._validate_installed(bank)
        key = tuple(sorted(b.generation for b in banks))
        if self._reset_banks.intersection(key):
            return False
        start = min(b.frame_start for b in banks)
        stop = max(b.frame_stop for b in banks)
        for other in (*self._banks.values(), *self._reservations.values()):
            if (other.generation not in key and other.frame_start < stop
                    and start < other.frame_stop):
                raise ValueError("Retirement cohort omits an interior region")
        if self._probes or any(k != key for k in self._group_probes):
            raise ValueError("Finish the existing retirement probe first")
        probe = self._group_probes.get(key)
        if probe is None:
            probe = self.replay.reference_use_snapshot(
                active_frames, frame_start=start, frame_stop=stop,
                lookahead=self.lookahead, return_sampler=self.sampler,
                execution_leases=execution_leases,
            )
            self._group_probes[key] = probe
        result = probe.poll()
        if result is None:
            return False
        if result.active or result.replay or result.pending_return:
            del self._group_probes[key]
            return False
        if result.consumers_pending:
            return False
        del self._group_probes[key]
        for bank in banks:
            del self._banks[bank.generation]
        return True

    def poll_reclaim(self, bank, active_frames, *, execution_leases=()):
        """Return False until all actual readers drain, then release ownership.

        Caller must exclude checkpoint restores and out-of-band resets while
        retiring. Imagination guard frames belong inside the bank's range;
        lookahead protects reads from neighboring physical start frames too.
        """
        self._validate_installed(bank)
        if bank.generation in self._reset_banks:
            return False  # Never retire an open reset source.
        if self._group_probes:
            raise ValueError("Finish the existing retirement probe first")
        probe = self._probes.get(bank.generation)
        if probe is None:
            probe = self.replay.reference_use_snapshot(
                active_frames,
                frame_start=bank.frame_start,
                frame_stop=bank.frame_stop,
                lookahead=self.lookahead,
                return_sampler=self.sampler,
                execution_leases=execution_leases,
            )
            self._probes[bank.generation] = probe
        result = probe.poll()
        if result is None:
            return False
        if result.active or result.replay or result.pending_return:
            # Fresh evidence is required after physical/replay/statistics
            # progress. Never clear these users to make retirement pass.
            del self._probes[bank.generation]
            return False
        if result.consumers_pending:
            return False
        del self._probes[bank.generation]
        del self._banks[bank.generation]
        return True

    def state_dict(self, *, include_source_windows=True):
        """Record cache identity alongside the same-boundary replay checkpoint.

        Payload owners are intentionally excluded. Restore must reconstruct
        these source windows before admitting restored replay users. This
        method records identity; it does not qualify an asynchronous restart.
        """

        def describe(bank):
            value = dict(
                generation=bank.generation,
                frame_start=bank.frame_start,
                frame_stop=bank.frame_stop,
                physical_frame_stop=bank.physical_frame_stop,
                bin_start=bank.bin_start,
                bin_stop=bank.bin_stop,
            )
            if bank.clip_start is not None:
                value.update(
                    clip_start=bank.clip_start, clip_stop=bank.clip_stop
                )
            if include_source_windows:
                value["source_windows"] = list(bank.source_windows)
                if bank.source_halos:
                    value["source_halos"] = list(bank.source_halos)
            else:
                value["source_window_count"] = len(bank.source_windows)
            return value

        return dict(
            format=(
                "supermimic_reference_banks_v1" if include_source_windows
                else "supermimic_reference_banks_summary_v1"
            ),
            source_metadata_identity=self.motion.source_metadata_identity,
            lookahead=self.lookahead,
            generation=self._generation,
            current=self.current,
            reset_generations=sorted(self._reset_banks),
            banks=[describe(bank) for bank in self._banks.values()],
            reservations=[
                describe(bank) for bank in self._reservations.values()
            ],
        )
