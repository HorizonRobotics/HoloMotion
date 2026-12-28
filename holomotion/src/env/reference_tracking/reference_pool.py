"""Guarded compact reference storage with stable capture addresses.

Two bank regions reuse the v2 cache's current/next-buffer handoff. The producer
writes only reserved free regions. Admission follows its completion event;
old regions remain immutable until all physical/replay/compiler readers drain.
Each bank is a complete dense reference domain, including its original clip
boundaries and end-of-array padding for the configured forward-read window.
"""

from dataclasses import dataclass

import torch
import warp as wp

from holomotion.src.env.reference_tracking.compact_motion import (
    CompactMotionLib,
    _Derived,
)


@wp.kernel
def _mark_source_frames(
    frames: wp.array(dtype=wp.int64),
    clip_id: wp.array(dtype=wp.int64),
    clip_start: wp.array(dtype=wp.int64),
    source_start: wp.array(dtype=wp.int64),
    seen: wp.array(dtype=wp.int32),
    count: wp.array(dtype=wp.int64),
    group_frame_ends: wp.array(dtype=wp.int64),
    group_count: int,
):
    f = frames[wp.tid()]
    c = clip_id[f]
    source = source_start[c] + f - clip_start[c]
    word = wp.int32(source // wp.int64(32))
    bit = wp.int32(1) << wp.int32(source % wp.int64(32))
    group = int(0)
    if group_count > 0:
        while group + 1 < group_count and source >= group_frame_ends[group]:
            group += 1
        wp.atomic_add(count, 1 + group, wp.int64(1))
    previous = wp.atomic_or(seen, word, bit)
    if previous & bit == wp.int32(0):
        wp.atomic_add(count, 0, wp.int64(1))
        if group_count > 0:
            wp.atomic_add(count, 1 + group_count + group, wp.int64(1))


class _Ready:
    @staticmethod
    def query():
        return True


@dataclass
class PoolInstallation:
    reservation: object
    prepared: object
    event: object


class CompactReferencePool(CompactMotionLib):
    """Compact slots with stable source identity and training coverage."""

    def __init__(
        self, source, kin, device, *, bank_frames, lookahead, goal_stride
    ):
        if type(bank_frames) is not int or bank_frames < 44 + lookahead:
            raise ValueError(
                "A bank must hold a full eligible clip and lookahead"
            )
        if type(lookahead) is not int or lookahead < 1:
            raise ValueError("Pool requires a positive reference read span")
        wp.init()
        self.source, self.device, self._kin = source, device, kin
        self._official_fk = None
        self.residency, self.goal_stride = "gpu", goal_stride
        self.bank_frames, self.lookahead = bank_frames, lookahead
        self.clip_capacity = (bank_frames - lookahead) // 44
        # Native bin count is floor((length-2)/50)+1 per full clip.
        # This is a storage bound, not a sampling or turnover heuristic.
        self.bin_capacity = (bank_frames + 49) // 50 + self.clip_capacity
        clips, bins = self.clip_capacity * 2, self.bin_capacity * 2
        self.num_frames, self.num_bins = bank_frames * 2, bins
        self.names = [f"unready_reference_slot_{i}" for i in range(clips)]
        self._pack = torch.empty(
            (self.num_frames, 71), dtype=torch.float32, device=device
        )
        a = self._pack
        (
            self.root_p,
            self._quaternion,
            self.root_v,
            self.root_w,
            self.q,
            self.qd,
        ) = (
            a[:, :3],
            a[:, 3:7],
            a[:, 7:10],
            a[:, 10:13],
            a[:, 13:42],
            a[:, 42:71],
        )
        for name in (
            "root_R",
            "root_v_local",
            "root_w_local",
            "root_gz",
            "body_p",
            "body_R",
            "body_v",
            "body_w",
        ):
            setattr(self, name, _Derived(self, name))
        self.clip_id = torch.zeros(
            self.num_frames, dtype=torch.long, device=device
        )
        self.frame_bin = torch.zeros_like(self.clip_id)
        self.clip_start = torch.zeros(clips, dtype=torch.long, device=device)
        self.clip_len = torch.full_like(self.clip_start, 44)
        self.clip_end = self.clip_start + 43
        self.bin_start = torch.zeros(bins, dtype=torch.long, device=device)
        self.bin_clip = torch.zeros_like(self.bin_start)
        self.bin_global = torch.zeros_like(self.bin_start)
        self.unique_reset_bins = torch.zeros(
            bins, dtype=torch.bool, device=device
        )
        self.source_frame_start = torch.zeros_like(self.clip_start)
        self.return_sampler_frame_bin = torch.zeros_like(self.clip_id)
        self.return_sampler_bins = source.bin_count
        self.source_metadata_identity = source.identity
        self._owners = []
        self._loaded = set()
        self._halo_prefix = {}
        self._loaded_frames = self._consumed = self._admissions = 0
        self._written_ranges, self._storage_reuses = [], 0
        self._seen = torch.zeros(
            (source.frames + 31) // 32, dtype=torch.int32, device=device
        )
        self._region_visited = torch.zeros(self.num_frames, dtype=torch.bool, device=device)
        self.dataset_group_names = [g["name"] for g in source.dataset_groups]
        self.dataset_group_mass = torch.tensor([g["reset_probability"] for g in source.dataset_groups], dtype=torch.float32, device=device)
        self.dataset_group_bin_ends = torch.tensor(source.group_bin_ends, dtype=torch.long, device=device)
        self._group_frame_ends = torch.tensor(source.group_frame_ends, dtype=torch.long, device=device)
        self._visit_counts = torch.zeros(1 + 2 * len(self.dataset_group_names), dtype=torch.long, device=device)
        self._unique_count = self._visit_counts[:1]
        self._reported_group_counts = [0] * (2 * len(self.dataset_group_names))
        self._reported_unique = 0
        self._read_event = None
        self._count_host = torch.zeros(
            self._visit_counts.numel(), dtype=torch.long, pin_memory=torch.device(device).type == "cuda"
        )
        self._copy_stream = (
            torch.cuda.Stream(device=device)
            if torch.device(device).type == "cuda"
            else None
        )
        self._warm_visits()

    def _warm_visits(self):
        # Compile before collection, then remove the synthetic warmup visit.
        self.record_visits(
            torch.zeros(1, dtype=torch.long, device=self.device)
        )
        self._seen.zero_()
        self._visit_counts.zero_()
        self._consumed = 0

    def reservation(self, owner, slot, prepared):
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("Reference pool slot must be 0 or 1")
        if prepared.source_metadata_identity != self.source_metadata_identity:
            raise ValueError("Prepared bank belongs to another source index")
        halo = getattr(prepared, "neighbor_halo", None)
        metadata_clips = len(prepared.names) + (
            len(halo.names) if halo is not None else 0
        )
        if (
            prepared.num_frames + self.lookahead > self.bank_frames
            or metadata_clips > self.clip_capacity
            or prepared.num_bins > self.bin_capacity
        ):
            raise ValueError("Prepared full clips exceed the reference bank")
        start, bins = slot * self.bank_frames, slot * self.bin_capacity
        return owner.reserve(
            frame_start=start,
            frame_stop=start + self.bank_frames,
            physical_frame_stop=start + prepared.num_frames,
            bin_start=bins,
            bin_stop=bins + prepared.num_bins,
            source_windows=prepared.source_window_indices,
            clip_start=slot * self.clip_capacity,
            clip_stop=slot * self.clip_capacity + metadata_clips,
        )

    def page_reservation(
        self, owner, prepared, *, frame_start, bin_start, clip_start
    ):
        """Reserve only the immutable payload/guard and metadata being added.

        The caller supplies offsets from a bounded region allocator. This
        does not authorize changing a previous page's terminal guard or its
        neighbor identity when more data arrives.
        """
        if prepared.source_metadata_identity != self.source_metadata_identity:
            raise ValueError("Prepared page belongs to another source index")
        if not len(prepared.names) or prepared.num_bins < 1:
            raise ValueError("Prepared page must contain complete clips")
        halo = getattr(prepared, "neighbor_halo", None)
        return owner.reserve(
            frame_start=frame_start,
            frame_stop=frame_start + prepared.num_frames + self.lookahead,
            physical_frame_stop=frame_start + prepared.num_frames,
            bin_start=bin_start,
            bin_stop=bin_start + prepared.num_bins,
            source_windows=prepared.source_window_indices,
            clip_start=clip_start,
            clip_stop=clip_start + len(prepared.names) + (
                len(halo.names) if halo is not None else 0
            ),
            source_halos=getattr(prepared, "source_halos", ()) or (
                tuple(zip(
                    halo.source_window_indices, halo.source_prefix_frames,
                    strict=True,
                )) if halo is not None else ()
            ),
        )

    def stage(self, owner, reservation, prepared, *, prepared_event=None):
        """Copy into a reserved free region on the producer stream."""
        owner.validate_reservation(reservation)
        halo = getattr(prepared, "neighbor_halo", None)
        if (
            reservation.physical_frame_stop
            != reservation.frame_start + prepared.num_frames
            or reservation.source_windows != prepared.source_window_indices
            or reservation.bin_stop - reservation.bin_start
            != prepared.num_bins
            or reservation.clip_start is None
            or reservation.clip_stop - reservation.clip_start
            != len(prepared.names) + (
                len(halo.names) if halo is not None else 0
            )
        ):
            raise ValueError("Installation differs from its reservation")
        if self._copy_stream is None:
            self._copy(reservation, prepared)
            event = _Ready()
        else:
            if prepared_event is None:
                self._copy_stream.wait_stream(
                    torch.cuda.current_stream(self.device)
                )
            else:
                self._copy_stream.wait_event(prepared_event)
            with torch.cuda.stream(self._copy_stream):
                self._copy(reservation, prepared)
                event = torch.cuda.Event()
                event.record(self._copy_stream)
        return PoolInstallation(reservation, prepared, event)

    def _copy(self, reservation, bank):
        f, b = reservation.frame_start, reservation.bin_start
        c = reservation.clip_start
        n, nc, nb = bank.num_frames, len(bank.names), bank.num_bins
        halo = getattr(bank, "neighbor_halo", None)
        self._pack[f : f + n].copy_(bank._pack, non_blocking=True)
        guard = slice(f + n, f + n + self.lookahead)
        if halo is None:
            self._pack[guard].copy_(
                self._pack[f + n - 1 : f + n].expand(self.lookahead, -1)
            )
        else:
            self._pack[guard].copy_(halo._pack, non_blocking=True)
        # Add physical offsets on the copy stream, avoiding unretained host
        # temporaries. Host inputs remain owned through copy completion.
        self.clip_id[f : f + n].copy_(bank.clip_id, non_blocking=True).add_(c)
        if halo is None:
            self.clip_id[guard].fill_(c + nc - 1)
        else:
            self.clip_id[guard].copy_(
                halo.clip_id, non_blocking=True
            ).add_(c + nc)
            clips = slice(c + nc, c + nc + len(halo.names))
            self.clip_start[clips].copy_(
                halo.clip_start, non_blocking=True
            ).add_(f + n)
            self.clip_end[clips].copy_(
                halo.clip_end, non_blocking=True
            ).add_(f + n)
            self.clip_len[clips].copy_(halo.clip_len, non_blocking=True)
            self.source_frame_start[clips].copy_(
                halo.source_frame_start, non_blocking=True
            )
        self.frame_bin[f : f + n].copy_(
            bank.frame_bin, non_blocking=True
        ).add_(b)
        self.frame_bin[f + n : f + n + self.lookahead].fill_(b + nb - 1)
        self.clip_start[c : c + nc].copy_(
            bank.clip_start, non_blocking=True
        ).add_(f)
        self.clip_end[c : c + nc].copy_(bank.clip_end, non_blocking=True).add_(
            f
        )
        self.clip_len[c : c + nc].copy_(bank.clip_len, non_blocking=True)
        self.source_frame_start[c : c + nc].copy_(
            bank.source_frame_start, non_blocking=True
        )
        self.bin_start[b : b + nb].copy_(
            bank.bin_start, non_blocking=True
        ).add_(f)
        self.bin_clip[b : b + nb].copy_(bank.bin_clip, non_blocking=True).add_(
            c
        )
        self.bin_global[b : b + nb].copy_(bank.bin_global, non_blocking=True)
        self.unique_reset_bins[b : b + nb].copy_(
            bank.unique_reset_bins, non_blocking=True
        )
        self.return_sampler_frame_bin[f : f + n].copy_(
            bank.return_sampler_frame_bin, non_blocking=True
        )
        if halo is None:
            self.return_sampler_frame_bin[guard].copy_(
                self.return_sampler_frame_bin[f + n - 1 : f + n].expand(
                    self.lookahead
                )
            )
        else:
            self.return_sampler_frame_bin[guard].copy_(
                halo.return_sampler_frame_bin, non_blocking=True
            )

    def try_admit(self, owner, installation, *, retain_previous=False):
        if not owner.admit_installed(
            installation.reservation, producer_event=installation.event,
            retain_previous=retain_previous,
        ):
            return False
        bank = installation.prepared
        c = installation.reservation.clip_start
        halo = getattr(bank, "neighbor_halo", None)
        names = list(bank.names) + (list(halo.names) if halo else [])
        self.names[c : c + len(names)] = names
        for index in bank.source_window_indices:
            if index not in self._loaded:
                self._loaded.add(index)
                self._halo_prefix.pop(index, None)
                self._loaded_frames += self.source.dataset.windows[
                    index
                ].length
        prefixes = getattr(bank, "source_halos", ()) or (
            tuple(zip(
                halo.source_window_indices, halo.source_prefix_frames,
                strict=True,
            )) if halo is not None else ()
        )
        for index, prefix in prefixes:
            if index not in self._loaded:
                self._halo_prefix[index] = max(
                    self._halo_prefix.get(index, 0), prefix
                )
        self._admissions += 1
        start = installation.reservation.frame_start
        stop = installation.reservation.physical_frame_stop + self.lookahead
        if any(start < end and begin < stop
               for begin, end in self._written_ranges):
            self._storage_reuses += 1
        merged = []
        for begin, end in sorted([*self._written_ranges, (start, stop)]):
            if merged and begin <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((begin, end))
        self._written_ranges = merged
        return True

    def record_visits(self, frames):
        if not frames.numel():
            return
        self._final_sampled_coverage = None
        self._region_visited[frames] = True
        args = [
            wp.from_torch(x)
            for x in (
                frames,
                self.clip_id,
                self.clip_start,
                self.source_frame_start,
                self._seen,
                self._visit_counts,
                self._group_frame_ends,
            )
        ]
        args.append(len(self.dataset_group_names))
        if torch.device(self.device).type == "cuda":
            with (
                wp.ScopedDevice(self.device),
                wp.ScopedStream(
                    wp.stream_from_torch(
                        torch.cuda.current_stream(self.device)
                    )
                ),
            ):
                wp.launch(
                    _mark_source_frames,
                    dim=frames.numel(),
                    inputs=args,
                    device=self.device,
                )
        else:
            wp.launch(
                _mark_source_frames,
                dim=frames.numel(),
                inputs=args,
                device=self.device,
            )
        self._consumed += frames.numel()

    def coverage(self, *, final=False):
        cuda = torch.device(self.device).type == "cuda"
        if self._read_event is not None and (
            final or self._read_event.query()
        ):
            if final:
                self._read_event.synchronize()
            self._reported_unique = int(self._count_host[0])
            self._reported_group_counts = self._count_host[1:].tolist()
            self._read_event = None
        if self._read_event is None:
            self._count_host.copy_(self._visit_counts, non_blocking=cuda)
            if cuda:
                self._read_event = torch.cuda.Event()
                self._read_event.record(torch.cuda.current_stream(self.device))
                if final:
                    self._read_event.synchronize()
            if not cuda or final:
                self._reported_unique = int(self._count_host[0])
                self._reported_group_counts = self._count_host[1:].tolist()
                self._read_event = None
        ready_frames = self._loaded_frames + sum(self._halo_prefix.values())
        result = dict(
            source_frames=self.source.frames,
            loaded_scope=(
                "Unique GPU-ready physical and source-neighbor frames"
            ),
            loaded_unique_source_clips=len(self._loaded)
            + len(self._halo_prefix),
            loaded_unique_source_frames=ready_frames,
            gpu_ever_admitted_primary_source_clips=len(self._loaded),
            gpu_neighbor_only_source_clips=len(self._halo_prefix),
            loaded_fraction_of_source=ready_frames / self.source.frames,
            source_neighbor_only_frames=sum(self._halo_prefix.values()),
            physical_training_frame_consumptions=self._consumed,
            unique_physical_training_frames_visited=self._reported_unique,
            visited_fraction_of_source_frames=self._reported_unique
            / self.source.frames,
            cache_admissions=self._admissions,
            cache_turnover=self._storage_reuses > 0,
            cache_storage_reuses=self._storage_reuses,
            unique_count_is_final=final,
            reference_pool_bytes=self._pack.numel()
            * self._pack.element_size(),
            coverage_bitmap_bytes=self._seen.numel()
            * self._seen.element_size(),
        )
        if self.dataset_group_names:
            count = len(self.dataset_group_names)
            result["dataset_physical_coverage"] = [dict(
                name=name, physical_training_frame_consumptions=self._reported_group_counts[i],
                unique_physical_training_frames_visited=self._reported_group_counts[count+i],
                eligible_source_frames=self.source.summary()["dataset_groups"][i]["eligible_source_frames"],
                observation_scope="Same existing asynchronous coverage readback; not a new per-step host synchronization")
                for i, name in enumerate(self.dataset_group_names)]
        if final:
            from holomotion.src.env.reference_tracking.reference_source import (
                sampled_coverage_from_bitmap,
            )

            if getattr(self, "_final_sampled_coverage", None) is None:
                self._final_sampled_coverage = sampled_coverage_from_bitmap(
                    self._seen.cpu().numpy(), self.source.frame_prefix,
                    self.source.prefix,
                )
            assert self._final_sampled_coverage["sampled_unique_source_frames"] == self._reported_unique
            result.update(self._final_sampled_coverage)
        return result
