"""Async learning-state restart with resident aliases and source delivery order.

Physics, observation histories and outstanding device/CPU work restart. This is
not exact simulator continuation. Source prefetch is reread at its committed
cursor; already admitted primary pages are not delivered again.
"""

from copy import deepcopy
from itertools import islice
import time

import numpy as np
import torch

FORMAT = "supermimic_async_reference_restart_v1"
SEMANTICS = {
    "exact_training_resume": False,
    "physics": "reset all physical episodes and observation histories",
    "references": "restore resident slots, aliases, owner generations and replay",
    "source_order": "rebuild the deterministic stream at the next uncommitted primary page",
    "prefetch": "discard uncommitted CPU/device work and reread in recorded source order",
    "readiness": "wall-clock readiness and subsequent training trajectory are not bitwise guaranteed",
}


def _stream(groups, length, seed):
    if groups:
        from holomotion.src.algo.supermimic.reference.reference_group_loading import grouped_permutations

        yield from grouped_permutations(groups, seed)
        return
    epoch = 0
    while True:
        generator = torch.Generator().manual_seed(seed + epoch)
        yield from torch.randperm(length, generator=generator).tolist()
        epoch += 1


def source_cursor(seed, groups, length, committed, pending=()):
    """Describe delivered order, including a partially delivered group cycle."""
    if type(seed) is not int or type(committed) is not int or committed < 0:
        raise ValueError("Invalid async source cursor")
    groups = [tuple(pair) for pair in groups]
    if type(length) is not int or length < 1:
        raise ValueError("Invalid source length")
    if any(not 0 <= start < stop <= length for start, stop in groups):
        raise ValueError("Invalid source group bounds")
    counts = (
        [
            committed // len(groups) + (g < committed % len(groups))
            for g in range(len(groups))
        ]
        if groups
        else [committed]
    )
    widths = [stop - start for start, stop in groups] or [length]
    pending = list(pending)
    expected = list(
        islice(
            _stream(groups, length, seed), committed, committed + len(pending)
        )
    )
    if pending != expected:
        raise ValueError(
            "Uncommitted pages do not follow committed source order"
        )
    return dict(
        seed=seed,
        groups=groups,
        length=length,
        committed=committed,
        group_positions=[
            dict(completed_passes=n // width, position=n % width)
            for n, width in zip(counts, widths, strict=True)
        ],
        pending_source_prefix=pending,
    )


def _tensor_fields(motion):
    result = {
        name: value
        for name, value in vars(motion).items()
        if isinstance(value, torch.Tensor)
    }
    for name, value in getattr(motion, "native_critic_reference", {}).items():
        if isinstance(value, torch.Tensor):
            result["native_critic_reference/" + name] = value
    for i, value in enumerate(
        getattr(getattr(motion, "_native_mma", None), "special_targets", ())
    ):
        result["_native_mma/special_targets/" + str(i)] = value
    return result


def _snapshot_tensors(fields):
    """Copy each underlying allocation once; retain view strides and aliases."""
    storages, tensors = {}, {}
    for name, value in fields.items():
        storage = value.untyped_storage()
        key = (value.device, value.dtype, storage.data_ptr(), storage.nbytes())
        if key not in storages:
            count = storage.nbytes() // value.element_size()
            flat = torch.as_strided(
                value.detach(), (count,), (1,), storage_offset=0
            )
            storages[key] = flat.to("cpu", copy=True)
        tensors[name] = torch.as_strided(
            storages[key],
            tuple(value.shape),
            tuple(value.stride()),
            storage_offset=value.storage_offset(),
        )
    return tensors, dict(
        unique_storage_bytes=sum(
            t.numel() * t.element_size() for t in storages.values()
        ),
        logical_tensor_bytes=sum(
            t.numel() * t.element_size() for t in fields.values()
        ),
        unique_storages=len(storages),
        tensor_fields=len(fields),
    )


def release_reference_payload(state):
    """Release restored CPU/mmap reference pages; keep the learning-state join."""
    if state.get("format") != FORMAT:
        raise ValueError("Cannot release an unknown async closure")
    state.pop("tensors", None)
    state["resident_payload_released"] = True
    return state.get("snapshot_memory", {}).get("unique_storage_bytes", 0)


def _synchronize(supply, execution_leases=()):
    for lease in execution_leases:
        for array in getattr(lease, "arrays", ()):
            array.block_until_ready()
        for event in getattr(lease, "events", ()) or ():
            event.synchronize()
        if not lease.ready():
            raise ValueError(
                "Cannot checkpoint unfinished executable consumers"
            )
    if torch.device(supply.device).type == "cuda":
        torch.cuda.synchronize(supply.device)


def _supported(supply):
    if supply.publication != "pages" or supply.ram_reuse != "off":
        raise ValueError(
            "Async restart currently requires pages with RAM reuse off"
        )
    from holomotion.src.data.reference.window_sampling import InfiniteRandomSampler

    if type(supply.cache._sampler) is not InfiniteRandomSampler:
        raise ValueError(
            "Async restart requires the deterministic native source sampler"
        )


def capture_reference_state(supply, *, execution_leases=()):
    """Snapshot between collection iterations; do not stop or reseed the run."""
    _supported(supply)
    pages = supply.pages
    pending = []
    # The checkpoint phase can pause the background resource gate. Never
    # join a packing future here: it may be waiting to enter that paused gate.
    # Its uncommitted pages will be rebuilt from the committed source cursor.
    prefix_complete = pages.future is None or pages.future.done()
    if pages.future is not None and prefix_complete:
        prepared, _blocked = pages.future.result()
        if prepared is not None:
            pending.extend(prepared.source_window_indices)
    if pages.installation is not None:
        if pending:
            raise ValueError(
                "Ambiguous concurrent page installation and packing"
            )
        pending.extend(pages.installation.reservation.source_windows)
    _synchronize(supply, execution_leases)
    if prefix_complete:
        with pages.queue._condition:
            for page, _charged, _bounds in pages.queue._pages:
                pending.extend(page.source_window_indices)
    events = deepcopy(supply._events)
    delivered = [
        i
        for event in events
        if event["phase"] == "admitted"
        for i in event["source_windows"]
    ]
    cursor = source_cursor(
        supply.cache._sampler.seed,
        supply.source.group_ranges,
        len(supply.dataset),
        len(delivered),
        pending,
    )
    if delivered != list(
        islice(
            _stream(cursor["groups"], cursor["length"], cursor["seed"]),
            len(delivered),
        )
    ):
        raise ValueError(
            "Admission history does not match deterministic source stream"
        )
    motion = supply.motion
    tensors, memory = _snapshot_tensors(_tensor_fields(motion))
    state = dict(
        format=FORMAT,
        semantics=dict(SEMANTICS),
        source=supply.source.summary(),
        source_contract=deepcopy(supply._source_contract),
        motion_type=type(motion).__module__ + "." + type(motion).__qualname__,
        tensors=tensors,
        snapshot_memory=memory,
        names=list(motion.names),
        owner=supply.owner.state_dict(),
        sampler_frame_to_bin=supply.sampler.frame_to_bin.detach().to(
            "cpu", copy=True
        ),
        live={key: token.generation for key, token in supply._live.items()},
        source_cursor=cursor,
        pending_prefix_observed=prefix_complete,
        events=events,
        tick_count=supply._tick_count,
        elapsed_s=time.monotonic() - supply._started,
        timing=deepcopy(supply._timing),
        fully_resident=supply._fully_resident,
        read_mask=np.frombuffer(supply._read_mask, dtype=np.uint8).copy(),
        publication=supply.publication,
        ram_reuse=supply.ram_reuse,
        page_preparation=supply.page_preparation,
        read_ahead=supply.read_ahead,
        motion_metadata={
            name: deepcopy(getattr(motion, name))
            for name in (
                "_loaded",
                "_halo_prefix",
                "_loaded_frames",
                "_consumed",
                "_admissions",
                "_written_ranges",
                "_storage_reuses",
                "_reported_group_counts",
                "_reported_unique",
            )
        },
        regions=[
            dict(
                tokens=[token.generation for token in r.tokens],
                retiring=r.retiring,
            )
            for r in pages.regions
        ],
        filling=pages.filling,
        rotation_pending=pages.rotation_pending,
        observations=deepcopy(pages.observations),
    )
    validate_reference_state(state, supply.source)
    return state


def validate_reference_state(state, source):
    """Fail closed for historical reporting-only reference summaries."""
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError(
            "Checkpoint lacks a versioned async resident/source-order closure"
        )
    if (
        state.get("semantics") != SEMANTICS
        or state.get("source") != source.summary()
    ):
        raise ValueError("Async restart source identity or semantics changed")
    if state.get("publication") != "pages" or state.get("ram_reuse") != "off":
        raise ValueError("Unsupported async restart publication")
    cursor = state["source_cursor"]
    actual = source_cursor(
        cursor["seed"],
        cursor["groups"],
        cursor["length"],
        cursor["committed"],
        cursor["pending_source_prefix"],
    )
    if (
        actual != cursor
        or cursor["groups"] != [tuple(p) for p in source.group_ranges]
        or cursor["length"] != len(source.dataset)
    ):
        raise ValueError("Async source cursor contract changed")
    owner = state["owner"]
    if (
        owner.get("format") != "supermimic_reference_banks_v1"
        or owner["source_metadata_identity"] != source.identity
    ):
        raise ValueError("Async owner identity changed")
    banks = owner["banks"]
    ids = {b["generation"] for b in banks}
    if (
        len(ids) != len(banks)
        or not ids
        or not set(owner["reset_generations"]) <= ids
        or not owner["reset_generations"]
        or owner["current"] not in owner["reset_generations"]
    ):
        raise ValueError("Invalid async owner generations")
    if type(owner["generation"]) is not int or owner["generation"] < max(ids):
        raise ValueError("Invalid async generation cursor")
    tensors = state["tensors"]
    required = {
        "_pack",
        "clip_id",
        "frame_bin",
        "clip_start",
        "clip_end",
        "clip_len",
        "bin_start",
        "bin_clip",
        "bin_global",
        "unique_reset_bins",
        "source_frame_start",
        "return_sampler_frame_bin",
        "reset_bin_mask",
    }
    if not required <= tensors.keys() or any(
        not isinstance(v, torch.Tensor) or v.device.type != "cpu"
        for v in tensors.values()
    ):
        raise ValueError("Missing CPU resident reference tensors")
    if (
        state["sampler_frame_to_bin"].shape
        != tensors["return_sampler_frame_bin"].shape
        or state["sampler_frame_to_bin"].dtype != torch.long
    ):
        raise ValueError("Invalid saved sampler frame mapping")
    for i, bank in enumerate(banks):
        f, stop, physical = (
            bank[k]
            for k in ("frame_start", "frame_stop", "physical_frame_stop")
        )
        b, bend, c, cend = (
            bank[k]
            for k in ("bin_start", "bin_stop", "clip_start", "clip_stop")
        )
        if not (
            0 <= f < physical
            and physical + owner["lookahead"] <= stop <= len(tensors["_pack"])
            and 0 <= b < bend <= len(tensors["bin_start"])
            and 0 <= c < cend <= len(tensors["clip_start"])
        ):
            raise ValueError("Invalid async resident range")
        if not bank.get("source_windows") or any(
            not 0 <= index < len(source.dataset)
            for index in bank["source_windows"]
        ):
            raise ValueError("Invalid resident source window")
        if not torch.equal(
            state["sampler_frame_to_bin"][f:stop],
            tensors["return_sampler_frame_bin"][f:stop],
        ):
            raise ValueError("Live sampler/reference frame alias mismatch")
        frame_cursor, bin_cursor = f, b
        for number, source_index in enumerate(bank["source_windows"]):
            length = source.dataset.windows[source_index].length
            begin, end = (
                int(source.prefix[source_index]),
                int(source.prefix[source_index + 1]),
            )
            expected = begin + (torch.arange(length) // 50).clamp(
                max=end - begin - 1
            )
            if not torch.equal(
                tensors["return_sampler_frame_bin"][
                    frame_cursor : frame_cursor + length
                ],
                expected,
            ):
                raise ValueError(
                    "Resident source descriptor/frame mapping mismatch"
                )
            if not torch.equal(
                tensors["bin_global"][bin_cursor : bin_cursor + end - begin],
                torch.arange(begin, end),
            ):
                raise ValueError(
                    "Resident source descriptor/bin mapping mismatch"
                )
            frame_cursor += length
            if number + 1 < len(bank["source_windows"]):
                frame_cursor += owner["lookahead"]
            bin_cursor += end - begin
        if frame_cursor != physical or bin_cursor != bend:
            raise ValueError("Resident source descriptor extent mismatch")
        if not torch.isfinite(tensors["_pack"][f:stop]).all():
            raise ValueError("Nonfinite live resident reference payload")
        for other in banks[:i]:
            if (
                f < other["frame_stop"]
                and other["frame_start"] < stop
                or b < other["bin_stop"]
                and other["bin_start"] < bend
                or c < other["clip_stop"]
                and other["clip_start"] < cend
            ):
                raise ValueError("Overlapping async resident ownership")
    expected_mask = torch.zeros_like(tensors["reset_bin_mask"])
    seen = set()
    by_generation = {bank["generation"]: bank for bank in banks}
    for generation in sorted(owner["reset_generations"], reverse=True):
        bank = by_generation[generation]
        cursor = bank["bin_start"]
        for index in bank["source_windows"]:
            count = int(source.prefix[index + 1] - source.prefix[index])
            expected_mask[cursor : cursor + count] = index not in seen
            seen.add(index)
            cursor += count
    if not torch.equal(expected_mask, tensors["reset_bin_mask"]):
        raise ValueError("Reset admission mask differs from owner generations")
    if set(state["live"].values()) != ids:
        raise ValueError("Live owner set differs from resident banks")
    region_ids = [i for r in state["regions"] for i in r["tokens"]]
    if (
        len(state["regions"]) != 2
        or set(region_ids) != ids
        or len(region_ids) != len(ids)
        or state["filling"] not in (0, 1)
    ):
        raise ValueError("Invalid async region/cohort ownership")


def prepare_resume_source(dataset, source, state):
    validate_reference_state(state, source)
    dataset._async_checkpoint_seed = state["source_cursor"]["seed"]
    dataset._async_checkpoint_offset = state["source_cursor"]["committed"]


def restore_reference_state(supply, state):
    """Initialize an empty target before physical resets or producer startup."""
    from holomotion.src.algo.supermimic.reference.reference_banks import ReferenceBank

    _supported(supply)
    validate_reference_state(state, supply.source)
    if (
        supply.owner._banks
        or supply._live
        or supply.pages.producer.thread is not None
    ):
        raise ValueError(
            "Async restart target must be empty and not collecting"
        )
    if state["source_contract"] != supply._source_contract or any(
        state[key] != getattr(supply, key)
        for key in ("page_preparation", "read_ahead")
    ):
        raise ValueError("Async source preparation contract changed")
    fields = _tensor_fields(supply.motion)
    if (
        fields.keys() != state["tensors"].keys()
        or type(supply.motion).__module__
        + "."
        + type(supply.motion).__qualname__
        != state["motion_type"]
    ):
        raise ValueError("Async reference tensor/class schema changed")
    for key, target in fields.items():
        value = state["tensors"][key]
        if value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(
                "Async resident tensor shape/dtype changed: " + key
            )
    if len(state["names"]) != len(supply.motion.names) or len(
        state["read_mask"]
    ) != len(supply._read_mask):
        raise ValueError("Async source/slot capacity changed")
    # All structural checks precede live mutation. Copies retain capture addresses.
    for key, target in fields.items():
        target.copy_(state["tensors"][key])
    supply.motion.names[:] = state["names"]
    for key, value in state["motion_metadata"].items():
        setattr(supply.motion, key, deepcopy(value))
    supply.motion._read_event = None
    supply.motion._final_sampled_coverage = None
    owner = supply.owner
    record = state["owner"]
    owner._banks = {
        b["generation"]: ReferenceBank(
            **dict(
                b,
                source_windows=tuple(b["source_windows"]),
                source_halos=tuple(map(tuple, b.get("source_halos", ()))),
                owners=(),
            )
        )
        for b in record["banks"]
    }
    owner._generation = record["generation"]
    owner.current = record["current"]
    owner._reset_banks = set(record["reset_generations"])
    owner._reservations.clear()
    owner._probes.clear()
    owner._group_probes.clear()
    supply._live = {
        key: owner._banks[generation]
        for key, generation in state["live"].items()
    }
    supply.sampler.frame_to_bin.copy_(state["sampler_frame_to_bin"])
    supply._events = deepcopy(state["events"])
    supply._tick_count = state["tick_count"]
    supply._timing = deepcopy(state["timing"])
    supply._started = time.monotonic() - state["elapsed_s"]
    supply._fully_resident = state["fully_resident"]
    np.maximum(
        np.frombuffer(supply._read_mask, dtype=np.uint8),
        state["read_mask"],
        out=np.frombuffer(supply._read_mask, dtype=np.uint8),
    )
    pages = supply.pages
    for index, saved in enumerate(state["regions"]):
        region = pages._empty_region(index)
        region.tokens = [owner._banks[g] for g in saved["tokens"]]
        region.retiring = saved["retiring"]
        if region.tokens:
            region.frame = max(t.frame_stop for t in region.tokens)
            region.bins = max(t.bin_stop for t in region.tokens)
            region.clips = max(t.clip_stop for t in region.tokens)
        pages.regions[index] = region
    pages.filling = state["filling"]
    pages.rotation_pending = state["rotation_pending"]
    pages.observations = deepcopy(state["observations"])
    pages.mask_host.copy_(supply.motion.reset_bin_mask.cpu())
    pages.mask_pending = False
    if not supply._fully_resident:
        page = (
            pages.reader.prepare(supply.cache.current_batch)
            if pages.reader is not None
            else __import__(
                "holomotion.src.algo.supermimic.reference.reference_pages",
                fromlist=["take_prepared_page"],
            ).take_prepared_page(supply.cache.current_batch)
        )
        expected = next(
            islice(
                _stream(
                    state["source_cursor"]["groups"],
                    len(supply.dataset),
                    state["source_cursor"]["seed"],
                ),
                state["source_cursor"]["committed"],
                None,
            )
        )
        if tuple(page.source_window_indices) != (expected,):
            raise ValueError(
                "Resumed source bootstrap skipped or repeated a page"
            )
        if not pages.queue.put(page):
            raise ValueError("Cannot stage first resumed source page")
    supply._async_checkpoint_restored = dict(
        format=FORMAT,
        source_metadata_identity=supply.source.identity,
        committed_source_pages=state["source_cursor"]["committed"],
        semantics=dict(SEMANTICS),
    )


def validate_learning_closure(bundle):
    """Check the serialized join before changing a target learning state."""
    state = bundle.get("async_reference_resume")
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError(
            "Async checkpoint has only a supply summary; resident/source-order closure is required"
        )
    mapping = bundle.get("return_sampler", {}).get("frame_to_bin")
    if mapping is None or not torch.equal(
        mapping.cpu(), state["sampler_frame_to_bin"]
    ):
        raise ValueError("Checkpoint sampler/resident mapping join changed")
    replay = bundle["replay"]
    frames = replay["data"]["f"]
    mask = replay.get(
        "sample_valid", torch.ones_like(frames, dtype=torch.bool)
    )
    if mask.shape != frames.shape or mask.dtype != torch.bool:
        raise ValueError("Invalid restored replay validity shape")
    valid = frames[mask]
    covered = torch.zeros_like(valid, dtype=torch.bool)
    for bank in state["owner"]["banks"]:
        covered |= (valid >= bank["frame_start"]) & (
            valid < bank["physical_frame_stop"]
        )
    if not covered.all():
        raise ValueError("Restored valid Replay.f has no resident owner")
    return state
