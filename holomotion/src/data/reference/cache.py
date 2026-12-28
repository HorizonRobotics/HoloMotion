# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.


from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from loguru import logger
from tabulate import tabulate
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler
from tqdm import tqdm

from holomotion.src.data.reference.sampling.source_adaptive import (
    FixedSourceWeights,
    SourceAdaptiveConfig,
    SourceAdaptiveInfiniteSampler,
    SourceAdaptiveWeights,
)
from holomotion.src.data.reference.types import (
    ClipBatch,
    MotionClipSample,
)
from holomotion.src.utils.background_io import lower_background_io_priority

Tensor = torch.Tensor
from holomotion.src.data.reference.window_sampling import InfiniteDistributedSampler
from holomotion.src.data.reference.window_sampling import InfiniteRandomSampler
from holomotion.src.data.reference.window_sampling import PrioritizedInfiniteSampler
from holomotion.src.data.reference.window_sampling import WeightedBinInfiniteSampler
from holomotion.src.data.reference.window_sampling import _configure_source_baseline
from holomotion.src.data.reference.window_sampling import _configure_weighted_bins
from holomotion.src.data.reference.window_sampling import _source_adaptive_identity
from holomotion.src.data.reference.window_sampling import _weighted_bin_motion_key
from holomotion.src.data.reference.dataset import Hdf5RootDofDataset

def _cache_collate_fn(
    samples: List[MotionClipSample],
    mode: str,
    batch_size: int,
    excluded_tensor_names: Optional[Sequence[str]] = None,
    packed: bool = False,
    post_collate: Optional[Callable[[ClipBatch], ClipBatch]] = None,
) -> ClipBatch:
    """Collate function for motion cache DataLoader (supports validation padding)."""
    if excluded_tensor_names:
        excluded = set(excluded_tensor_names)
        for sample in samples:
            for tensor_name in excluded:
                sample.tensors.pop(tensor_name, None)
    if mode == "val" and batch_size > len(samples) and len(samples) > 0:
        extra = batch_size - len(samples)
        gen = torch.Generator()
        idx = torch.randint(0, len(samples), size=(extra,), generator=gen)
        padded = list(samples)
        for i in idx.tolist():
            padded.append(samples[i])
        batch = ClipBatch.collate_fn(padded)
    else:
        batch = (
            ClipBatch.collate_packed(samples)
            if packed
            else ClipBatch.collate_fn(samples)
        )
    if post_collate is not None:
        batch = post_collate(batch)
        if not isinstance(batch, ClipBatch):
            raise TypeError(
                "CPU post-collate transform must return a ClipBatch"
            )
    return batch


def _cpu_only_dataloader_worker_init_fn(
    worker_id: int, *, background_io: bool = False
) -> None:
    """Keep cache workers lightweight without mutating CUDA visibility."""
    del worker_id
    torch.set_num_threads(1)
    if background_io:
        state = lower_background_io_priority(allow_process_main=True)
        torch.utils.data.get_worker_info().dataset._background_io_state = state


class _ContinuingBatchSampler(Sampler[list[int]]):
    """Continue the same batch iterator after caller-side bootstrap."""

    def __init__(self, batches):
        self.batches, self.iterator = batches, iter(batches)

    def __iter__(self):
        return self.iterator

    def __len__(self):
        return len(self.batches)


class _InitialBatchSampler(Sampler[list[int]]):
    """Keep source order, but expose a smaller first training batch."""

    def __init__(self, sampler, first_size, batch_size):
        self.sampler = sampler
        self.first_size = first_size
        self.batch_size = batch_size

    def __iter__(self):
        batch = []
        size = self.first_size
        for index in self.sampler:
            batch.append(index)
            if len(batch) == size:
                yield batch
                batch = []
                size = self.batch_size
        if batch:
            yield batch

    def __len__(self):
        n = len(self.sampler)
        return (
            0
            if not n
            else 1 + math.ceil(max(0, n - self.first_size) / self.batch_size)
        )


class _FrameBudgetBatchSampler(Sampler[list[int]]):
    """Preserve source order and whole clips within a bounded frame budget.

    A singleton first batch can start the consumer immediately. Remaining
    batches stop at either the real-frame budget or the clip-count bound;
    no source index is skipped, truncated or permanently excluded.
    """

    def __init__(self, sampler, windows, frame_budget, max_clips, first_size):
        if frame_budget < max(w.length for w in windows):
            raise ValueError(
                "Frame budget must fit every complete source clip"
            )
        self.sampler, self.windows = sampler, windows
        self.frame_budget, self.max_clips = frame_budget, max_clips
        self.first_size = first_size

    def __iter__(self):
        batch, frames = [], 0
        limit = self.first_size or self.max_clips
        for index in self.sampler:
            length = self.windows[index].length
            if batch and frames + length > self.frame_budget:
                yield batch
                batch, frames, limit = [], 0, self.max_clips
            batch.append(index)
            frames += length
            if len(batch) == limit:
                yield batch
                batch, frames, limit = [], 0, self.max_clips
        if batch:
            yield batch


class MotionClipBatchCache:
    """Double-buffered motion cache for RL training and evaluation."""

    @staticmethod
    def _infer_cuda_device_index() -> int:
        device_count = int(torch.cuda.device_count())
        local_rank_env = os.environ.get("LOCAL_RANK")
        if local_rank_env is not None:
            local_rank = int(local_rank_env)
            if 0 <= local_rank < device_count:
                return local_rank
        return int(torch.cuda.current_device())

    @classmethod
    def _normalize_stage_device(
        cls, stage_device: Optional[object]
    ) -> Optional[torch.device]:
        if stage_device is None:
            return None

        if isinstance(stage_device, torch.device):
            if stage_device.type == "cpu":
                return None
            if stage_device.type != "cuda":
                raise ValueError(
                    f"Unsupported stage_device type: {stage_device.type}"
                )
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "stage_device requested CUDA but CUDA is not available"
                )
            if stage_device.index is not None:
                return stage_device
            return torch.device("cuda", cls._infer_cuda_device_index())

        if isinstance(stage_device, str):
            stage_device_str = stage_device.strip().lower()
            if stage_device_str in ("none", "cpu"):
                return None
            if stage_device_str == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "stage_device requested CUDA but CUDA is not available"
                    )
                return torch.device("cuda", cls._infer_cuda_device_index())
            if stage_device_str.startswith("cuda:"):
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "stage_device requested CUDA but CUDA is not available"
                    )
                return torch.device(stage_device_str)
            raise ValueError(
                f"Unsupported stage_device string: {stage_device}"
            )

        raise TypeError(
            f"Unsupported stage_device value type: {type(stage_device)}"
        )

    def __init__(
        self,
        train_dataset: Dataset[MotionClipSample],
        *,
        val_dataset: Optional[Dataset[MotionClipSample]] = None,
        batch_size: int,
        stage_device: Optional[torch.device] = None,
        num_workers: int = 4,
        prefetch_factor: int = 2,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        sampler_rank: int = 0,
        sampler_world_size: int = 1,
        allowed_prefixes: Optional[Sequence[str]] = None,
        excluded_tensor_names: Optional[Sequence[str]] = None,
        swap_interval_steps: Optional[int] = None,
        force_timeout_on_swap: bool = True,
        stage_on_swap_only: bool = False,
        batch_progress_bar: bool = False,
        seed: Optional[int] = None,
        loader_timeout: float = 0.0,
        asynchronous_refill: bool = False,
        initial_batch_size: Optional[int] = None,
        packed_batches: bool = False,
        frame_budget: Optional[int] = None,
        bootstrap_on_caller: bool = False,
        initial_prepared_batch=None,
        bootstrap_refill_batches: int = 0,
        post_collate: Optional[Callable[[ClipBatch], ClipBatch]] = None,
        background_io: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if float(loader_timeout) < 0.0:
            raise ValueError("loader_timeout must be >= 0")

        if initial_batch_size is not None and (
            not asynchronous_refill
            or type(initial_batch_size) is not int
            or not 1 <= initial_batch_size <= batch_size
        ):
            raise ValueError(
                "initial_batch_size requires asynchronous refill "
                "and 1 <= size <= batch_size"
            )
        if asynchronous_refill and stage_on_swap_only:
            raise ValueError(
                "Asynchronous refill stages before promotion, not on swap"
            )
        if type(bootstrap_on_caller) is not bool or (
            bootstrap_on_caller
            and (
                not asynchronous_refill
                or initial_batch_size != 1
                or pin_memory
            )
        ):
            raise ValueError(
                "bootstrap_on_caller requires an unpinned asynchronous "
                "CPU cache with initial_batch_size=1"
            )
        self._asynchronous_refill = bool(asynchronous_refill)
        self._initial_batch_size = initial_batch_size
        if (
            type(bootstrap_refill_batches) is not int
            or bootstrap_refill_batches < 0
        ):
            raise ValueError("Expected a nonnegative bootstrap refill count")
        if bootstrap_refill_batches and not bootstrap_on_caller:
            raise ValueError("Direct startup refill requires bootstrap_on_caller")
        self._bootstrap_refill_batches = bootstrap_refill_batches
        self._bootstrap_on_caller = bootstrap_on_caller
        if initial_prepared_batch is not None and not bootstrap_on_caller:
            raise ValueError("Prepared bootstrap requires caller bootstrap")
        self._initial_prepared_batch = initial_prepared_batch
        if type(background_io) is not bool:
            raise ValueError("background_io must be a boolean")
        self._background_io = background_io
        self._owner_thread = threading.get_native_id()
        self._refill_priority = None
        self._bootstrap_batches = None
        if frame_budget is not None and (
            type(frame_budget) is not int
            or frame_budget <= 0
            or not asynchronous_refill
            or not packed_batches
        ):
            raise ValueError(
                "frame_budget requires positive packed asynchronous batches"
            )
        self._packed_batches = bool(packed_batches)
        self._frame_budget = frame_budget
        self._refill_executor = None
        self._refill_future = None
        self._current_source = None
        self._async_readiness_misses = 0

        validation_candidate = val_dataset if val_dataset is not None else train_dataset
        mirror = getattr(validation_candidate, "reference_mirror", None)
        if (isinstance(validation_candidate, Hdf5RootDofDataset)
                and mirror is not None and mirror.config.enabled):
            val_dataset = validation_candidate.unaugmented_view()
        self._datasets = {
            "train": train_dataset,
            "val": val_dataset if val_dataset is not None else train_dataset,
        }
        self._mode = "train"
        self._seed = (
            int(seed) if seed is not None else int(time.time_ns() & 0x7FFFFFFF)
        )
        self._stage_device = self._normalize_stage_device(stage_device)
        if post_collate is not None and (
            not callable(post_collate)
            or self._stage_device is not None
            or pin_memory
        ):
            raise ValueError(
                "post_collate requires a callable, unpinned CPU cache"
            )
        self._post_collate = post_collate
        if bootstrap_on_caller and self._stage_device is not None:
            raise ValueError("bootstrap_on_caller requires a CPU cache")
        self._sampler_rank = int(sampler_rank)
        self._sampler_world_size = int(max(1, sampler_world_size))
        self._batch_size = int(batch_size)
        self._allowed_prefixes: Optional[Tuple[str, ...]] = (
            tuple(allowed_prefixes) if allowed_prefixes is not None else None
        )
        self._excluded_tensor_names: Tuple[str, ...] = tuple(
            str(name) for name in (excluded_tensor_names or ())
        )

        # If enabled, keep the prefetched batch on CPU (FK on CPU) and stage to GPU
        # only during cache swapping (advance).
        self._stage_on_swap_only = bool(stage_on_swap_only)
        self._batch_progress_bar = bool(batch_progress_bar)
        self._loader_timeout = float(loader_timeout)
        self.force_timeout_on_swap = bool(force_timeout_on_swap)
        self._batch_progress_counter: Optional[mp.Value] = None
        if self._should_use_batch_progress():
            ctx = mp.get_context("spawn")
            self._batch_progress_counter = ctx.Value("i", 0)

        self.swap_interval_steps = (
            swap_interval_steps
            if swap_interval_steps is not None
            else train_dataset.max_frame_length
        )

        self._num_workers = int(max(0, num_workers))
        self._prefetch_factor = (
            prefetch_factor if prefetch_factor is not None else None
        )
        self._pin_memory = bool(pin_memory)
        self._persistent_workers = bool(persistent_workers and num_workers > 0)

        self._dataloader: Optional[DataLoader] = None
        self._sampler: Optional[Sampler[int]] = None
        self._iterator: Optional[Iterator[ClipBatch]] = None

        self._current_batch: Optional[ClipBatch] = None
        self._next_batch: Optional[ClipBatch] = None
        self._swap_index = 0

        self._effective_batch_size: Optional[int] = None
        self._num_batches: Optional[int] = None

        # Weighted-bin sampling state
        self._weighted_bin_enabled: bool = False
        self._weighted_bin_bins: Optional[List[List[int]]] = None
        self._weighted_bin_ratios: Optional[List[float]] = None
        self._weighted_bin_specs: Optional[List[Dict[str, Any]]] = None
        self._cache_curriculum_enabled: bool = False
        self._cache_curriculum_cfg: Dict[str, Any] = {}
        self._cache_curriculum_sampler: Optional[
            PrioritizedInfiniteSampler
        ] = None
        self._cache_curriculum_dump_enabled: bool = False
        self._cache_curriculum_dump_every_swaps: int = 10
        self._cache_curriculum_dump_chunk_size: int = 4096
        self._cache_curriculum_dump_dir: Path = Path(
            "cache_curriculum_window_scores"
        )
        self._cache_curriculum_last_dump_swap: int = -1
        # Opt-in fixed source-budget sampling state.
        self._source_fixed: Optional[FixedSourceWeights] = None
        self._source_adaptive: Optional[SourceAdaptiveWeights] = None
        self._source_names: Tuple[str, ...] = ()
        self._source_window_indices: Tuple[Tensor, ...] = ()
        self._source_base_probabilities: Optional[Tensor] = None
        self._window_to_source: Optional[Tensor] = None
        self._window_to_source_device: Dict[torch.device, Tensor] = {}

        # Async GPU staging helpers
        self._copy_stream = None
        self._pending_ready_event = None
        self._current_ready_event = None
        self._next_ready_event = None

        self._build_dataloader()
        if (
            self._stage_device is not None
            and self._stage_device.type == "cuda"
        ):
            self._copy_stream = torch.cuda.Stream(device=self._stage_device)
        self._prime_buffers()

    @property
    def current_batch(self) -> ClipBatch:
        assert self._current_batch is not None
        if (
            getattr(self, "_asynchronous_refill", False)
            and self._stage_device is not None
        ):
            stream = torch.cuda.current_stream(self._stage_device)
            # Copy-stream allocations must survive later consumer-stream work.
            batch = self._current_batch
            for tensor in (
                *batch.tensors.values(),
                batch.lengths,
                batch.window_indices,
                *(
                    ()
                    if batch.frame_offsets is None
                    else (batch.frame_offsets,)
                ),
            ):
                if tensor.is_cuda:
                    tensor.record_stream(stream)
        return self._current_batch

    @property
    def max_frame_length(self) -> int:
        return self.current_batch.max_frame_length

    @property
    def clip_count(self) -> int:
        return self.current_batch.lengths.shape[0]

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def swap_index(self) -> int:
        return self._swap_index

    @property
    def num_batches(self) -> int:
        if self._num_batches is None:
            raise RuntimeError("DataLoader is not initialised")
        return int(self._num_batches)

    def set_mode(self, mode: str) -> None:
        if mode == self._mode:
            return
        if mode not in self._datasets:
            raise ValueError(f"Unknown cache mode: {mode}")
        self._mode = mode
        self._build_dataloader()
        self._prime_buffers()

    def set_seed(self, seed: int, *, reinitialize: bool = True) -> None:
        self._seed = int(seed)
        if reinitialize:
            self._build_dataloader()
            self._prime_buffers()

    def try_advance(self) -> bool:
        """Promote a ready batch; keep current data when I/O or copies lag.

        No request is skipped or redrawn. Callers must retain old reference
        storage until live trajectories and replay stop referring to it.
        This interface does not authorize overwriting their allocations.
        """
        if not self._asynchronous_refill:
            raise RuntimeError("try_advance requires asynchronous_refill=True")
        future = self._refill_future
        if future is None:
            raise RuntimeError("Asynchronous cache is closed")
        if not future.done():
            self._async_readiness_misses += 1
            return False
        batch, event, source = future.result()
        if event is not None and not event.query():
            self._async_readiness_misses += 1
            return False
        self._current_batch = batch
        self._current_ready_event = event
        self._current_source = source
        self._swap_index += 1
        self._refill_future = self._refill_executor.submit(
            self._prepare_refill
        )
        return True

    def asynchronous_status(self) -> dict:
        """Observe pending I/O without synchronizing a CUDA stream."""
        future = self._refill_future
        return dict(
            enabled=self._asynchronous_refill,
            current_clips=self.clip_count,
            completed_promotions=self._swap_index,
            not_ready_polls=self._async_readiness_misses,
            loader_result_ready=future is not None and future.done(),
            refill_priority=self._refill_priority,
        )

    def _prepare_refill(self):
        if (
            self._background_io
            and self._refill_priority is None
            and threading.get_native_id() != self._owner_thread
        ):
            self._refill_priority = lower_background_io_priority()
            self._datasets[self._mode]._background_io_state = (
                self._refill_priority
            )
        if self._bootstrap_on_caller:
            with torch.device("cpu"):
                source = self._load_next_batch()
        else:
            source = self._load_next_batch()
        batch = self._stage_batch(source, record_event=True)
        event = self._pending_ready_event
        self._pending_ready_event = None
        # Keep pinned producer allocations alive until their copy completes.
        return batch, event, source

    def _stop_refill(self):
        executor = getattr(self, "_refill_executor", None)
        future = getattr(self, "_refill_future", None)
        if executor is not None:
            # Lifecycle operations may wait; training polls never do.
            if future is not None:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            if future is not None and not future.cancelled():
                error = future.exception()
                if error is None:
                    _, event, _ = future.result()
                    if event is not None:
                        event.synchronize()
        event = getattr(self, "_current_ready_event", None)
        if getattr(self, "_asynchronous_refill", False) and event is not None:
            event.synchronize()
        self._refill_executor = None
        self._refill_future = None
        self._current_source = None

    def advance(self) -> None:
        if self._asynchronous_refill:
            raise RuntimeError(
                "Use try_advance for a nonblocking asynchronous cache"
            )
        if self._stage_on_swap_only:
            if self._next_batch is None:
                self._next_batch = self._fetch_next_batch()
            old_current = self._current_batch
            self._current_batch = None
            del old_current
            # Stage the prefetched CPU batch to GPU only at swap time.
            try:
                staged = self._stage_batch_blocking(self._next_batch)
            except torch.cuda.OutOfMemoryError:
                if (
                    self._stage_device is None
                    or self._stage_device.type != "cuda"
                ):
                    raise
                torch.cuda.empty_cache()
                staged = self._stage_batch_blocking(self._next_batch)
            self._current_batch = staged
            self._next_batch = self._fetch_next_batch()
            self._swap_index += 1
            return

        if self._next_batch is None:
            self._next_batch = self._fetch_next_batch()
        # Ensure asynchronous staging finished before swapping in next batch
        if (
            self._next_ready_event is not None
            and self._stage_device is not None
            and self._stage_device.type == "cuda"
        ):
            torch.cuda.current_stream(self._stage_device).wait_event(
                self._next_ready_event
            )
        self._current_batch = self._next_batch
        self._next_batch = self._fetch_next_batch()
        self._swap_index += 1

    # -------------------------
    # Weighted-bin configuration
    # -------------------------
    def enable_weighted_bin_sampling(
        self, cfg: Optional[Dict[str, Any]] = None
    ) -> None:
        """Enable regex-based weighted-bin sampling over manifest motion keys.

        Prefer ``dataset_ratios`` to classify clips by their manifest's
        ``train_*``/``eval_*`` directory. ``bin_regex_patterns`` (or the legacy
        name ``bin_regrex_patterns``) remains available for clip-level matching.
        Each generated or explicit pattern provides:

        - ``regex`` (or ``regrex``): Python regular expression applied to the
          manifest clip key (e.g., ``AMASS_.*``, ``VR_pico_.*``).
        - ``ratio``: Target sampling ratio in [0, 1].

        The sum of explicit bin ratios must be <= 1.0. Any remaining mass is
        assigned to an implicit ``others`` bin that collects all clips not
        matched by any regex.
        """
        cfg_local: Dict[str, Any] = dict(cfg or {})
        if self._cache_curriculum_enabled:
            raise ValueError(
                "weighted-bin and cache curriculum sampling cannot be enabled together."
            )
        if self.source_sampling_enabled:
            raise ValueError(
                "fixed-source and weighted-bin samplers are mutually exclusive"
            )

        dataset = self._datasets.get("train")
        if dataset is None:
            raise ValueError(
                "Weighted-bin sampling requires a training dataset"
            )

        # Collect manifest-level motion keys for all windows in order
        window_keys: List[str] = []
        for window in dataset.windows:
            motion_key = getattr(window, "raw_motion_key", None)
            if motion_key is None:
                full_key = getattr(window, "motion_key", "")
                if "__start_" in full_key:
                    motion_key = full_key.split("__start_", 1)[0]
                else:
                    motion_key = full_key
            clip_metadata = dataset.clips.get(motion_key, {})
            window_keys.append(
                _weighted_bin_motion_key(motion_key, clip_metadata)
            )

        bin_indices, all_ratios, specs = _configure_weighted_bins(
            keys=window_keys,
            cfg=cfg_local,
            batch_size_for_log=int(self._batch_size),
        )

        # Log summary in terms of windows
        table_rows = []
        for item in specs:
            table_rows.append(
                [
                    item["name"],
                    item["regex"],
                    f"{item['ratio']:.4f}",
                    int(item["count"]),
                    f"{item['dataset_fraction']:.4f}",
                    f"{item['batch_fraction']:.4f}",
                ]
            )
        headers = [
            "bin",
            "regex",
            "final_ratio",
            "num_windows",
            "dataset_fraction",
            "batch_fraction",
        ]
        logger.info(
            "Motion cache weighted-bin sampling configured:\n"
            + tabulate(table_rows, headers=headers, tablefmt="simple_outline")
        )

        # Activate weighted-bin sampling and rebuild dataloader/cache
        self._weighted_bin_enabled = True
        self._weighted_bin_bins = bin_indices
        self._weighted_bin_ratios = all_ratios
        self._weighted_bin_specs = specs
        self._build_dataloader()
        self._prime_buffers()

    @property
    def source_sampling_enabled(self) -> bool:
        return self.source_sampling_controller is not None

    @property
    def source_sampling_controller(
        self,
    ) -> Optional[FixedSourceWeights | SourceAdaptiveWeights]:
        return (
            self._source_adaptive
            if self._source_adaptive is not None
            else self._source_fixed
        )

    @property
    def adaptive_sampling_enabled(self) -> bool:
        return self._source_adaptive is not None

    @property
    def adaptive_sampling_kind(self) -> Optional[str]:
        return "source_adaptive" if self.adaptive_sampling_enabled else None

    @property
    def adaptive_controller(self) -> Optional[SourceAdaptiveWeights]:
        return self._source_adaptive

    def adaptive_sampling_state_dict(self) -> Optional[Dict[str, Any]]:
        if self._source_adaptive is None:
            return None
        return self._source_adaptive.state_dict()

    def load_adaptive_sampling_state_dict(
        self, state: Mapping[str, Any]
    ) -> None:
        if self._source_adaptive is None:
            raise ValueError(
                "Checkpoint has source-adaptive state but it is disabled"
            )
        self._source_adaptive.load_state_dict(state)

    def adaptive_sampling_metrics(self) -> Optional[Dict[str, float]]:
        if self._source_adaptive is None or self._mode != "train":
            return None
        return self._source_adaptive.metrics()

    def source_sampling_metrics(self) -> Optional[Dict[str, float]]:
        if not self.source_sampling_enabled or self._mode != "train":
            return None
        result = self.source_sampling_controller.metrics()
        result["source_adaptive_enabled"] = float(
            self.adaptive_sampling_enabled
        )
        return result

    def _configure_source_contract(
        self,
        dataset: Any,
        source_probabilities: Mapping[str, float],
        group_by: str,
    ) -> List[float]:
        names, groups, probabilities = _configure_source_baseline(
            dataset, source_probabilities, group_by=group_by
        )
        self._source_names = tuple(names)
        self._source_window_indices = tuple(
            torch.tensor(group, dtype=torch.long) for group in groups
        )
        self._source_base_probabilities = torch.tensor(
            probabilities, dtype=torch.float64
        )
        self._window_to_source_device.clear()
        self._window_to_source = torch.full(
            (len(dataset),), -1, dtype=torch.long
        )
        for source_index, indices in enumerate(self._source_window_indices):
            self._window_to_source[indices] = source_index
        if bool((self._window_to_source < 0).any()):
            raise RuntimeError("Source contract omitted training windows")
        return probabilities

    def enable_source_fixed_sampling(
        self,
        *,
        source_probabilities: Mapping[str, float],
        group_by: str = "source_id",
    ) -> None:
        """Draw source probabilities, then sample windows uniformly."""
        if (
            self._weighted_bin_enabled
            or self._cache_curriculum_enabled
            or self._source_adaptive is not None
        ):
            raise ValueError(
                "fixed-source, weighted-bin and curriculum samplers are "
                "mutually exclusive"
            )
        dataset = self._datasets.get("train")
        if dataset is None:
            raise ValueError("Source sampling requires a training dataset")
        self._configure_source_contract(
            dataset, source_probabilities, group_by
        )
        self._source_fixed = FixedSourceWeights(
            size=len(dataset),
            source_names=self._source_names,
            source_window_indices=self._source_window_indices,
            base_probabilities=self._source_base_probabilities,
        )
        logger.info(
            "SOURCE_FIXED: {} sources, stochastic with-replacement draws",
            len(self._source_names),
        )
        self._build_dataloader()
        self._prime_buffers()

    def enable_source_adaptive_sampling(
        self,
        *,
        source_probabilities: Mapping[str, float],
        source_adaptive_cfg: Mapping[str, Any],
        group_by: str = "source_id",
    ) -> None:
        """Enable bounded source/window adaptation over a fixed baseline."""
        if (
            self._weighted_bin_enabled
            or self._cache_curriculum_enabled
            or self.source_sampling_enabled
        ):
            raise ValueError(
                "source-adaptive, fixed-source, weighted-bin and curriculum "
                "samplers are mutually exclusive"
            )
        config = SourceAdaptiveConfig.parse(source_adaptive_cfg)
        if config is None:
            raise ValueError("source_adaptive.enabled=true is required")
        if group_by != config.group_by:
            raise ValueError(
                "source_adaptive.group_by and source_sampling.group_by differ"
            )
        dataset = self._datasets.get("train")
        if dataset is None:
            raise ValueError("Source sampling requires a training dataset")
        probabilities = self._configure_source_contract(
            dataset, source_probabilities, group_by
        )
        identity = _source_adaptive_identity(
            dataset,
            group_by=group_by,
            source_names=self._source_names,
            source_window_indices=self._source_window_indices,
            base_probabilities=probabilities,
            config=config,
            cache_size=self._batch_size,
        )
        self._source_adaptive = SourceAdaptiveWeights(
            size=len(dataset),
            source_names=self._source_names,
            source_window_indices=self._source_window_indices,
            base_probabilities=self._source_base_probabilities,
            config=config,
            identity=identity,
        )
        logger.info(
            "SOURCE_ADAPTIVE: {} sources, identity={}",
            len(self._source_names),
            identity,
        )
        self._build_dataloader()
        self._prime_buffers()

    @property
    def source_names(self) -> Tuple[str, ...]:
        return self._source_names

    def source_base_probabilities(self, device=None) -> Tensor:
        if self._source_base_probabilities is None:
            raise RuntimeError("Source contract is not configured")
        return self._source_base_probabilities.to(device=device)

    def source_upper_probabilities(
        self, upper_multiplier: float, device=None
    ) -> Tensor:
        if (
            isinstance(upper_multiplier, bool)
            or not math.isfinite(float(upper_multiplier))
            or float(upper_multiplier) < 1.0
        ):
            raise ValueError("Source upper multiplier must be finite and >= 1")
        return torch.clamp(
            self.source_base_probabilities(device=device)
            * float(upper_multiplier),
            max=1.0,
        )

    def source_indices_for_indices(self, clip_indices: Tensor) -> Tensor:
        if self._window_to_source is None:
            raise RuntimeError("Source contract is not configured")
        window_indices = self.window_indices_for_indices(clip_indices)
        if window_indices.device.type == "cpu":
            lookup = self._window_to_source
        else:
            lookup = self._window_to_source_device.get(window_indices.device)
            if lookup is None:
                lookup = self._window_to_source.to(window_indices.device)
                self._window_to_source_device[window_indices.device] = lookup
        return lookup[window_indices]

    def enable_cache_curriculum_sampling(
        self, cfg: Optional[Dict[str, Any]] = None
    ) -> None:
        if self._weighted_bin_enabled:
            raise ValueError(
                "cache curriculum and weighted-bin sampling cannot be enabled together."
            )
        if self.source_sampling_enabled:
            raise ValueError(
                "fixed-source and curriculum samplers are mutually exclusive"
            )
        self._cache_curriculum_enabled = True
        self._cache_curriculum_cfg = dict(cfg or {})
        self._cache_curriculum_dump_enabled = bool(
            self._cache_curriculum_cfg.get(
                "dump_whole_window_scores_json", True
            )
        )
        self._cache_curriculum_dump_every_swaps = max(
            1,
            int(
                self._cache_curriculum_cfg.get(
                    "dump_whole_window_scores_every_swaps", 10
                )
            ),
        )
        self._cache_curriculum_dump_chunk_size = max(
            1,
            int(
                self._cache_curriculum_cfg.get(
                    "dump_whole_window_scores_chunk_size", 4096
                )
            ),
        )
        self._cache_curriculum_dump_dir = Path(
            str(
                self._cache_curriculum_cfg.get(
                    "dump_whole_window_scores_dir",
                    "cache_curriculum_window_scores",
                )
            )
        )
        self._cache_curriculum_last_dump_swap = -1
        self._prepare_cache_curriculum_dump_dir(
            self._cache_curriculum_dump_dir,
            reason="enabled",
        )
        self._build_dataloader()
        self._prime_buffers()

    def _prepare_cache_curriculum_dump_dir(
        self, dump_dir: Path, *, reason: str
    ) -> None:
        self._cache_curriculum_dump_dir = Path(str(dump_dir))
        if not self._cache_curriculum_dump_enabled:
            return
        self._cache_curriculum_dump_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Cache curriculum whole-window score dump "
            f"{reason}: dir={self._cache_curriculum_dump_dir}, "
            f"every_swaps={self._cache_curriculum_dump_every_swaps}, "
            f"rank={self._sampler_rank}"
        )

    def set_cache_curriculum_dump_dir(self, dump_dir: str) -> None:
        self._prepare_cache_curriculum_dump_dir(
            Path(str(dump_dir)),
            reason="directory set",
        )

    def update_cache_curriculum(
        self,
        *,
        window_indices: Tensor,
        mpkpe_signal_means: Tensor,
        completion_rate_means: Tensor,
        counts: Tensor,
        swap_index: int,
    ) -> bool:
        if self._cache_curriculum_sampler is None:
            return False
        updated = (
            self._cache_curriculum_sampler.maybe_update_from_observations(
                window_indices=window_indices,
                mpkpe_signal_means=mpkpe_signal_means,
                completion_rate_means=completion_rate_means,
                counts=counts,
                swap_index=swap_index,
            )
        )
        if updated:
            self._refresh_prefetched_batch()
        self._maybe_dump_cache_curriculum_scores_json(swap_index=swap_index)
        return updated

    def _refresh_prefetched_batch(self) -> None:
        if self._next_batch is None:
            return
        self._next_batch = self._fetch_next_batch()

    def _maybe_dump_cache_curriculum_scores_json(
        self, *, swap_index: int
    ) -> None:
        if not self._cache_curriculum_dump_enabled:
            return
        if self._cache_curriculum_sampler is None:
            return

        swap_idx = int(swap_index)
        if swap_idx <= 0:
            return
        if swap_idx % self._cache_curriculum_dump_every_swaps != 0:
            return
        if self._cache_curriculum_last_dump_swap == swap_idx:
            return

        dataset = self._datasets["train"]
        ds_len = int(len(dataset))
        if ds_len <= 0:
            return

        self._cache_curriculum_dump_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._cache_curriculum_dump_dir / (
            "whole_window_scores_"
            f"rank_{self._sampler_rank:04d}_swap_{swap_idx:06d}.json"
        )
        sampler_version = int(self._cache_curriculum_sampler.state_version)
        windows = dataset.windows
        score_values: List[float] = []
        completion_values: List[float] = []
        rel_improve_values: List[float] = []
        selection_count_values: List[int] = []
        seen_values: List[bool] = []
        in_pool_values: List[bool] = []
        chunk_size = max(1, int(self._cache_curriculum_dump_chunk_size))
        for chunk_start in range(0, ds_len, chunk_size):
            chunk_end = min(ds_len, chunk_start + chunk_size)
            chunk_indices = torch.arange(
                chunk_start, chunk_end, dtype=torch.long
            )
            chunk_scores = (
                self._cache_curriculum_sampler.get_scores_for_indices(
                    chunk_indices
                )
            )
            chunk_state = (
                self._cache_curriculum_sampler.get_window_state_for_indices(
                    chunk_indices
                )
            )
            if chunk_scores.numel() != chunk_indices.numel():
                raise ValueError(
                    "Whole-window score dump shape mismatch for "
                    "cache curriculum sampler."
                )
            score_values.extend(chunk_scores.tolist())
            completion_values.extend(
                chunk_state["ema_completion_rate"].tolist()
            )
            rel_improve_values.extend(
                chunk_state["completion_rate_rel_improve"].tolist()
            )
            selection_count_values.extend(
                chunk_state["selection_count"].tolist()
            )
            seen_values.extend(chunk_state["seen"].tolist())
            in_pool_values.extend(chunk_state["in_prioritized_pool"].tolist())
        rows: List[Dict[str, Any]] = []
        for window_index in range(ds_len):
            window = windows[window_index]
            rows.append(
                {
                    "swap_index": int(swap_idx),
                    "rank": int(self._sampler_rank),
                    "sampler_state_version": sampler_version,
                    "window_index": int(window_index),
                    "raw_motion_key": str(window.raw_motion_key),
                    "motion_key": str(window.motion_key),
                    "start": int(window.start),
                    "length": int(window.length),
                    "score": float(score_values[window_index]),
                    "selection_count": int(
                        selection_count_values[window_index]
                    ),
                    "ema_completion_rate": float(
                        completion_values[window_index]
                    ),
                    "completion_rate_rel_improve": float(
                        rel_improve_values[window_index]
                    ),
                    "seen": bool(seen_values[window_index]),
                    "in_prioritized_pool": bool(in_pool_values[window_index]),
                }
            )
        payload: Dict[str, Any] = {
            "swap_index": int(swap_idx),
            "rank": int(self._sampler_rank),
            "sampler_state_version": sampler_version,
            "num_windows": int(ds_len),
            "pool_metrics": self._cache_curriculum_sampler.get_pool_statistics()
            or {},
            "rows": rows,
        }
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        self._cache_curriculum_last_dump_swap = swap_idx

    def cache_curriculum_scores_for_window_indices(
        self, window_indices: Tensor
    ) -> Optional[Tuple[Tensor, Dict[str, Tensor], int]]:
        if self._cache_curriculum_sampler is None:
            return None
        scores = self._cache_curriculum_sampler.get_scores_for_indices(
            window_indices
        )
        state = self._cache_curriculum_sampler.get_window_state_for_indices(
            window_indices
        )
        version = self._cache_curriculum_sampler.state_version
        return scores, state, version

    def cache_curriculum_pool_statistics(
        self,
    ) -> Optional[Dict[str, float]]:
        if self._cache_curriculum_sampler is None:
            return None
        return self._cache_curriculum_sampler.get_pool_statistics()

    def sample_env_assignments(
        self,
        num_envs: int,
        n_future_frames: int,
        device: torch.device,
        *,
        deterministic_start: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        batch = self.current_batch
        lengths = batch.lengths.to(device)

        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        total = int(lengths.shape[0])
        if total == 0:
            raise ValueError(
                "Cannot sample from an empty batch. Ensure the cache contains "
                "at least one motion clip before calling sample_env_assignments."
            )
        clip_indices = torch.randint(
            low=0, high=total, size=(num_envs,), device=device
        )

        max_start = torch.clamp(
            lengths[clip_indices] - 1 - n_future_frames, min=0
        )
        if deterministic_start:
            frame_starts = torch.zeros_like(max_start)
        else:
            rand = torch.rand_like(max_start, dtype=torch.float32)
            frame_starts = torch.floor(rand * (max_start + 1).float()).to(
                torch.long
            )

        return clip_indices, frame_starts

    def _prepare_gather_indices(
        self,
        *,
        clip_indices: Tensor,
        frame_indices: Tensor,
        n_future_frames: int,
    ) -> Tuple[Tensor, Tensor]:
        batch = self.current_batch
        staged_device = batch.lengths.device
        selected_clips = clip_indices.to(
            staged_device, dtype=torch.long
        ).clone()
        frame_indices = frame_indices.to(
            staged_device, dtype=torch.long
        ).clone()

        temporal_span = 1 + int(n_future_frames)
        time_offsets = torch.arange(
            temporal_span, device=staged_device, dtype=torch.long
        )
        gather_timesteps = frame_indices[:, None] + time_offsets[None, :]

        lengths = batch.lengths
        max_valid = torch.clamp(
            lengths.index_select(0, selected_clips) - 1, min=0
        )
        gather_timesteps = torch.minimum(
            gather_timesteps, max_valid[:, None]
        ).clone()

        return selected_clips, gather_timesteps

    def gather_tensor(
        self,
        tensor_name: str,
        *,
        clip_indices: Tensor,
        frame_indices: Tensor,
        n_future_frames: int,
    ) -> Tensor:
        batch = self.current_batch
        if tensor_name not in batch.tensors:
            raise KeyError(
                f"Tensor '{tensor_name}' is not present in current_batch"
            )
        selected_clips, gather_timesteps = self._prepare_gather_indices(
            clip_indices=clip_indices,
            frame_indices=frame_indices,
            n_future_frames=n_future_frames,
        )
        return batch.gather(
            tensor_name, selected_clips[:, None], gather_timesteps
        )

    def gather_tensor_offsets(
        self,
        tensor_name: str,
        *,
        clip_indices: Tensor,
        frame_indices: Tensor,
        frame_offsets: Sequence[int] | Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Gather arbitrary integer offsets and their actual frame validity.

        Returns values ``[B, K, ...]`` and a boolean ``[B, K]`` mask. Out-of-
        window positions read a safe boundary value but are marked invalid;
        callers must mask them instead of treating clamping as a real future.
        Offset order and duplicates are preserved.
        Negative offsets are allowed.
        This does not change the continuous gather used by one-step rewards.
        """
        batch = self.current_batch
        if tensor_name not in batch.tensors:
            raise KeyError(
                f"Tensor '{tensor_name}' is not present in current_batch"
            )
        if clip_indices.ndim != 1 or frame_indices.shape != clip_indices.shape:
            raise ValueError(
                "clip_indices and frame_indices must have shape [B]"
            )
        device = batch.lengths.device
        offsets = torch.as_tensor(frame_offsets, device=device)
        if offsets.ndim != 1 or offsets.numel() == 0:
            raise ValueError("frame_offsets must be a nonempty 1D sequence")
        if (
            offsets.dtype == torch.bool
            or offsets.is_floating_point()
            or offsets.is_complex()
        ):
            raise TypeError("frame_offsets must contain integer frame offsets")
        selected = clip_indices.to(device=device, dtype=torch.long)
        frames = frame_indices.to(device=device, dtype=torch.long)
        requested = frames[:, None] + offsets.to(torch.long)[None, :]
        lengths = batch.lengths.index_select(0, selected)
        valid = (requested >= 0) & (requested < lengths[:, None])
        safe = torch.minimum(
            requested.clamp(min=0), (lengths - 1).clamp(min=0)[:, None]
        )
        values = batch.gather(tensor_name, selected[:, None], safe)
        return values, valid

    def lengths_for_indices(self, clip_indices: Tensor) -> Tensor:
        lengths = self.current_batch.lengths.to(clip_indices.device)
        return lengths.index_select(0, clip_indices.long())

    def motion_keys_for_indices(self, clip_indices: Tensor) -> List[str]:
        result = []
        base_keys = self.current_batch.motion_keys
        for idx in clip_indices.tolist():
            result.append(base_keys[int(idx)])
        return result

    def window_indices_for_indices(self, clip_indices: Tensor) -> Tensor:
        base_indices = self.current_batch.window_indices.to(
            clip_indices.device
        )
        return base_indices.index_select(0, clip_indices.long())

    def _prime_buffers(self) -> None:
        if self._asynchronous_refill:
            if self._bootstrap_batches is not None:
                # No DataLoader iterator/workers yet. Consume exactly its
                # first batch; the background loader resumes this iterator.
                with torch.device("cpu"):
                    indices = next(iter(self._bootstrap_batches))
                    dataset = self._datasets[self._mode]
                    source = self._initial_prepared_batch
                    self._initial_prepared_batch = None
                    if source is None:
                        source = self._dataloader.collate_fn(
                            [dataset[index] for index in indices]
                        )
                    elif source.window_indices.tolist() != indices:
                        raise ValueError(
                            "Prepared bootstrap changed source order"
                        )
                batch, event = source, None
            else:
                batch, event, source = self._prepare_refill()
            self._current_batch = batch
            self._current_ready_event = event
            self._current_source = source
            if event is not None:
                torch.cuda.current_stream(self._stage_device).wait_event(event)
            self._refill_executor = ThreadPoolExecutor(max_workers=1)
            self._refill_future = self._refill_executor.submit(
                self._prepare_refill
            )
            return
        if self._stage_on_swap_only:
            # Prefetch on CPU; stage to GPU only for current batch.
            cpu_current = self._fetch_next_batch()
            self._current_batch = self._stage_batch_blocking(cpu_current)
            self._next_batch = self._fetch_next_batch()
            self._pending_ready_event = None
            self._current_ready_event = None
            self._next_ready_event = None
            return

        self._current_batch = self._fetch_next_batch()
        # Ensure first staged batch is ready before consumption
        if (
            self._current_ready_event is not None
            and self._stage_device is not None
            and self._stage_device.type == "cuda"
        ):
            t0 = time.time()
            torch.cuda.current_stream(self._stage_device).wait_event(
                self._current_ready_event
            )
            t1 = time.time()
            logger.info(
                f"Perf/Cache/cuda_wait_event_ms={((t1 - t0) * 1e3):.2f} (first)"
            )
        self._next_batch = self._fetch_next_batch()

    def _fetch_next_batch(self) -> ClipBatch:
        batch = self._load_next_batch()
        if self._stage_on_swap_only:
            # Prefetch raw batch on CPU.
            return batch

        staged = self._stage_batch(batch, record_event=True)
        # Move pending event into current/next slot
        if self._current_batch is None:
            self._current_ready_event = self._pending_ready_event
        else:
            self._next_ready_event = self._pending_ready_event
        self._pending_ready_event = None
        return staged

    def _load_next_batch(self) -> ClipBatch:
        # The refill thread serves the initial group pages while DataLoader
        # startup would otherwise block reset. Workers resume the same sampler.
        if (
            self._bootstrap_batches is not None
            and self._iterator is None
            and self._swap_index < self._bootstrap_refill_batches
        ):
            indices = next(iter(self._bootstrap_batches))
            dataset = self._datasets[self._mode]
            return self._dataloader.collate_fn([dataset[i] for i in indices])
        if self._should_use_batch_progress():
            return self._load_next_batch_with_progress()
        return self._load_next_batch_raw()

    def _load_next_batch_raw(self) -> ClipBatch:
        if self._iterator is None:
            self._iterator = self._build_iterator()

        try:
            batch = next(self._iterator)
        except StopIteration:
            self._iterator = self._build_iterator(reset_epoch=True)
            batch = next(self._iterator)
        return batch

    def _load_next_batch_with_progress(self) -> ClipBatch:
        if self._iterator is None:
            self._iterator = self._build_iterator()

        expected = int(self._effective_batch_size or self._batch_size)
        counter = self._batch_progress_counter
        if counter is None:
            return self._load_next_batch_raw()

        with counter.get_lock():
            counter.value = 0

        pbar = tqdm(
            total=expected,
            desc="Collecting motion batch",
            leave=False,
            dynamic_ncols=True,
        )
        last = 0
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._load_next_batch_raw)
            while not future.done():
                with counter.get_lock():
                    value = counter.value
                if value > last:
                    step = min(value, expected) - last
                    if step > 0:
                        pbar.update(step)
                        last += step
                time.sleep(0.05)
            batch = future.result(timeout=self._result_timeout())

        with counter.get_lock():
            value = counter.value
        if value > last:
            step = min(value, expected) - last
            if step > 0:
                pbar.update(step)
        pbar.close()
        return batch

    def _stage_batch_blocking(self, batch: ClipBatch) -> ClipBatch:
        """Stage a CPU batch to the configured device on the current stream.

        This path is used when `stage_on_swap_only=True` so that only the current
        cache batch resides on GPU.
        """
        if self._stage_device is None:
            return batch
        non_blocking = bool(
            self._pin_memory and self._stage_device.type == "cuda"
        )
        tensors = {
            name: tensor.to(self._stage_device, non_blocking=non_blocking)
            for name, tensor in batch.tensors.items()
        }
        lengths = batch.lengths.to(
            self._stage_device, non_blocking=non_blocking
        )
        window_indices = batch.window_indices.to(
            self._stage_device, non_blocking=non_blocking
        )
        offsets = (
            None
            if batch.frame_offsets is None
            else batch.frame_offsets.to(
                self._stage_device, non_blocking=non_blocking
            )
        )
        staged = ClipBatch(
            tensors=tensors,
            lengths=lengths,
            motion_keys=batch.motion_keys,
            raw_motion_keys=getattr(
                batch, "raw_motion_keys", batch.motion_keys
            ),
            window_indices=window_indices,
            max_frame_length=batch.max_frame_length,
            mirror_flags=batch.mirror_flags,
            frame_offsets=offsets,
        )
        return staged

    def _stage_batch(
        self,
        batch: ClipBatch,
        record_event: bool = False,
    ) -> ClipBatch:
        if self._stage_device is None:
            return batch

        # If CUDA, copy on a dedicated stream and record readiness
        if self._copy_stream is None and (
            self._stage_device is not None
            and self._stage_device.type == "cuda"
        ):
            self._copy_stream = torch.cuda.Stream(device=self._stage_device)
            logger.info(
                f"Perf/Cache: created CUDA copy stream lazily on {self._stage_device}"
            )

        if self._copy_stream is not None:
            # estimate payload size for logging
            try:
                total_bytes = 0
                for tensor in batch.tensors.values():
                    total_bytes += int(tensor.element_size() * tensor.numel())
                total_bytes += int(
                    batch.lengths.element_size() * batch.lengths.numel()
                )
                total_bytes += int(
                    batch.window_indices.element_size()
                    * batch.window_indices.numel()
                )
            except Exception:
                total_bytes = -1
            with torch.cuda.stream(self._copy_stream):
                tensors = {
                    name: tensor.to(self._stage_device, non_blocking=True)
                    for name, tensor in batch.tensors.items()
                }
                lengths = batch.lengths.to(
                    self._stage_device, non_blocking=True
                )
                window_indices = batch.window_indices.to(
                    self._stage_device, non_blocking=True
                )
                offsets = (
                    None
                    if batch.frame_offsets is None
                    else batch.frame_offsets.to(
                        self._stage_device, non_blocking=True
                    )
                )
            if record_event:
                ev = torch.cuda.Event()
                ev.record(self._copy_stream)
                self._pending_ready_event = ev

        else:
            tensors = {
                name: tensor.to(self._stage_device, non_blocking=True)
                for name, tensor in batch.tensors.items()
            }
            lengths = batch.lengths.to(self._stage_device, non_blocking=True)
            window_indices = batch.window_indices.to(
                self._stage_device, non_blocking=True
            )
            offsets = (
                None
                if batch.frame_offsets is None
                else batch.frame_offsets.to(
                    self._stage_device, non_blocking=True
                )
            )

        return ClipBatch(
            tensors=tensors,
            lengths=lengths,
            motion_keys=batch.motion_keys,
            raw_motion_keys=getattr(
                batch, "raw_motion_keys", batch.motion_keys
            ),
            window_indices=window_indices,
            max_frame_length=batch.max_frame_length,
            mirror_flags=batch.mirror_flags,
            frame_offsets=offsets,
        )

    def _build_iterator(
        self, *, reset_epoch: bool = False
    ) -> Iterator[ClipBatch]:
        if self._dataloader is None:
            raise RuntimeError("DataLoader is not initialised")

        if isinstance(self._sampler, DistributedSampler) and reset_epoch:
            self._sampler.set_epoch(self._swap_index + 1)

        return iter(self._dataloader)

    def reference_mirror_summary(self) -> dict:
        """Current cache-window fraction; flags stay on CPU (no CUDA sync)."""
        dataset = self._datasets.get(self._mode) if hasattr(self, "_datasets") else None
        augmentation = getattr(dataset, "reference_mirror", None)
        batch = self._current_batch
        flags = batch.mirror_flags if batch is not None else None
        return {
            "configured_enabled": bool(augmentation and augmentation.config.enabled),
            "probability": augmentation.config.probability if augmentation else 0.0,
            "windows": 0 if flags is None else flags.numel(),
            "mirrored_windows": 0 if flags is None else int(flags.sum().item()),
            "fraction": None if flags is None else float(flags.float().mean().item()),
        }

    def _build_dataloader(self) -> None:
        self._stop_refill()
        self._close_iterator()
        dataset = self._datasets[self._mode]
        dataset.set_progress_counter(self._batch_progress_counter)

        # Clamp batch size to dataset length to avoid empty iterator when drop_last is disabled
        effective_batch_size = self._batch_size
        ds_len = len(dataset)
        if (
            isinstance(ds_len, int)
            and ds_len > 0
            and not (self._mode == "train" and self.source_sampling_enabled)
        ):
            effective_batch_size = max(1, min(self._batch_size, ds_len))

        # Sampler selection: validation uses standard distributed/sequential samplers;
        # training can optionally use weighted-bin sampling.
        if self._mode == "val":
            if self._sampler_world_size > 1:
                self._sampler = DistributedSampler(
                    dataset,
                    num_replicas=self._sampler_world_size,
                    rank=self._sampler_rank,
                    shuffle=False,
                    drop_last=False,
                )
            else:
                self._sampler = None
            self._cache_curriculum_sampler = None
        else:
            if self._cache_curriculum_enabled:
                seed = self._seed + self._sampler_rank * 100003
                cfg = dict(self._cache_curriculum_cfg)
                self._cache_curriculum_sampler = PrioritizedInfiniteSampler(
                    dataset_len=ds_len,
                    batch_size=effective_batch_size,
                    seed=seed,
                    p_a_ratio=float(cfg.get("p_a_ratio", 0.2)),
                    ema_alpha_signal=float(cfg.get("ema_alpha_signal", 0.2)),
                    ema_alpha_rel_improve=float(
                        cfg.get("ema_alpha_rel_improve", 0.2)
                    ),
                    relative_eps=float(cfg.get("relative_eps", 1.0e-6)),
                )
                self._cache_curriculum_last_dump_swap = -1
                self._sampler = self._cache_curriculum_sampler
            elif self.source_sampling_enabled:
                # TODO: Centralize the inherited 100003 rank stride and review
                # cross-rank seed reuse before changing the sampling sequence.
                seed = self._seed + self._sampler_rank * 100003
                self._sampler = SourceAdaptiveInfiniteSampler(
                    source_window_indices=self._source_window_indices,
                    controller=self.source_sampling_controller,
                    batch_size=effective_batch_size,
                    seed=seed,
                )
                self._cache_curriculum_sampler = None
            elif (
                self._weighted_bin_enabled
                and self._weighted_bin_bins is not None
                and self._weighted_bin_ratios is not None
            ):
                seed = self._seed + self._sampler_rank * 100003
                self._sampler = WeightedBinInfiniteSampler(
                    dataset_len=ds_len,
                    bin_indices=self._weighted_bin_bins,
                    ratios=self._weighted_bin_ratios,
                    batch_size=effective_batch_size,
                    seed=seed,
                )
                self._cache_curriculum_sampler = None
            else:
                if self._sampler_world_size > 1:
                    # Infinite sampler for training: no epoch boundaries
                    self._sampler = InfiniteDistributedSampler(
                        dataset,
                        num_replicas=self._sampler_world_size,
                        rank=self._sampler_rank,
                        shuffle=True,
                        drop_last=False,
                    )
                else:
                    # Infinite sampler for single-process training
                    self._sampler = InfiniteRandomSampler(dataset)
                self._cache_curriculum_sampler = None

        # Only pass prefetch_factor when using workers
        pf = (
            self._prefetch_factor
            if (self._num_workers and self._num_workers > 0)
            else None
        )
        pw = (
            self._persistent_workers
            if (self._num_workers and self._num_workers > 0)
            else False
        )

        # Collate wrapper: in validation, pad the batch up to cache size by
        # uniformly repeating samples when dataset is smaller than batch size.
        collate = partial(
            _cache_collate_fn,
            mode=self._mode,
            batch_size=self._batch_size,
            excluded_tensor_names=self._excluded_tensor_names,
            packed=self._packed_batches,
            post_collate=self._post_collate,
        )

        mp_ctx = None
        if self._num_workers and self._num_workers > 0:
            mp_ctx = mp.get_context("spawn")

        worker_init_fn = None
        if self._num_workers > 0 and (
            self._background_io
            or (
                self._stage_device is not None
                and self._stage_device.type == "cuda"
            )
        ):
            worker_init_fn = partial(
                _cpu_only_dataloader_worker_init_fn,
                background_io=self._background_io,
            )

        batch_options = dict(
            batch_size=effective_batch_size,
            sampler=self._sampler,
            shuffle=(self._sampler is None and self._mode != "val"),
            drop_last=False,
        )
        if self._frame_budget is not None:
            if self._mode != "train":
                raise ValueError("Frame-budgeted cache is a training source")
            batch_options = dict(
                batch_sampler=_FrameBudgetBatchSampler(
                    self._sampler,
                    dataset.windows,
                    self._frame_budget,
                    effective_batch_size,
                    self._initial_batch_size,
                )
            )
        elif self._initial_batch_size is not None and self._mode == "train":
            batch_options = dict(
                batch_sampler=_InitialBatchSampler(
                    self._sampler,
                    min(self._initial_batch_size, effective_batch_size),
                    effective_batch_size,
                )
            )
        loader_options = {}
        self._bootstrap_batches = None
        if self._bootstrap_on_caller and self._mode == "train":
            self._bootstrap_batches = _ContinuingBatchSampler(
                batch_options["batch_sampler"]
            )
            batch_options = dict(batch_sampler=self._bootstrap_batches)
            # DataLoader normally consumes one CPU RNG draw on iter(loader).
            # Reserve that exact draw now; background worker setup uses a
            # private copy, so it cannot perturb the live training RNG.
            generator = torch.Generator(device="cpu")
            generator.set_state(torch.get_rng_state())
            torch.empty((), dtype=torch.int64, device="cpu").random_()
            loader_options["generator"] = generator
        self._dataloader = DataLoader(
            dataset,
            **batch_options,
            num_workers=self._num_workers,
            prefetch_factor=pf,
            pin_memory=self._pin_memory,
            timeout=self._loader_timeout_seconds(),
            persistent_workers=pw,
            collate_fn=collate,
            multiprocessing_context=mp_ctx,
            worker_init_fn=worker_init_fn,
            **loader_options,
        )
        self._iterator = None
        self._current_batch = None
        self._next_batch = None
        self._swap_index = 0

        # Compute number of batches only for validation; training is infinite
        local_len = ds_len
        if self._mode == "val":
            if self._sampler is not None:
                local_len = (
                    ds_len + self._sampler_world_size - 1
                ) // self._sampler_world_size
            self._effective_batch_size = int(effective_batch_size)
            self._num_batches = (
                local_len + self._effective_batch_size - 1
            ) // self._effective_batch_size
        else:
            self._effective_batch_size = int(effective_batch_size)
            self._num_batches = 2**31  # effectively infinite for logging

    def _close_iterator(self) -> None:
        iterator = getattr(self, "_iterator", None)
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if shutdown is not None:
            # Finish worker joins at the explicit lifecycle boundary. Dropping
            # cyclic iterator references can otherwise defer __del__ to an
            # unrelated preparation thread during later garbage collection.
            shutdown()
        self._iterator = None

    def close(self) -> None:
        """Release DataLoader workers and close underlying HDF5 datasets."""
        datasets = self.__dict__.get("_datasets")
        if datasets is None:
            return
        self._stop_refill()
        self._close_iterator()
        self._current_batch = None
        self._next_batch = None
        self._dataloader = None
        self._bootstrap_batches = None
        self._copy_stream = None
        self._pending_ready_event = None
        self._current_ready_event = None
        self._next_ready_event = None

        for ds in datasets.values():
            if ds is not None:
                ds.close()

    def __del__(self) -> None:
        self.close()

    def _loader_timeout_seconds(self) -> float:
        if not self.force_timeout_on_swap:
            return 0.0
        return self._loader_timeout

    def _result_timeout(self) -> Optional[float]:
        timeout_s = self._loader_timeout_seconds()
        if timeout_s <= 0.0:
            return None
        return timeout_s + 1.0

    def _should_use_batch_progress(self) -> bool:
        if not self._batch_progress_bar:
            return False
        if self._sampler_world_size > 1:
            return False
        if self._loader_timeout_seconds() > 0.0:
            return False
        return True
