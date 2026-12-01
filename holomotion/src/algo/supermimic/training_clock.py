"""Active-learning budgets with separately measured process overhead.

No synthetic updates are executed. Torch's compilation callbacks suspend the
active clock during observed tracing, lazy backward and graph recording.
They do not expose every backend's runtime autotuning or physics compilation.
"""

import math
import time
import warnings
from collections import defaultdict
from contextlib import contextmanager
from threading import RLock

FORMAT = "supermimic_active_training_v1"


class TrainingClock:
    def __init__(self, *, launched=None, monotonic=time.monotonic):
        self.now = monotonic
        self.launched = self.now() if launched is None else launched
        self.last = self.launched
        self.lock = RLock()
        self.current = "startup"
        self.seconds = defaultdict(float)
        self.previous = 0.0
        self.parent_active_total_unknown = False
        self.target = None
        self.legacy_target = None
        self.compile_depth = 0
        self.compile_events = 0
        self.first_collection_process_s = None

    def _settle(self):
        with self.lock:
            self._settle_locked()

    def _settle_locked(self):
        now = self.now()
        phase = (
            "compilation"
            if self.compile_depth and self.current == "training"
            else self.current
        )
        self.seconds[phase] += now - self.last
        self.last = now

    def set_phase(self, name):
        with self.lock:
            self._settle()
            self.current = name
            gate = getattr(self, "background_resource_gate", None)
            if gate is not None:
                gate.set_phase(
                    "compile"
                    if self.compile_depth
                    else "training"
                    if name == "training"
                    else "paused"
                )
            if name == "training" and self.first_collection_process_s is None:
                self.first_collection_process_s = self.last - self.launched

    @contextmanager
    def phase(self, name):
        previous = self.current
        self.set_phase(name)
        try:
            yield
        finally:
            self.set_phase(previous)

    def configure(self, *, max_hours, training_hours=None, resumed=None):
        self.legacy_target = max_hours * 3600
        if resumed is not None:
            timing = resumed.get("timing", {})
            if timing and timing.get("format") != FORMAT:
                raise ValueError("Unsupported checkpoint timing format")
            if timing.get("format") == FORMAT:
                self.previous = float(timing["cumulative_training_s"])
                self.parent_active_total_unknown = bool(
                    timing.get("parent_active_total_unknown", False)
                )
                if not math.isfinite(self.previous) or self.previous < 0:
                    raise ValueError(
                        "Invalid checkpoint active-training duration"
                    )
            else:
                # Keep legacy wall-time fields intact. An unobserved historical
                # active duration is unknown, rather than inferred from wall time.
                self.parent_active_total_unknown = True
        self.target = (
            None
            if training_hours is None
            else self.previous + training_hours * 3600
        )
        if self.target is not None and (
            not math.isfinite(self.target) or self.target <= self.previous
        ):
            raise ValueError(
                "Training budget must exceed restored active time"
            )

    def training_seconds(self):
        self._settle()
        return self.previous + self.seconds["training"]

    def exhausted(self):
        if self.target is None:
            raise RuntimeError("Training budget was not configured")
        return self.training_seconds() >= self.target

    def compile_start(self, *args, **kwargs):
        with self.lock:
            self._settle()
            self.compile_depth += 1
            self.compile_events += 1
            gate = getattr(self, "background_resource_gate", None)
            if gate is not None:
                gate.set_phase("compile")

    def compile_end(self, *args, **kwargs):
        with self.lock:
            if self.compile_depth <= 0:
                raise RuntimeError("Unbalanced compilation callbacks")
            self._settle()
            self.compile_depth -= 1
            gate = getattr(self, "background_resource_gate", None)
            if gate is not None and not self.compile_depth:
                gate.set_phase(
                    "training" if self.current == "training" else "paused"
                )

    @contextmanager
    def compiler_callbacks(self, enabled):
        if not enabled:
            yield
            return
        from torch._dynamo.callback import callback_handler

        required = (
            "register_start_callback",
            "register_end_callback",
            "remove_start_callback",
            "remove_end_callback",
        )
        if not all(
            callable(getattr(callback_handler, name, None))
            for name in required
        ):
            raise RuntimeError("Torch compilation callback API is unavailable")
        start, end = self.compile_start, self.compile_end
        callback_handler.register_start_callback(start)
        callback_handler.register_end_callback(end)
        failure = None
        try:
            yield
        except BaseException as error:
            failure = error
            raise
        finally:
            callback_handler.remove_start_callback(start)
            callback_handler.remove_end_callback(end)
            with self.lock:
                unbalanced = self.compile_depth
                if unbalanced:
                    self._settle()
                    self.compile_depth = 0
            if unbalanced:
                message = (
                    "Unbalanced Torch compilation callbacks at scope exit: "
                    f"{unbalanced} pending starts; clock state reset"
                )
                if failure is not None:
                    # Preserve the training failure while recording clock corruption.
                    if hasattr(failure, "add_note"):
                        failure.add_note(message)
                    else:  # Python 3.10 retains the original exception.
                        warnings.warn(message, RuntimeWarning, stacklevel=2)
                else:
                    raise RuntimeError(message)

    def report(self):
        self._settle()
        return dict(
            format=FORMAT,
            previous_training_s=self.previous,
            parent_active_total_unknown=self.parent_active_total_unknown,
            run_training_s=self.seconds["training"],
            cumulative_training_s=self.previous + self.seconds["training"],
            target_cumulative_training_s=self.target,
            legacy_target_cumulative_wall_s=self.legacy_target,
            process_wall_s=self.last - self.launched,
            first_collection_process_s=self.first_collection_process_s,
            phase_wall_s=dict(self.seconds),
            observed_compile_events=self.compile_events,
            compile_measurement=getattr(
                self,
                "backend_compile_measurement",
                "Torch compilation callbacks only; uninstrumented backend "
                "autotuning and physics compilation during real collection "
                "remain included. No learning warmup is replayed.",
            ),
        )
