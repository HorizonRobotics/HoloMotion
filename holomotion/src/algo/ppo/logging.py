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


import os
from collections.abc import Mapping
from typing import Any, Generator

import torch
import torch.nn as nn
from loguru import logger
from tabulate import tabulate
from tensordict import TensorDict, tensorclass


class AlgoLogger:
    def __init__(
        self,
        accelerator,
        log_dir: str | None,
        *,
        is_main_process: bool,
        batch_tensorboard_scalars: bool = False,
    ) -> None:
        self.accelerator = accelerator
        self.log_dir = log_dir
        self.is_main_process = bool(is_main_process)
        self.batch_tensorboard_scalars = bool(batch_tensorboard_scalars)

    @staticmethod
    def _log_scalars_batched(tracker, values, step=None, **kwargs):
        """Write scalar events together, preserving the tracker's fallback."""
        from tensorboard.compat.proto.summary_pb2 import Summary

        if kwargs or not values or any(type(v) not in (float, int) for v in values.values()):
            return tracker.log(values, step=step, **kwargs)
        writer = getattr(tracker, "writer", None)
        if getattr(tracker, "name", None) != "tensorboard" or not hasattr(writer, "_get_file_writer"):
            return tracker.log(values, step=step)
        summary = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in values.items()])
        writer._get_file_writer().add_summary(summary, global_step=step)
        writer.flush()

    @staticmethod
    def _is_scalar_metric(value: Any) -> bool:
        if isinstance(value, (int, float)):
            return True
        if isinstance(value, torch.Tensor):
            return value.numel() == 1
        return False

    @staticmethod
    def _to_scalar(value: Any) -> float:
        if isinstance(value, torch.Tensor):
            return float(value.item())
        return float(value)

    @staticmethod
    def _format_console_value(value: Any) -> str:
        if isinstance(value, (int, float)):
            value_f = float(value)
            abs_value = abs(value_f)
            if abs_value > 0.0 and (abs_value < 1.0e-4 or abs_value >= 1.0e4):
                return f"{value_f:.4e}"
            return f"{value_f:.4f}"
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value_f = float(value.item())
            abs_value = abs(value_f)
            if abs_value > 0.0 and (abs_value < 1.0e-4 or abs_value >= 1.0e4):
                return f"{value_f:.4e}"
            return f"{value_f:.4f}"
        return str(value)

    def _build_console_log(
        self,
        *,
        step: int,
        total_learning_iterations: int | None,
        console_metrics: Mapping[str, Any],
    ) -> str:
        if total_learning_iterations is None:
            title = f"TRAINING LOG - Iteration {step}"
        else:
            title = (
                f"TRAINING LOG - Iteration {step}/{total_learning_iterations}"
            )
        table_data = [
            [key, str(console_metrics[key])]
            for key in sorted(console_metrics.keys())
        ]
        log_lines = [
            "\n" + "=" * 80,
            title,
            "=" * 80,
            tabulate(
                table_data,
                headers=["Metric", "Value"],
                tablefmt="simple_outline",
                colalign=("left", "left"),
                disable_numparse=True,
            ),
            "=" * 80,
            f"Logging Directory: {os.path.abspath(self.log_dir)}",
            "=" * 80 + "\n",
        ]
        return "\n".join(log_lines)

    def log_iteration(
        self,
        *,
        step: int,
        metrics: Mapping[str, Any],
        total_learning_iterations: int | None = None,
    ) -> None:
        if not self.log_dir or not self.is_main_process:
            return

        tensorboard_metrics: dict[str, float] = {}
        for key in sorted(metrics.keys()):
            value = metrics[key]
            if value is None or not self._is_scalar_metric(value):
                continue
            tensorboard_metrics[key] = self._to_scalar(value)

        if len(tensorboard_metrics) > 0:
            trackers = getattr(self.accelerator, 'trackers', ())
            if (self.batch_tensorboard_scalars and trackers
                    and all(getattr(t, 'name', None) == 'tensorboard' for t in trackers)):
                for tracker in trackers:
                    self._log_scalars_batched(tracker, tensorboard_metrics, step=int(step))
            else:
                self.accelerator.log(tensorboard_metrics, step=int(step))

        console_metrics = {
            key: self._format_console_value(value)
            for key, value in metrics.items()
            if value is not None
        }
        console_log = self._build_console_log(
            step=step,
            total_learning_iterations=total_learning_iterations,
            console_metrics=console_metrics,
        )
        logger.info(console_log)
