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


import torch.nn as nn
import torch

class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(
        self,
        shape,
        eps: float = 1e-2,
        until: int | None = None,
        *,
        update_method: str = "cumulative",
        ema_momentum: float | None = None,
    ):
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except
                batch axis.
            eps (float): Small value for stability.
            until (int or None): If this arg is specified, the link learns
                input values until the sum of batch sizes
            exceeds it.
            update_method:
                One of {"cumulative", "ema"}.
                - "cumulative": count-based updates (legacy behavior).
                - "ema": EMA updates of mean and second moment.
            ema_momentum:
                EMA momentum in (0, 1]. Required when update_method == "ema".
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.update_method = str(update_method).lower()
        self.ema_momentum = (
            float(ema_momentum) if ema_momentum is not None else None
        )
        if self.update_method in ("count", "cumulative"):
            self.update_method = "cumulative"
        elif self.update_method in ("ema", "exp", "exponential"):
            self.update_method = "ema"
        else:
            raise ValueError(
                f"update_method must be one of {{'cumulative','ema'}}, got {update_method}"
            )
        if self.update_method == "ema":
            if self.ema_momentum is None:
                raise ValueError(
                    "ema_momentum must be provided when update_method == 'ema'"
                )
            if not (0.0 < self.ema_momentum <= 1.0):
                raise ValueError(
                    f"ema_momentum must be in (0, 1], got {self.ema_momentum}"
                )
        self.register_buffer("_mean", torch.zeros(shape)[None, ...])
        self.register_buffer("_var", torch.ones(shape)[None, ...])
        self.register_buffer("_std", torch.ones(shape)[None, ...])
        self.register_buffer("_ex2", torch.ones(shape)[None, ...])
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_last_sync_mean", torch.zeros(shape)[None, ...])
        self.register_buffer("_last_sync_var", torch.ones(shape)[None, ...])
        self.register_buffer(
            "_last_sync_count", torch.tensor(0, dtype=torch.long)
        )

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    def forward(self, x):
        """Normalize mean and variance of values based on empirical values.

        Args:
            x (ndarray or Variable): Input values

        Returns:
            ndarray or Variable: Normalized output values
        """

        if self.training:
            self.update(x)
        return (x - self._mean) / (self._std + self.eps)

    def normalize_only(self, x):
        return (x - self._mean) / (self._std + self.eps)

    @torch.compiler.disable
    @torch.jit.unused
    def update(self, x):
        """Learn input values without computing the output values of them."""

        if self.until is not None and self.count >= self.until:
            return

        count_x = x.shape[0]
        self.count += count_x
        if self.update_method == "ema":
            m = float(self.ema_momentum)
            mean_x = torch.mean(x, dim=0, keepdim=True)
            ex2_x = torch.mean(x * x, dim=0, keepdim=True)
            self._mean.mul_(1.0 - m).add_(mean_x, alpha=m)
            self._ex2.mul_(1.0 - m).add_(ex2_x, alpha=m)
            var = torch.clamp(self._ex2 - self._mean * self._mean, min=0.0)
            self._var.copy_(var)
            self._std.copy_(torch.sqrt(self._var))
            return

        rate = count_x / self.count

        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (
            var_x - self._var + delta_mean * (mean_x - self._mean)
        )
        self._std = torch.sqrt(self._var)

    @torch.jit.unused
    def inverse(self, y):
        return y * (self._std + self.eps) + self._mean

    def sync_stats_across_processes(self, accelerator):
        """Synchronize normalization statistics across distributed processes."""
        if accelerator.num_processes <= 1:
            return

        if self.update_method == "ema":
            # EMA stats are already running estimates.
            # Sync by averaging across ranks.
            mean_g = accelerator.reduce(
                self._mean.to(dtype=torch.float32), reduction="mean"
            )
            ex2_g = accelerator.reduce(
                self._ex2.to(dtype=torch.float32), reduction="mean"
            )
            var_g = torch.clamp(ex2_g - mean_g * mean_g, min=0.0)
            self._mean.copy_(mean_g.to(self._mean.dtype))
            self._ex2.copy_(ex2_g.to(self._ex2.dtype))
            self._var.copy_(var_g.to(self._var.dtype))
            self._std.copy_(torch.sqrt(self._var))
            return

        # Weighted synchronization with correction to avoid double counting
        device = self._mean.device
        count_local = self.count.to(device=device, dtype=torch.float32)
        mean_local = self._mean.to(device=device, dtype=torch.float32)
        var_local = self._var.to(device=device, dtype=torch.float32)

        # Local weighted sums
        sum_count = accelerator.reduce(count_local, reduction="sum")
        sum_mean_count = accelerator.reduce(
            mean_local * count_local, reduction="sum"
        )
        sum_ex2_count = accelerator.reduce(
            (var_local + mean_local * mean_local) * count_local,
            reduction="sum",
        )

        # Correct for replication of previously-synced global stats
        # across ranks.
        last_c = self._last_sync_count.to(device=device, dtype=torch.float32)
        if last_c.item() > 0:
            w_minus_1 = float(accelerator.num_processes - 1)
            last_mean = self._last_sync_mean.to(
                device=device, dtype=torch.float32
            )
            last_var = self._last_sync_var.to(
                device=device, dtype=torch.float32
            )
            sum_count = sum_count - w_minus_1 * last_c
            sum_mean_count = sum_mean_count - w_minus_1 * (last_mean * last_c)
            sum_ex2_count = sum_ex2_count - w_minus_1 * (
                (last_var + last_mean * last_mean) * last_c
            )

        if sum_count.item() <= 0:
            return

        global_mean = sum_mean_count / sum_count
        global_ex2 = sum_ex2_count / sum_count
        global_var = torch.clamp(
            global_ex2 - global_mean * global_mean, min=0.0
        )
        global_std = torch.sqrt(global_var)

        # Copy back (keep original buffer shapes)
        self._mean.copy_(global_mean.to(self._mean.dtype))
        self._var.copy_(global_var.to(self._var.dtype))
        self._std.copy_(global_std.to(self._std.dtype))
        # Set global sample count and remember snapshot for next correction
        self.count.copy_(sum_count.to(self.count.dtype))
        self._last_sync_mean.copy_(global_mean.to(self._last_sync_mean.dtype))
        self._last_sync_var.copy_(global_var.to(self._last_sync_var.dtype))
        self._last_sync_count.copy_(self.count)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama, DeepSeek, Qwen)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(var + self.eps)
        return x_normed * self.weight
