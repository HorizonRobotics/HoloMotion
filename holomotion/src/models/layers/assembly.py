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

import io
import torch
from torch import nn
from tensordict import TensorDict

def _module_device(module: nn.Module) -> torch.device:
    for tensor in module.parameters():
        return tensor.device
    for tensor in module.buffers():
        return tensor.device
    return torch.device("cpu")


def _clone_module_for_cpu_export(module: nn.Module) -> nn.Module:
    """Clone a module for CPU-side export without mutating the live module."""
    buffer = io.BytesIO()
    # Keep the training module on-device; rank-local device hops during export
    # can desynchronize DDP state and hang later collectives.
    torch.save(module, buffer)
    buffer.seek(0)
    clone = torch.load(buffer, map_location="cpu", weights_only=False)
    clone = clone.to("cpu")
    clone.eval()
    return clone


class TensorDictAssembler(torch.nn.Module):
    def __init__(self, schema_config: dict, *, output_mode: str = "flat"):
        super().__init__()
        self.schema_config = schema_config
        self.output_mode = str(output_mode).lower()
        if self.output_mode not in ("flat", "seq"):
            raise ValueError(
                f"output_mode must be one of {{'flat','seq'}}, got {output_mode}"
            )

        self.seq_len_dict: dict[str, int] = {
            str(k): int(v.get("seq_len", 1)) for k, v in schema_config.items()
        }
        _uniq_lens = sorted(set(self.seq_len_dict.values()))
        self.seq_len: int | None = (
            int(_uniq_lens[0]) if len(_uniq_lens) == 1 else None
        )
        if self.output_mode == "seq" and self.seq_len is None:
            raise ValueError(
                "TensorDictAssembler(output_mode='seq') requires a single unique seq_len "
                f"across schema groups, got seq_len_dict={self.seq_len_dict}"
            )

        self.output_dim: int | None = None

    @staticmethod
    def _get_from_data(data: TensorDict, key: str):
        # Support hierarchical keys like "latent/z"
        if key in data.keys():
            return data.get(key)
        if "/" in key:
            current = data
            for p in key.split("/"):
                if isinstance(current, TensorDict) and p in current.keys():
                    current = current.get(p)
                else:
                    return None
            return current
        return None

    def _validate_to_seq(
        self,
        tensor: torch.Tensor,
        seq_len: int,
        term: str,
    ) -> torch.Tensor:
        """Return [B, seq_len, d] tensor."""
        if tensor.ndim == 2:
            # [B, d] treat as seq_len=1
            if seq_len != 1:
                raise ValueError(
                    f"Term '{term}' expected seq_len={seq_len} but tensor is 2D {tensor.shape}"
                )
            return tensor[:, None, :]
        if tensor.ndim == 3:
            if tensor.shape[1] != seq_len:
                raise ValueError(
                    f"Term '{term}' seq_len mismatch: expected {seq_len}, got {tensor.shape[1]}"
                )
            return tensor
        raise ValueError(
            f"Term '{term}' tensor ndim must be 2 or 3, got {tensor.ndim}"
        )

    def _validate_and_flatten(
        self,
        tensor: torch.Tensor,
        seq_len: int,
        term: str,
    ) -> torch.Tensor:
        if tensor.ndim == 2:
            # [B, D] treat as seq_len=1
            if seq_len != 1:
                raise ValueError(
                    f"Term '{term}' expected seq_len={seq_len} but tensor is 2D {tensor.shape}"
                )
            return tensor
        if tensor.ndim == 3:
            if tensor.shape[1] != seq_len:
                raise ValueError(
                    f"Term '{term}' seq_len mismatch: expected {seq_len}, got {tensor.shape[1]}"
                )
            b, t, d = tensor.shape
            return tensor.reshape(b, t * d)
        raise ValueError(
            f"Term '{term}' tensor ndim must be 2 or 3, got {tensor.ndim}"
        )

    def forward(self, data: TensorDict) -> torch.Tensor:
        if not isinstance(data, TensorDict):
            raise TypeError("TensorDictAssembler expects TensorDict input.")

        if self.output_mode == "flat":
            assembled = []
            output_dim = 0
            batch_size = None

            for _, seq_cfg in self.schema_config.items():
                seq_len = int(seq_cfg.get("seq_len", 1))
                terms = seq_cfg.get("terms", [])
                for term in terms:
                    tensor = self._get_from_data(data, term)
                    if tensor is None:
                        raise KeyError(
                            f"Missing term '{term}' in TensorDict input for assembler. "
                            "Use explicit hierarchical terms (e.g. 'group/term') "
                            "for nested TensorDict keys."
                        )
                    flat = self._validate_and_flatten(tensor, seq_len, term)
                    if batch_size is None:
                        batch_size = flat.shape[0]
                    elif flat.shape[0] != batch_size:
                        raise ValueError(
                            f"Batch size mismatch for term '{term}': {flat.shape[0]} vs {batch_size}"
                        )
                    assembled.append(flat)
                    output_dim += flat.shape[-1]

            if not assembled:
                raise ValueError(
                    "Assembler received an empty schema or no tensors found"
                )

            out = torch.cat(assembled, dim=-1)

            # Cache output_dim on first successful forward
            if self.output_dim is None:
                self.output_dim = output_dim
            return out

        # output_mode == "seq"
        assembled_seq = []
        batch_size = None
        seq_len_ref = None

        for _, seq_cfg in self.schema_config.items():
            seq_len = int(seq_cfg.get("seq_len", 1))
            if seq_len_ref is None:
                seq_len_ref = seq_len
            elif seq_len != seq_len_ref:
                raise ValueError(
                    "TensorDictAssembler(output_mode='seq') requires consistent seq_len "
                    f"across schema groups, got {seq_len_ref} vs {seq_len}"
                )
            terms = seq_cfg.get("terms", [])
            for term in terms:
                tensor = self._get_from_data(data, term)
                if tensor is None:
                    raise KeyError(
                        f"Missing term '{term}' in TensorDict input for assembler. "
                        "Use explicit hierarchical terms (e.g. 'group/term') "
                        "for nested TensorDict keys."
                    )
                seq_tensor = self._validate_to_seq(tensor, seq_len, term)
                if batch_size is None:
                    batch_size = seq_tensor.shape[0]
                elif seq_tensor.shape[0] != batch_size:
                    raise ValueError(
                        f"Batch size mismatch for term '{term}': {seq_tensor.shape[0]} vs {batch_size}"
                    )
                assembled_seq.append(seq_tensor)

        if not assembled_seq:
            raise ValueError(
                "Assembler received an empty schema or no tensors found"
            )

        out = torch.cat(assembled_seq, dim=-1)
        # Expose seq_len and output_dim for sequence assembly
        if self.seq_len is None:
            self.seq_len = int(out.shape[1])
        if self.output_dim is None:
            self.output_dim = int(out.shape[-1])
        return out

    @torch.inference_mode()
    def infer_output_dim(self, sample: TensorDict) -> int:
        """Run a dry forward pass to populate output_dim without grads."""
        if self.output_dim is not None:
            return int(self.output_dim)
        _ = self.forward(sample)
        return self.output_dim
