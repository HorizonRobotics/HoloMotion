"""Thin onnxruntime wrapper with explicit provider selection and shape checks.

Provider strings accepted in configs: ``cpu``, ``cuda``, ``tensorrt`` or a list of
raw onnxruntime provider names. TensorRT engines are cached under
``$HOLODEPLOY_TRT_CACHE`` (default ``~/.cache/holodeploy/trt``) and must be
built on the target device (Orin / Thor) -- never copied between devices.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_ALIASES = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
}


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[Any, ...]
    dtype: str


class OnnxModel:
    def __init__(
        self,
        path: str | os.PathLike[str],
        providers: str | list[str] = "cpu",
        *,
        expected_sha256: str | None = None,
        intra_threads: int = 1,
        fp16: bool = False,
        require_gpu: bool = False,
        allow_cpu_fallback: bool = False,
    ) -> None:
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.path}")
        if expected_sha256:
            actual = sha256_file(self.path)
            if actual != expected_sha256:
                raise RuntimeError(
                    f"{self.path}: sha256 mismatch (expected {expected_sha256}, got {actual})"
                )
        ort.set_default_logger_severity(3)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = max(1, int(intra_threads))
        opts.inter_op_num_threads = 1
        names = _ALIASES.get(providers, None) if isinstance(providers, str) else list(providers)
        if names is None:
            raise ValueError(f"unknown provider alias '{providers}'")
        available = set(ort.get_available_providers())
        chosen: list[Any] = []
        for name in names:
            if name not in available:
                continue
            if name == "TensorrtExecutionProvider":
                cache = os.environ.get(
                    "HOLODEPLOY_TRT_CACHE", str(Path.home() / ".cache/holodeploy/trt")
                )
                os.makedirs(cache, exist_ok=True)
                chosen.append(
                    (
                        name,
                        {
                            "trt_engine_cache_enable": "True",
                            "trt_engine_cache_path": cache,
                            "trt_fp16_enable": "True" if fp16 else "False",
                        },
                    )
                )
            else:
                chosen.append(name)
        if not chosen:
            chosen = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.path), sess_options=opts, providers=chosen)
        self.providers = self.session.get_providers()
        if isinstance(providers, str) and providers in ("cuda", "tensorrt"):
            wanted = _ALIASES[providers][0]
            if self.providers[0] != wanted:
                msg = (f"{self.path.name}: {wanted} requested but active providers are "
                       f"{self.providers} (see the onnxruntime log above, e.g. libcudnn.so.9 "
                       "missing)")
                if not allow_cpu_fallback:
                    raise RuntimeError(msg + "; set allow_cpu_fallback: true to accept this")
                print(f"[onnx] WARNING {msg}; continuing (allow_cpu_fallback)")
        if require_gpu and not (
            {"CUDAExecutionProvider", "TensorrtExecutionProvider"} & set(self.providers)
        ):
            raise RuntimeError(f"{self.path.name}: GPU provider required, active={self.providers}")
        self.inputs = [TensorSpec(i.name, tuple(i.shape), i.type) for i in self.session.get_inputs()]
        self.outputs = [
            TensorSpec(o.name, tuple(o.shape), o.type) for o in self.session.get_outputs()
        ]
        self.metadata = dict(self.session.get_modelmeta().custom_metadata_map)

    def input_dim(self, index: int = 0) -> int:
        return int(self.inputs[index].shape[-1])

    def output_dim(self, index: int = 0) -> int:
        return int(self.outputs[index].shape[-1])

    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        return self.session.run(None, feeds)

    def run1(self, x: np.ndarray) -> np.ndarray:
        """Single float32 input -> first output, batch dimension added/removed."""
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        return self.session.run(None, {self.inputs[0].name: x})[0].reshape(-1)
