"""CPU NumPy -> complete Flow5 ONNX -> CPU raw29 actions.

No observation builder, robot connection or motor publisher is included.
The graph contains history/target normalizers and all five Euler steps.
"""

import hashlib
import os
from pathlib import Path

import numpy as np


class Flow5NumpyPolicy:
    INPUTS = {
        "history": (1, 10, 93),
        "commands": (1, 5, 143),
        "noise": (1, 5, 228),
    }

    def __init__(self, session):
        self.session = session
        actual = {x.name: tuple(x.shape) for x in session.get_inputs()}
        outputs = {x.name: tuple(x.shape) for x in session.get_outputs()}
        if actual != self.INPUTS or outputs != {"actions": (1, 29)}:
            raise ValueError(
                f"Unexpected complete-Flow5 graph IO: {actual}, {outputs}"
            )

    @classmethod
    def from_path(
        cls,
        model_path,
        *,
        expected_sha256,
        device_id=0,
        provider="CUDAExecutionProvider",
    ):
        """Verify the model and require the requested execution provider."""
        if provider not in ("CUDAExecutionProvider", "CPUExecutionProvider"):
            raise ValueError(f"Unsupported Flow5 provider: {provider}")
        cuda = provider == "CUDAExecutionProvider"
        if cuda and os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
            raise RuntimeError(
                "Start the process with NVIDIA_TF32_OVERRIDE=0 for FP32"
            )
        import onnxruntime as ort

        if provider not in ort.get_available_providers():
            raise RuntimeError(
                f"{provider} unavailable. See docs/v2.1/environment.md."
            )
        path = Path(model_path)
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                sha.update(block)
        if sha.hexdigest() != expected_sha256:
            raise ValueError("ONNX SHA256 mismatch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = (
            [(provider, {"device_id": device_id, "use_tf32": "0"})]
            if cuda
            else [provider]
        )
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers
        )
        session.disable_fallback()
        if session.get_providers()[:1] != [provider]:
            raise RuntimeError(
                f"{provider} was not selected. See docs/v2.1/environment.md."
            )
        result = cls(session)
        result.runtime = {
            "onnxruntime": ort.__version__,
            "providers": session.get_providers(),
            "provider_options": session.get_provider_options(),
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "precision_readback_boundary": (
                "TF32 disabled by environment and provider option"
                if cuda
                else "CPU FP32"
            ),
        }
        return result

    def __call__(self, history, commands, noise):
        """Return FP32[1,29], before clamp, PD scale/offset and reordering.

        Supply native, unnormalized history and commands. Noise is a supplied
        standard-normal latent. The mask lives in commands[...,126:140].
        """
        feeds = {"history": history, "commands": commands, "noise": noise}
        for name, value in feeds.items():
            if not isinstance(value, np.ndarray) or value.dtype != np.float32:
                raise TypeError(f"{name} must be a float32 NumPy array")
            if (
                value.shape != self.INPUTS[name]
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid {name} shape or nonfinite values")
            feeds[name] = np.ascontiguousarray(value)
        # ORT copies CPU feeds. No borrowed PyTorch CUDA pointers or
        # asynchronous private-stream inputs are used by this entrypoint.
        actions = self.session.run(["actions"], feeds)[0]
        if (
            actions.shape != (1, 29)
            or actions.dtype != np.float32
            or not np.isfinite(actions).all()
        ):
            raise FloatingPointError("Invalid Flow5 raw29 output")
        return actions.copy()
