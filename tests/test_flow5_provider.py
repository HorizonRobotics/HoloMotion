"""Offline checks for explicit Flow5 provider selection."""

import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from holomotion.src.deploy.inference.flow_onnx import Flow5NumpyPolicy


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    ort = Mock(__version__="test")
    ort.get_available_providers.return_value = ["CPUExecutionProvider"]
    session = ort.InferenceSession.return_value
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.get_inputs.return_value = [
        SimpleNamespace(name=name, shape=shape)
        for name, shape in Flow5NumpyPolicy.INPUTS.items()
    ]
    session.get_outputs.return_value = [
        SimpleNamespace(name="actions", shape=(1, 29))
    ]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    return model, hashlib.sha256(b"fixture").hexdigest(), ort


def test_explicit_cpu_still_checks_hash(runtime):
    model, digest, ort = runtime
    with pytest.raises(ValueError, match="SHA256"):
        Flow5NumpyPolicy.from_path(
            model, expected_sha256="bad", provider="CPUExecutionProvider"
        )
    ort.InferenceSession.assert_not_called()
    Flow5NumpyPolicy.from_path(
        model, expected_sha256=digest, provider="CPUExecutionProvider"
    )
    assert ort.InferenceSession.call_args.kwargs["providers"] == [
        "CPUExecutionProvider"
    ]


def test_cuda_default_never_silently_falls_back(runtime, monkeypatch):
    model, digest, ort = runtime
    with pytest.raises(RuntimeError, match="TF32"):
        Flow5NumpyPolicy.from_path(model, expected_sha256=digest)
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    with pytest.raises(RuntimeError, match="unavailable"):
        Flow5NumpyPolicy.from_path(model, expected_sha256=digest)
    ort.get_available_providers.return_value.append("CUDAExecutionProvider")
    with pytest.raises(RuntimeError, match="not selected"):
        Flow5NumpyPolicy.from_path(model, expected_sha256=digest, device_id=2)
    assert ort.InferenceSession.call_args.kwargs["providers"] == [
        ("CUDAExecutionProvider", {"device_id": 2, "use_tf32": "0"})
    ]
