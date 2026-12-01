import hashlib
from types import SimpleNamespace

import pytest

from holomotion.scripts.training import supermimic_torch_cache as cache


def test_matching_cache_and_rejected_corruption(tmp_path, monkeypatch):
    calls = []
    data = b"test compiler artifact"

    def load(payload):
        calls.append(payload)
        return SimpleNamespace(artifacts={"inductor": ["example"]})

    torch = SimpleNamespace(
        __version__="test",
        cuda=SimpleNamespace(get_device_name=lambda _: "test GPU"),
        compiler=SimpleNamespace(
            load_cache_artifacts=load,
            save_cache_artifacts=lambda: (data, None),
        ),
    )
    path = tmp_path / "cache.bin"
    record = cache.export_cache(torch, path, "cuda")
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    with pytest.raises(FileExistsError):
        cache.export_cache(torch, path, "cuda")
    monkeypatch.setenv("HOLOMOTION_TORCH_CACHE_GPU", record["gpu"])
    monkeypatch.setenv(
        "HOLOMOTION_TORCH_CACHE_VERSION", record["torch_version"]
    )
    monkeypatch.setenv("HOLOMOTION_TORCH_CACHE_SHA256", record["sha256"])
    assert cache.load_cache(torch, path, "cuda") == {"inductor": 1}
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest"):
        cache.load_cache(torch, path, "cuda")
    monkeypatch.setenv("HOLOMOTION_TORCH_CACHE_GPU", "another GPU")
    with pytest.raises(ValueError, match="GPU model"):
        cache.load_cache(torch, path, "cuda")
    assert calls == [data]


def test_benchmark_default_uses_pinned_artifacts(tmp_path, monkeypatch):
    import json
    import sys

    calls = []
    payload = b"compiled kernels"
    archive = tmp_path / "cache.bin"
    archive.write_bytes(payload)
    receipt = tmp_path / "torch-cache.json"
    receipt.write_text(json.dumps({
        "archive": str(archive), "sha256": hashlib.sha256(payload).hexdigest(),
        "gpu": "5090", "torch_version": "test",
    }))
    monkeypatch.setenv("HOLOMOTION_TORCH_CACHE_RECEIPT", str(receipt))
    monkeypatch.delenv("HOLOMOTION_TORCH_CACHE_ARCHIVE", raising=False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="test", cuda=SimpleNamespace(get_device_name=lambda _: "5090"),
        compiler=SimpleNamespace(load_cache_artifacts=lambda data:
                                 calls.append(data) or SimpleNamespace(artifacts={})),
    ))
    with cache.training_cache("cuda", benchmark=True):
        pass
    assert calls == [payload]
    monkeypatch.setenv("HOLOMOTION_TORCH_CACHE_ARCHIVE", "")
    with cache.training_cache("cuda", benchmark=True):
        pass
    assert calls == [payload]
