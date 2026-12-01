"""Import or publish PyTorch compiler artifacts in the trainer process.

Set HOLOMOTION_TORCH_CACHE_EXPORT to a new archive path on the producer.
Pin its logged SHA-256, torch version and GPU model in the consumer job.
"""

import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def load_cache(torch, archive, device):
    return _load_pinned(torch, archive, device,
                        os.environ.get("HOLOMOTION_TORCH_CACHE_SHA256", ""),
                        os.environ.get("HOLOMOTION_TORCH_CACHE_VERSION"),
                        os.environ.get("HOLOMOTION_TORCH_CACHE_GPU"))


def _load_pinned(torch, archive, device, expected, version, gpu):
    if len(expected) != 64:
        raise ValueError("Missing pinned archive SHA-256")
    if version != str(torch.__version__):
        raise ValueError("PyTorch version differs from producer")
    if gpu != torch.cuda.get_device_name(device):
        raise ValueError("GPU model differs from producer")
    data = Path(archive).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Archive digest differs from producer")
    info = torch.compiler.load_cache_artifacts(data)
    if info is None:
        raise ValueError("PyTorch did not load compiler artifacts")
    return {key: len(items) for key, items in info.artifacts.items()}


def export_cache(torch, destination, device):
    result = torch.compiler.save_cache_artifacts()
    if result is None:
        raise ValueError("No compiler artifacts to export")
    data, _ = result
    path = Path(destination)
    with tempfile.NamedTemporaryFile(dir=path.parent) as handle:
        handle.write(data)
        handle.flush()
        os.link(handle.name, path)
    return dict(
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device),
    )


@contextmanager
def training_cache(device, *, benchmark=False):
    archive = os.environ.get("HOLOMOTION_TORCH_CACHE_ARCHIVE")
    destination = os.environ.get("HOLOMOTION_TORCH_CACHE_EXPORT")
    pin = None
    receipt = os.environ.get("HOLOMOTION_TORCH_CACHE_RECEIPT")
    if benchmark and archive is None and str(device).startswith("cuda") and receipt:
        pin = json.loads(Path(receipt).read_text())
        archive = pin["archive"]
    if not archive and not destination:
        yield
        return
    import torch

    if archive:
        started = time.monotonic()
        try:
            entries = (
                _load_pinned(torch, archive, device, pin["sha256"], pin["torch_version"], pin["gpu"])
                if pin else load_cache(torch, archive, device)
            )
            receipt = dict(hit=True, entries=entries)
        except (OSError, ValueError, RuntimeError, AttributeError) as error:
            receipt = dict(hit=False, reason=str(error))
        print(
            json.dumps(
                dict(
                    phase="torch_cache_restore",
                    seconds=time.monotonic() - started,
                    **receipt,
                )
            ),
            flush=True,
        )
    yield
    if destination:
        try:
            receipt = dict(
                saved=True, **export_cache(torch, destination, device)
            )
        except (OSError, ValueError, RuntimeError, AttributeError) as error:
            receipt = dict(saved=False, reason=str(error))
        print(
            json.dumps(dict(phase="torch_cache_export", **receipt)), flush=True
        )
