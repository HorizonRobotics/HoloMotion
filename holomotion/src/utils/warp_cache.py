"""Pack or restore a private Warp PTX cache before launching training.

The producer and consumer use the same Warp build and target architecture.
Warp selects versioned, content-addressed modules within the restored tree.
Pin the packer's printed SHA-256 in the job specification. A restore miss
leaves a fresh worker cache available for Warp's usual cold compilation.
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def fingerprint(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def validate_member(path):
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
        raise ValueError(f"Invalid Warp cache path {path}")
    if path.suffix not in {".cu", ".ptx", ".meta", ".lto"}:
        raise ValueError(f"Unsupported portable Warp cache file {path}")


def pack(source, archive):
    """Publish a complete new archive after the producer process exits."""
    source, archive = Path(source), Path(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as staging:
        temp = Path(staging) / "warp.tar.gz"
        count = 0
        with (
            temp.open("xb") as raw,
            gzip.GzipFile(
                fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=1
            ) as compressed,
            tarfile.open(fileobj=compressed, mode="w|") as tar,
        ):
            for path in sorted(source.rglob("*")):
                if path.is_symlink():
                    raise ValueError(f"Symlink in producer cache {path}")
                if path.is_dir():
                    continue
                relative = path.relative_to(source)
                validate_member(relative)
                if not path.is_file():
                    raise ValueError(f"Unexpected producer cache entry {path}")
                tar.add(path, arcname=relative, recursive=False)
                count += 1
        if not count:
            raise ValueError("Empty Warp cache")
        with temp.open("rb") as stream:
            digest = fingerprint(stream)
        size = temp.stat().st_size
        os.link(temp, archive)
    return dict(sha256=digest, bytes=size, files=count)


def restore(archive, expected_sha256, destination):
    """Verify before extraction and publish only to empty worker scratch."""
    destination = Path(destination)
    if destination.is_symlink() or (
        destination.exists() and any(destination.iterdir())
    ):
        raise ValueError("Warp cache destination must be empty worker scratch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        # Hash locally while sharing one read of the remote artifact.
        stage = Path(staging)
        cached = stage / "archive"
        with Path(archive).open("rb") as source, cached.open("xb") as target:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(4 << 20), b""):
                target.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("Warp cache archive SHA-256 mismatch")
        tree = stage / "tree"
        tree.mkdir()
        count = 0
        with tarfile.open(cached, "r:gz") as tar:
            for member in tar:
                path = Path(member.name)
                validate_member(path)
                if not member.isfile():
                    raise ValueError(f"Unexpected Warp cache member {path}")
                target = tree / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with (
                    tar.extractfile(member) as source,
                    target.open("xb") as output,
                ):
                    shutil.copyfileobj(source, output, length=4 << 20)
                count += 1
        if not count:
            raise ValueError("Empty Warp cache archive")
        os.replace(tree, destination)
    return count


def seed_worker_cache(archive, expected_sha256, destination):
    start = time.monotonic()
    try:
        result = dict(
            hit=True, files=restore(archive, expected_sha256, destination)
        )
    except (OSError, EOFError, ValueError, tarfile.TarError) as error:
        result = dict(
            hit=False, fallback="native compilation", reason=str(error)
        )
    result.update(phase="warp_cache_restore", seconds=time.monotonic() - start)
    print(json.dumps(result), flush=True)
    return result


def benchmark_cache_defaults(device):
    """Select the pinned dual-plant cache on compatible cluster workers."""
    if "HOLOMOTION_WARP_CACHE_ARCHIVE" in os.environ or not str(device).startswith("cuda"):
        return None
    receipt = os.environ.get("HOLOMOTION_WARP_CACHE_RECEIPT")
    if not receipt:
        return None
    pin = json.loads(Path(receipt).read_text())
    archive = Path(pin["archive"])
    if not archive.is_file():
        return None

    from importlib.metadata import version
    import torch

    if (torch.cuda.get_device_name(device) != pin["gpu"]
            or version("warp-lang").split("+", 1)[0] != pin["warp"]
            or version("mujoco-warp") != pin["mujoco_warp"]):
        return None
    return archive, pin["sha256"]


@contextmanager
def training_cache(*, defaults=None):
    """Seed this worker's private cache from a pinned archive."""
    default_archive, default_digest = defaults or (None, "")
    explicit = "HOLOMOTION_WARP_CACHE_ARCHIVE" in os.environ
    archive = os.environ.get("HOLOMOTION_WARP_CACHE_ARCHIVE", default_archive)
    if not archive:
        yield
        return
    digest = os.environ.get("HOLOMOTION_WARP_CACHE_SHA256", "") if explicit else default_digest
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        print(
            json.dumps(
                dict(
                    phase="warp_cache_restore",
                    hit=False,
                    fallback="native compilation",
                    reason="missing or invalid SHA-256",
                )
            ),
            flush=True,
        )
        yield
        return
    existing = os.environ.get("WARP_CACHE_PATH")
    if existing:
        seed_worker_cache(archive, digest, existing)
        yield
        return
    with tempfile.TemporaryDirectory(prefix="supermimic-warp-") as scratch:
        cache = Path(scratch) / "warp"
        seed_worker_cache(archive, digest, cache)
        os.environ["WARP_CACHE_PATH"] = str(cache)
        try:
            yield
        finally:
            os.environ.pop("WARP_CACHE_PATH", None)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    make = commands.add_parser("pack")
    make.add_argument("--cache-dir", required=True, type=Path)
    make.add_argument("--archive", required=True, type=Path)
    load = commands.add_parser("restore")
    load.add_argument("--cache-dir", required=True, type=Path)
    load.add_argument("--archive", required=True, type=Path)
    load.add_argument("--sha256", required=True)
    args = cli.parse_args(argv)
    start = time.monotonic()
    if args.action == "pack":
        result = pack(args.cache_dir, args.archive)
    else:
        seed_worker_cache(args.archive, args.sha256, args.cache_dir)
        return
    print(
        json.dumps(
            dict(
                phase="warp_cache_" + args.action,
                seconds=time.monotonic() - start,
                **result,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
