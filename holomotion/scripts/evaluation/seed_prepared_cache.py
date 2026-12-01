"""Stage published SEED poses from bucket storage onto worker scratch."""

import fcntl
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

CACHE_KEY = "289a3c3bb3890f12acfbe8f2fe018c9bd1c1772623418e010e7c1336d7cc635f"
POSES_SHA256 = (
    "0b34d218c9ae98b755de9232f83da6708137681ce953f6d5c97f28f1b916274d"
)


def stage(source, cache, model):
    reference = json.loads(
        (model / "validation/seed-evaluation.json").read_text()
    )["dataset_identity"]
    meta = json.loads((source / "dataset.json").read_text())
    for key, value in reference.items():
        if key != "preparation" and meta.get(key) != value:
            raise ValueError(
                f"SEED cache differs from published baseline: {key}"
            )
    with gzip.open(
        model / "MotionChallenge-Core/suites/seed/selection.jsonl.gz", "rt"
    ) as stream:
        rows = [json.loads(line) for line in stream]
    start = 0
    if (
        len(rows) != len(meta["names"])
        or len(rows) != len(meta["lengths"])
        or len(rows) != len(meta["starts"])
    ):
        raise ValueError("Incomplete SEED cache index")
    for i, row in enumerate(rows):
        if (meta["names"][i], meta["starts"][i], meta["lengths"][i]) != (
            row["path"],
            start,
            row["frames"],
        ):
            raise ValueError(f"SEED cache index mismatch at row {i}")
        start += row["frames"]
    dest = cache / CACHE_KEY
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = dest / "dataset.json"
        if receipt.exists():
            if json.loads(receipt.read_text()) != meta:
                # Locally built and deposited caches may differ only in
                # recorded timing.
                local = json.loads(receipt.read_text())
                if {k: v for k, v in local.items() if k != "preparation"} != {
                    k: v for k, v in meta.items() if k != "preparation"
                }:
                    raise ValueError(
                        "Existing cache index differs from published data"
                    )
            return  # Core verifies the pose file on every run.
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            tmp = Path(tmp)
            sha = hashlib.sha256()
            with (
                (tmp / "poses.npy").open("wb") as out,
                (source / "poses.npy").open("rb") as src,
            ):
                for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
                    sha.update(block)
                    out.write(block)
            if sha.hexdigest() != POSES_SHA256:
                raise ValueError(
                    "Prepared SEED poses differ from published baseline"
                )
            (tmp / "dataset.json").write_text(json.dumps(meta))
            os.replace(tmp / "poses.npy", dest / "poses.npy")
            os.replace(tmp / "dataset.json", receipt)
