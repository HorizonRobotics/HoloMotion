"""Local input attestation and output reservation for training stages."""

import hashlib
import os
from pathlib import Path


def verify_input_file(
    label, path, *, expected_bytes=None, expected_sha256=None, attest=False
):
    """Check local file identity without deserializing weights or data."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label}: expected a local file at {path}")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size == 0:
            raise ValueError(f"{label}: input file is empty: {path}")
        if expected_bytes is not None and size != int(expected_bytes):
            raise ValueError(
                f"{label}: file size differs from pinned metadata"
            )
        sha256 = None
        if expected_sha256 is not None or attest:
            digest = hashlib.sha256()
            while chunk := stream.read(8 << 20):
                digest.update(chunk)
            sha256 = digest.hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f"{label}: SHA256 differs from pinned metadata")
    return {"path": str(path), "bytes": size, "verified_sha256": sha256}


def require_new_output(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")


def reserve_output(output, *, distributed, rank, world):
    """Create the shared run directory exclusively on rank zero."""
    if world == 1:
        output.mkdir(parents=True, exist_ok=False)
        return
    failure = [None]
    if rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            failure[0] = str(error)
    distributed.broadcast_object_list(failure, src=0)
    if failure[0] is not None:
        raise RuntimeError(
            f"Could not reserve a new Model-Based RL output: {failure[0]}"
        )
