"""Build once from hash-locked wheels, or restore the resulting training venv.

Use the worker's base Python to run this script. The pack command installs the
locked library set on a compatible Linux CPU host. Record its JSON receipt in
the job specification alongside the SHA-256 of that receipt. The restore
command reads the shared archive once and runs pip check on the new venv.
Its nonzero exit lets the launcher fall back to the original wheel bootstrap.

Example (run using the Python ABI from the training image):

    python -m holomotion.scripts.training.supermimic_jax_site pack \
        --wheels "$WHEELS" --requirements "$LOCK" --output "$BUNDLE"
    python -m holomotion.scripts.training.supermimic_jax_site restore \
        --archive "$BUNDLE/site.tar.zst" --receipt "$BUNDLE/receipt.json" \
        --receipt-sha256 "$PINNED_RECEIPT_SHA256" --requirements "$LOCK" \
        --venv "$WORKER_SCRATCH/venv"

For object-store mounts, pack with --split-archive to also create four
parts and restore with --archive-parts "$BUNDLE/parts-v1" in place of --archive.
Both representations are checked against the same pinned whole-archive digest.
Publish the bundle once and pin its receipt digest in the job configuration.
After restore, use the new venv's Python for the original JAX runtime gate.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_identity():
    return dict(
        python_abi=sys.implementation.cache_tag,
        system=platform.system(),
        machine=platform.machine(),
    )


def isolated_env():
    return {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME")
    }


def part_ranges(size):
    """Offsets and names shared by pack and restore, for one archive."""
    if type(size) is not int or size <= 0:
        raise ValueError("Invalid archive size")
    width = (size + 3) // 4
    return [
        (f"site.part-{index}", start, min(width, size - start))
        for index, start in enumerate(range(0, size, width))
    ]


def copy_exact(source, target, remaining):
    while remaining:
        block = source.read(min(8 << 20, remaining))
        if not block:
            raise ValueError("Installed-site part truncated")
        target.write(block)
        remaining -= len(block)


def split_archive(archive, directory):
    directory.mkdir()
    with archive.open("rb") as source:
        for name, _, length in part_ranges(archive.stat().st_size):
            with (directory / name).open("xb") as part:
                copy_exact(source, part, length)


def assemble_archive(directory, target, size):
    ranges = part_ranges(size)
    with target.open("xb") as output:
        output.truncate(size)

    def copy_part(bounds):
        name, offset, length = bounds
        with (directory / name).open("rb") as source, target.open("r+b") as output:
            output.seek(offset)
            copy_exact(source, output, length)
            if source.read(1):
                raise ValueError("Installed-site part exceeds expected size")

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        list(pool.map(copy_part, ranges))
    return sha256(target)


def pack(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)
        site = root / "site"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--ignore-installed",
                "--no-compile",
                "--target",
                str(site),
                "--no-index",
                "--find-links",
                str(args.wheels),
                "--require-hashes",
                "-r",
                str(args.requirements),
            ],
            env=isolated_env(),
            check=True,
        )
        # Console entry points contain the builder's shebang. The isolated
        # learner imports the packages through its own worker interpreter.
        bundle = root / "bundle"
        bundle.mkdir()
        dest = bundle / "site.tar.zst"
        subprocess.run(
            [
                "tar",
                "-I",
                "zstd -T4 -8" if getattr(args, "split_archive", False) else "zstd -T4 -1",
                "--exclude=./bin",
                "-cf",
                str(dest),
                "-C",
                str(site),
                ".",
            ],
            check=True,
        )
        if getattr(args, "split_archive", False):
            split_archive(dest, bundle / "parts-v1")
        receipt = dict(
            format="supermimic_jax_site_v1",
            **runtime_identity(),
            requirements_sha256=sha256(args.requirements),
            archive_sha256=sha256(dest),
            archive_bytes=dest.stat().st_size,
        )
        manifest = bundle / "receipt.json"
        manifest.write_text(json.dumps(receipt, indent=2) + "\n")
        result = dict(receipt_sha256=sha256(manifest), **receipt)
        os.rename(bundle, args.output)
    return result


def restore(args):
    if sha256(args.receipt) != args.receipt_sha256:
        raise ValueError("Installed-site receipt SHA-256 mismatch")
    receipt = json.loads(args.receipt.read_text())
    expected = dict(
        format="supermimic_jax_site_v1",
        **runtime_identity(),
        requirements_sha256=sha256(args.requirements),
    )
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Installed-site runtime or requirements differ")
    # Each invocation owns a new environment. A failed restoration can never
    # mix a partially imported package with a successful cold installation.
    args.venv.parent.mkdir(parents=True, exist_ok=True)
    args.venv.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=args.venv.parent) as tmp:
            cached = Path(tmp) / "site.tar.zst"
            digest = hashlib.sha256()
            started = time.monotonic()
            parts = getattr(args, "archive_parts", None)
            if parts is not None:
                actual_sha256 = assemble_archive(parts, cached, receipt["archive_bytes"])
            else:
                with (
                    args.archive.open("rb") as source,
                    cached.open("xb") as target,
                ):
                    for block in iter(lambda: source.read(16 << 20), b""):
                        target.write(block)
                        digest.update(block)
                actual_sha256 = digest.hexdigest()
            if (
                cached.stat().st_size != receipt["archive_bytes"]
                or actual_sha256 != receipt["archive_sha256"]
            ):
                raise ValueError("Installed-site archive mismatch")
            copied = time.monotonic() - started
            subprocess.run(
                [sys.executable, "-m", "venv", str(args.venv)],
                env=isolated_env(),
                check=True,
            )
            python = args.venv / "bin/python"
            site = subprocess.check_output(
                [
                    str(python),
                    "-I",
                    "-c",
                    "import sysconfig; print(sysconfig.get_path('purelib'))",
                ],
                text=True,
            ).strip()
            subprocess.run(
                ["tar", "-I", args.zstd, "-xf", str(cached), "-C", site],
                check=True,
            )
            subprocess.run(
                [str(python), "-I", "-m", "pip", "check"],
                env=isolated_env(),
                check=True,
            )
        return dict(
            hit=True,
            archive_bytes=receipt["archive_bytes"],
            download_and_hash_s=copied,
        )
    except BaseException:
        shutil.rmtree(args.venv)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("pack")
    build.add_argument("--wheels", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    load = commands.add_parser("restore")
    load.add_argument("--receipt", type=Path, required=True)
    load.add_argument("--receipt-sha256", required=True)
    load.add_argument("--venv", type=Path, required=True)
    load.add_argument("--zstd", default="zstd")
    for command in (build, load):
        command.add_argument("--requirements", type=Path, required=True)
    build.add_argument("--split-archive", action="store_true")
    inputs = load.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archive", type=Path)
    inputs.add_argument("--archive-parts", type=Path)
    args = parser.parse_args(argv)
    start = time.monotonic()
    if args.action == "pack":
        result = pack(args)
    else:
        result = restore(args)
    print(
        json.dumps(
            dict(
                phase="jax_site_" + args.action,
                seconds=time.monotonic() - start,
                **result,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
