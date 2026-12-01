import hashlib
import json
from types import SimpleNamespace

import pytest

from holomotion.scripts.training import supermimic_jax_site as sites


def arguments(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("example==1.0\n")
    archive = tmp_path / "site.tar.zst"
    archive.write_bytes(b"unverified")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            dict(
                format="supermimic_jax_site_v1",
                **sites.runtime_identity(),
                requirements_sha256=sites.sha256(requirements),
                archive_sha256=hashlib.sha256(b"expected").hexdigest(),
                archive_bytes=8,
            )
        )
    )
    return SimpleNamespace(
        receipt=receipt,
        receipt_sha256=sites.sha256(receipt),
        archive=archive,
        requirements=requirements,
        venv=tmp_path / "env",
        zstd="zstd",
    )


def test_corrupt_archive_releases_venv_path_for_wheel_fallback(tmp_path):
    args = arguments(tmp_path)
    with pytest.raises(ValueError, match="archive mismatch"):
        sites.restore(args)
    assert not args.venv.exists()


def test_receipt_and_lock_are_checked_before_reading_archive(tmp_path):
    args = arguments(tmp_path)
    args.archive.unlink()
    args.requirements.write_text("example==2.0\n")
    with pytest.raises(ValueError, match="requirements differ"):
        sites.restore(args)
    args.receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt SHA-256 mismatch"):
        sites.restore(args)
    assert not args.venv.exists()


def test_existing_venv_is_preserved(tmp_path):
    args = arguments(tmp_path)
    args.venv.mkdir()
    marker = args.venv / "previous"
    marker.write_text("intact")
    with pytest.raises(FileExistsError):
        sites.restore(args)
    assert marker.read_text() == "intact"


@pytest.mark.parametrize("payload", [b"x", b"abc", b"0123456789a"])
def test_split_archive_matches_original_bytes(tmp_path, payload):
    archive = tmp_path / "archive"
    archive.write_bytes(payload)
    parts = tmp_path / "parts"
    sites.split_archive(archive, parts)
    target = tmp_path / "assembled"
    digest = sites.assemble_archive(parts, target, len(payload))
    assert digest == sites.sha256(archive)
    assert target.read_bytes() == payload


@pytest.mark.parametrize("bad_part", [b"x", b"xx", b"xxx"])
def test_invalid_parts_leave_venv_available_for_fallback(tmp_path, bad_part):
    args = arguments(tmp_path)
    args.archive.write_bytes(b"expected")
    args.archive_parts = tmp_path / "parts"
    sites.split_archive(args.archive, args.archive_parts)
    (args.archive_parts / "site.part-1").write_bytes(bad_part)
    args.archive.unlink()
    with pytest.raises(ValueError, match="part|archive mismatch"):
        sites.restore(args)
    assert not args.venv.exists()
