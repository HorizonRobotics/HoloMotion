import hashlib
import io
import os
import tarfile

import pytest

from holomotion.scripts.training import supermimic_warp_cache as cache


def test_pack_and_restore_new_worker_cache(tmp_path, monkeypatch):
    source = tmp_path / "producer" / "1.18.0" / "wp_example"
    source.mkdir(parents=True)
    (source / "wp_example.sm120.ptx").write_bytes(b"reference PTX")
    archive = tmp_path / "seed.tar.gz"
    record = cache.pack(source.parents[1], archive)
    monkeypatch.delenv("WARP_CACHE_PATH", raising=False)
    monkeypatch.setenv("HOLOMOTION_WARP_CACHE_ARCHIVE", str(archive))
    monkeypatch.setenv("HOLOMOTION_WARP_CACHE_SHA256", record["sha256"])
    with cache.training_cache():
        from pathlib import Path

        scratch = Path(os.environ["WARP_CACHE_PATH"])
        assert (
            scratch / "1.18.0/wp_example/wp_example.sm120.ptx"
        ).read_bytes() == b"reference PTX"
    assert "WARP_CACHE_PATH" not in os.environ
    assert not scratch.exists()
    with pytest.raises(FileExistsError):
        cache.pack(source.parents[1], archive)


@pytest.mark.parametrize(
    "bad_member", ["../escape.ptx", "/absolute/file.ptx", "1.18.0/link.ptx"]
)
def test_invalid_member_cannot_publish_partial_cache(tmp_path, bad_member):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("1.18.0/wp_ok.sm120.ptx")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
        bad = tarfile.TarInfo(bad_member)
        if "link" in bad_member:
            bad.type = tarfile.SYMTYPE
            bad.linkname = "../outside"
        tar.addfile(bad)
    expected = hashlib.sha256(archive.read_bytes()).hexdigest()
    destination = tmp_path / "worker"
    destination.mkdir()
    assert (
        cache.seed_worker_cache(archive, expected, destination)["hit"] is False
    )
    assert list(destination.iterdir()) == []


def test_hash_miss_preserves_existing_worker_files(tmp_path):
    archive = tmp_path / "seed.tar.gz"
    archive.write_bytes(b"wrong bytes")
    destination = tmp_path / "worker"
    assert not cache.seed_worker_cache(archive, "0" * 64, destination)["hit"]
    assert not destination.exists()
    destination.mkdir()
    marker = destination / "existing"
    marker.write_text("previous")
    assert not cache.seed_worker_cache(archive, "0" * 64, destination)["hit"]
    assert marker.read_text() == "previous"


def test_benchmark_cache_default_and_explicit_disable(tmp_path, monkeypatch):
    producer = tmp_path / "producer"
    module = producer / "1.18.0" / "wp_test" / "wp_test.sm120.ptx"
    module.parent.mkdir(parents=True)
    module.write_bytes(b"dual-plant PTX")
    archive = tmp_path / "dual.tar.gz"
    pin = cache.pack(producer, archive)
    destination = tmp_path / "worker"
    monkeypatch.setenv("WARP_CACHE_PATH", str(destination))
    monkeypatch.setenv("HOLOMOTION_WARP_CACHE_ARCHIVE", "")
    with cache.training_cache(defaults=(archive, pin["sha256"])):
        assert not destination.exists()
    monkeypatch.delenv("HOLOMOTION_WARP_CACHE_ARCHIVE")
    with cache.training_cache(defaults=(archive, pin["sha256"])):
        assert (destination / module.relative_to(producer)).read_bytes() == module.read_bytes()
