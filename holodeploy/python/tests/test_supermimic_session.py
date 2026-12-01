import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "session_menu", ROOT / "ops/runtime/supermimic_session.py"
)
SESSION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SESSION)


def artifacts(root, directory="transformer", kind="supermimic_transformer"):
    model = root / "supermimic_final" / directory
    (model / "clips").mkdir(parents=True)
    (model / "policy.onnx").write_bytes(b"test-model")
    (model / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "holodeploy.supermimic/1",
                "kind": kind,
                "model_sha256": hashlib.sha256(b"test-model").hexdigest(),
            }
        )
    )
    (model / "clips" / SESSION.DEFAULT_CLIP).write_bytes(b"test-clip")
    return model


def test_catalog_maps_models_and_pins_artifacts(tmp_path):
    artifacts(tmp_path)
    artifacts(tmp_path, "paper_dr_mlp", "supermimic_mlp")
    result = SESSION.catalog(tmp_path, ["transformer", "dr_mlp"], SESSION.DEFAULT_CLIP)
    assert result["version"] == 1
    first, second = result["policies"]
    assert second["controller"]["kind"] == "supermimic_mlp"
    assert second["controller"]["model"] == "/models/supermimic_final/paper_dr_mlp/policy.onnx"
    assert first["clip"]["sha256"] == hashlib.sha256(b"test-clip").hexdigest()
    assert first["controller"]["require_pinned_sha256"]
    assert not first["controller"]["allow_cpu_fallback"]


@pytest.mark.parametrize(
    "policies,clip",
    [([], "a.npz"), (["mlp", "mlp"], "a.npz"), (["unknown"], "a.npz"), (["mlp"], "../a.npz")],
)
def test_catalog_rejects_invalid_selection(tmp_path, policies, clip):
    with pytest.raises(ValueError):
        SESSION.catalog(tmp_path, policies, clip)


def test_catalog_never_repins_tampered_model(tmp_path):
    model = artifacts(tmp_path)
    (model / "policy.onnx").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        SESSION.catalog(tmp_path, ["transformer"], SESSION.DEFAULT_CLIP)


def test_client_sends_selection_only_and_does_not_claim_activation(tmp_path):
    path = tmp_path / "menu.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as server:
        server.bind(str(path))
        server.settimeout(2)
        messages = []

        def serve():
            data, peer = server.recvfrom(1024)
            messages.append(json.loads(data))
            server.sendto(b'{"version":1,"queued":"mlp","requires_remote_A":true}', peer)

        worker = threading.Thread(target=serve)
        worker.start()
        reply = SESSION.request(path, "select", "mlp")
        worker.join(timeout=3)
        assert messages == [{"version": 1, "op": "select", "policy": "mlp"}]
        assert reply["queued"] == "mlp"
        assert "selected_policy" not in reply


def test_new_launcher_help_is_read_only_and_run_requires_tty(tmp_path):
    launcher = ROOT / "ops/runtime/run_supermimic_session.sh"
    result = subprocess.run(["bash", str(launcher), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "run_supermimic.sh" in result.stdout
    base = tmp_path / "base"
    payload = base / "payloads/test"
    (payload / "ops/runtime").mkdir(parents=True)
    (payload / "configs/profiles").mkdir(parents=True)
    (payload / ".payload-sha256").touch()
    (payload / "ops/runtime/supermimic_session.py").touch()
    (payload / "configs/profiles/real_g1_supermimic_session.yaml").touch()
    (base / "current").symlink_to(payload)
    result = subprocess.run(
        ["bash", str(launcher), "run"],
        env=dict(os.environ, HOLODEPLOY_BASE=str(base)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "interactive terminal" in result.stderr
    assert not (base / "state").exists()
