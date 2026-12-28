"""Exercise the export contract without downloading model weights."""

from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from holomotion.src.deploy.export import flow  # noqa: E402


@pytest.fixture
def checkpoint():
    contract = flow.TrajectoryContract(
        horizon=5,
        joint_names=flow.G1_METADATA["joint_names"].split(","),
        link_names=flow.COMMAND_LINKS,
    )
    return {
        "contract": asdict(contract),
        "training_config": {"flow_steps": 5},
        "model": {
            "architecture": "sparse_moe_flow",
            "latent_dim": 64,
            "top_k": 2,
            "n_layers": 1,
            "prior_encoder": {
                "encoder_token_dim": 512,
                "encoder_num_heads": 4,
                "encoder_num_layers": 6,
            },
        },
    }


def test_training_and_release_contract(checkpoint):
    contract, _ = flow.validate_checkpoint(checkpoint)
    checkpoint["inference"] = {"flow_steps": 5, "cfg_scale": 1.0}
    assert flow.validate_checkpoint(checkpoint)[0] == contract
    checkpoint["inference"]["flow_steps"] = 4
    with pytest.raises(ValueError, match="five flow steps"):
        flow.validate_checkpoint(checkpoint)


@pytest.mark.parametrize("names", ["joint_names", "link_names"])
def test_reject_wrong_order(checkpoint, names):
    checkpoint["contract"][names] = checkpoint["contract"][names][::-1]
    with pytest.raises(ValueError, match="order"):
        flow.validate_checkpoint(checkpoint)


def test_inference_weights():
    p = {"state_dict": {}, "ema_state_dict": {}}
    assert flow.inference_weights(p) == "state_dict"
    p["inference_weight_source"] = "ema_state_dict"
    assert flow.inference_weights(p) == "ema_state_dict"
    del p["ema_state_dict"]
    with pytest.raises(ValueError, match="missing"):
        flow.inference_weights(p)


def test_export_cases():
    cases = list(flow.make_cases())
    assert len(cases) == 16
    assert {case[0] for case in cases} == {1, 3, 5, 14}
    for mode, h, c, n in cases:
        assert h.shape == (1, 10, 93)
        assert c.shape == (1, 5, 143)
        assert n.shape == (1, 5, 228)
        assert c[0, 0, 126:140].sum() == mode
        assert not c[..., 142].any()
    assert not cases[-1][2][0, -1].any()


def test_no_overwrite_or_partial_output(tmp_path, monkeypatch):
    def fail(checkpoint, root):
        (root / "flow5.onnx").touch()
        raise ValueError("validation failed")

    monkeypatch.setattr(flow, "_export", fail)
    dest = tmp_path / "export"
    with pytest.raises(ValueError, match="validation failed"):
        flow.export_flow5(tmp_path / "source.pt", dest)
    assert not list(tmp_path.iterdir())
    dest.mkdir()
    with pytest.raises(FileExistsError):
        flow.export_flow5(tmp_path / "source.pt", dest)
