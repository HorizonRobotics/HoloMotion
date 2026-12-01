"""Composite-step averaging and independently matched evaluation contracts."""

import copy

import pytest
import torch
from holomotion.src.algo.supermimic.joint_optimizer import make_muon_optimizer
from holomotion.src.algo.supermimic.networks import WorldModel
from holomotion.src.algo.supermimic.policy_ema import (
    PolicyEMA,
    paired_evaluation_summary,
)


def setup():
    torch.manual_seed(431)
    model = WorldModel(hidden=(16, 16, 16), context_extra=1)
    opt = make_muon_optimizer(model, lr=4e-4)
    ema = PolicyEMA(model, opt, 0.75)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    return model, opt, ema


def test_composite_step_averages_after_both_updates_once():
    model, opt, ema = setup()
    before = copy.deepcopy(ema.shadow)
    calls = []
    handle = opt.register_step_post_hook(
        lambda optimizer, args, kwargs: calls.append(
            (len(optimizer.muon.state), len(optimizer.adam.state))
        )
    )
    opt.step()
    assert len(calls) == 1 and all(calls[0])
    for name, p in model.named_parameters():
        torch.testing.assert_close(
            ema.shadow[name], torch.lerp(before[name], p, 0.25)
        )
    handle.remove()
    opt.step()
    assert len(calls) == 1


def test_failed_composite_step_does_not_update_ema(monkeypatch):
    model, opt, ema = setup()
    before = copy.deepcopy(ema.shadow)

    def fail():
        raise RuntimeError("injected child optimizer failure")

    monkeypatch.setattr(opt.adam, "step", fail)
    with pytest.raises(RuntimeError, match="injected"):
        opt.step()
    for name in before:
        assert torch.equal(before[name], ema.shadow[name])


def rows():
    return [
        dict(
            policy_weights=kind,
            actuator_model=mode,
            vector_steps=20000,
            active_training_s=1000.0,
            evaluation_protocol=dict(
                model_sha256=mode, implementation="fixed"
            ),
            evaluation_mode="deterministic",
            reward_denominator="full_clip",
            evaluated_clips=1,
            clips=[dict(name="clip", planned_steps=100)],
        )
        for kind in ("pi", "pi_ema")
        for mode in ("implicit_pd", "unitree")
    ]


def test_complete_pair_keeps_raw_and_ema_separate():
    result = paired_evaluation_summary(
        rows(), ("implicit_pd", "unitree"), decay=0.999
    )
    assert result["reference_weights"] == "pi"
    assert result["candidate_weights"] == "pi_ema"
    assert set(result["weights"]["pi"]) == {"implicit_pd", "unitree"}
    assert set(result["weights"]["pi_ema"]) == {"implicit_pd", "unitree"}


def test_runtime_dispatch_counts_do_not_change_protocol_identity():
    data = rows()
    for i, row in enumerate(data):
        row["evaluation_protocol"]["actual_tiled_dispatch_counts"] = {
            "qualified_kernel": 27 + i,
        }
    before = copy.deepcopy(data)
    result = paired_evaluation_summary(
        data, ("implicit_pd", "unitree"), decay=0.999
    )
    assert data == before
    assert (
        result["weights"]["pi"]["unitree"]["evaluation_protocol"][
            "actual_tiled_dispatch_counts"
        ]
        != result["weights"]["pi_ema"]["unitree"]["evaluation_protocol"][
            "actual_tiled_dispatch_counts"
        ]
    )


@pytest.mark.parametrize("value", [-1, 1.5, True, "27", None])
def test_invalid_runtime_dispatch_counts_are_rejected(value):
    data = rows()
    for row in data:
        row["evaluation_protocol"]["actual_tiled_dispatch_counts"] = {
            "qualified_kernel": value,
        }
    with pytest.raises(ValueError, match="runtime dispatch"):
        paired_evaluation_summary(
            data, ("implicit_pd", "unitree"), decay=0.999
        )


@pytest.mark.parametrize(
    "key", ["model_sha256", "implementation", "new_static_field"]
)
def test_static_protocol_remains_strict_when_counts_differ(key):
    data = rows()
    for i, row in enumerate(data):
        row["evaluation_protocol"]["actual_tiled_dispatch_counts"] = {
            "kernel": i
        }
    data[-1]["evaluation_protocol"][key] = "changed"
    with pytest.raises(ValueError, match="evaluation_protocol"):
        paired_evaluation_summary(
            data, ("implicit_pd", "unitree"), decay=0.999
        )


def test_one_sided_missing_dispatch_observations_is_rejected():
    data = rows()
    data[-1]["evaluation_protocol"]["actual_tiled_dispatch_counts"] = {
        "kernel": 1
    }
    with pytest.raises(ValueError, match="observations missing"):
        paired_evaluation_summary(
            data, ("implicit_pd", "unitree"), decay=0.999
        )


@pytest.mark.parametrize(
    "change", ["time", "protocol", "clip", "duplicate", "missing"]
)
def test_incomparable_evaluation_is_rejected(change):
    data = rows()
    if change == "time":
        data[-1]["active_training_s"] += 1
    elif change == "protocol":
        data[-1]["evaluation_protocol"]["model_sha256"] = "other"
    elif change == "clip":
        data[-1]["clips"][0]["name"] = "other"
    elif change == "duplicate":
        data.append(copy.deepcopy(data[-1]))
    else:
        data.pop()
    with pytest.raises(ValueError):
        paired_evaluation_summary(
            data, ("implicit_pd", "unitree"), decay=0.999
        )
