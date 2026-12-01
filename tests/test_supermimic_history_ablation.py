"""History qualification changes no Critic kernel or batch contract."""
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.config import (
    CRITIC_K2_FMA_CONTRACT,
    validate_critic_k2_fma_contract,
)
from holomotion.src.algo.supermimic.transformer import SharedTransformerPolicy
from holomotion.src.algo.supermimic.buffer import ReplayBuffer


@pytest.mark.parametrize("history", [8, 16, 32, 64])
def test_paged_history_contract(history):
    fields = dict(CRITIC_K2_FMA_CONTRACT)
    fields.update(hist=history, reference_compact=True,
                  reference_stationary_compact=True,
                  reference_storage="async", jax_execution="optimized",
                  critic_k2_fma=True)
    validate_critic_k2_fma_contract(SimpleNamespace(**fields))
    fields["pi_batch"] = 2048
    with pytest.raises(ValueError):
        validate_critic_k2_fma_contract(SimpleNamespace(**fields))


@pytest.mark.parametrize("history", [2, 12, 128])
def test_other_history_stays_rejected(history):
    fields = dict(CRITIC_K2_FMA_CONTRACT)
    fields.update(hist=history, reference_compact=True,
                  reference_stationary_compact=True,
                  reference_storage="async", jax_execution="optimized",
                  critic_k2_fma=True)
    with pytest.raises(ValueError):
        validate_critic_k2_fma_contract(SimpleNamespace(**fields))


@pytest.mark.parametrize("history", [16, 32, 64])
def test_actual_policy_and_replay_history(history):
    model = SharedTransformerPolicy(
        383, 292, hist=history, input_representation="heft_style",
        options={"num_fine_experts": 0, "top_k": 0},
    ).eval()
    assert model.hist == history
    with torch.no_grad():
        action = model(torch.zeros(2, history, 383), torch.zeros(2, 292))
    assert action.shape == (2, 29) and torch.isfinite(action).all()
    replay = ReplayBuffer(1000, 2, "cpu", mixed_actuators=True)
    replay.size = replay.ptr = 100
    for t in range(100):
        replay.data["f"][t].fill_(t)
        replay.data["ep_step"][t].fill_(t)
    _, sampled = replay.sample_starts(64, history)
    assert sampled["s"].shape[:2] == (64, history)
    assert sampled["f"].shape == (64, history)
    delta = sampled["f"][:, 1:] - sampled["f"][:, :-1]
    assert ((delta == 0) | (delta == 1)).all()
