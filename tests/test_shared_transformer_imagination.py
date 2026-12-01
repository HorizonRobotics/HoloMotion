"""Ablation must preserve actions and temporal/parameter gradients."""

import copy

import pytest
import torch

from holomotion.src.algo.supermimic.transformer import SharedTransformerPolicy


def small(reuse, fine_experts=0, top_k=0):
    return SharedTransformerPolicy(
        7,
        5,
        3,
        kv_reuse=reuse,
        options=dict(
            num_fine_experts=fine_experts,
            top_k=top_k,
            d_model=16,
            n_heads=4,
            n_kv_heads=2,
            obs_embed_mlp_hidden=32,
            max_ctx_len=4,
            rope_max_seq_len=64,
        ),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "fine_experts,top_k", [(0, 0), (1, 1), (2, 2), (4, 2), (8, 2)]
)
def test_recompute_and_kv_match_actions_and_all_gradients_through_wrap(
    dtype, fine_experts, top_k
):
    torch.manual_seed(13)
    # Routed training uses AMP with FP32 master weights, rather than BF16
    # parameter-gradient accumulation. Mirror that contract on CPU.
    amp = dtype == torch.bfloat16 and fine_experts > 0
    storage_dtype = torch.float32 if amp else dtype
    a = small(False, fine_experts, top_k).to(storage_dtype)
    b = copy.deepcopy(a)
    b.kv_reuse = True
    obs = torch.randn(2, 9, 7, dtype=storage_dtype)
    goal = torch.randn(2, 9, 5, dtype=storage_dtype)
    outputs, inputs = [], []
    for model in (a, b):
        x, g = obs.clone().requires_grad_(), goal.clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            model.begin_imagination(x[:, :3], g[:, :3])
            ys = torch.stack(
                [model.imagined_action(x[:, t], g[:, t]) for t in range(2, 9)],
                1,
            )
        ys.square().sum().backward()
        outputs.append(ys.detach())
        inputs.append((x.grad, g.grad))
        assert x.grad[:, :2].abs().sum() > 0
        model.end_imagination()
    tol = (
        dict(rtol=0.08, atol=1e-4)
        if dtype == torch.bfloat16
        else dict(rtol=2e-4, atol=1e-7)
    )
    torch.testing.assert_close(outputs[0], outputs[1], **tol)
    for x, y in zip(inputs[0], inputs[1], strict=True):
        torch.testing.assert_close(x, y, **tol)
    for (n, x), (m, y) in zip(
        a.named_parameters(), b.named_parameters(), strict=True
    ):
        assert n == m and x.grad is not None and y.grad is not None
        torch.testing.assert_close(x.grad, y.grad, **tol)


def test_stream_reset_and_imagination_leave_other_state_untouched():
    torch.manual_seed(31)
    model = small(True)
    x, g = torch.randn(2, 8, 7), torch.randn(2, 8, 5)
    with torch.no_grad():
        model.begin_rollout()
        for t in range(7):
            model.rollout_action(x[:, t], g[:, t])
        old = tuple(v.clone() for v in model._rollout)
        model.begin_imagination(x[:, :3], g[:, :3])
        model.imagined_action(x[:, 2], g[:, 2])
        model.end_imagination()
        for v, w in zip(old, model._rollout, strict=True):
            torch.testing.assert_close(v, w, rtol=0, atol=0)
        result = model.rollout_action(
            x[:, 7], g[:, 7], torch.tensor([True, False])
        )
        model.begin_rollout()
        fresh = model.rollout_action(x[:1, 7], g[:1, 7])
        torch.testing.assert_close(result[:1], fresh, rtol=1e-5, atol=1e-7)


def test_supermimic_input_parameter_count():
    with torch.device("meta"):
        model = SharedTransformerPolicy(93, 730)
    assert sum(p.numel() for p in model.parameters()) == 4200605
    assert (
        sum(p.numel() for p in model.net.layers[0].mlp.parameters()) == 394240
    )


@pytest.mark.parametrize(
    "count,top_k,parameters",
    [
        (0, 0, 3752093),
        (1, 1, 4145309),
        (2, 2, 4539549),
        (4, 2, 5327005),
        (8, 2, 6901917),
    ],
)
def test_routed_capacity_preserves_common_initialization_and_rng(
    count, top_k, parameters
):
    torch.manual_seed(19)
    baseline = SharedTransformerPolicy(
        604, 730, input_representation="original_moe"
    )
    expected_rng = torch.get_rng_state()
    torch.manual_seed(19)
    routed = SharedTransformerPolicy(
        604,
        730,
        input_representation="original_moe",
        options=dict(num_fine_experts=count, top_k=top_k),
    )
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert sum(p.numel() for p in routed.parameters()) == parameters
    state = routed.state_dict()
    for name, value in baseline.state_dict().items():
        routed_name = (
            name.replace(".mlp.", ".shared_experts.") if count else name
        )
        torch.testing.assert_close(state[routed_name], value, rtol=0, atol=0)
    if count:
        layer = routed.net.layers[0]
        assert layer.gate_up_proj.shape == (count, 512, 512)
        assert layer.down_proj.shape == (count, 256, 512)


@pytest.mark.parametrize("count,top_k", [(1, 1), (2, 2), (4, 2), (8, 2)])
def test_sparse_loop_matches_selected_expert_computation_and_gradients(
    count, top_k
):
    torch.manual_seed(23)
    layer = small(True, count, top_k).net.layers[0]
    x = torch.randn(2, 3, 16)
    indices = torch.topk(layer.router(x), top_k, dim=-1).indices
    scores = torch.softmax(layer.router(x).gather(-1, indices).float(), -1)
    results, gradients = [], []
    for implementation in (
        layer._compute_sparse_experts,
        layer._compute_with_topk_selection,
    ):
        token = x.clone().requires_grad_()
        weights = scores.detach().clone().requires_grad_()
        output = implementation(token, indices, weights)
        gradients.append(
            torch.autograd.grad(
                output.square().sum(),
                (token, weights, layer.gate_up_proj, layer.down_proj),
            )
        )
        results.append(output)
    torch.testing.assert_close(results[0], results[1], rtol=2e-5, atol=1e-6)
    for a, b in zip(gradients[0], gradients[1], strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-6)
