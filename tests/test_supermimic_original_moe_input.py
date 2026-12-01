"""Original actor field parity, gradients, noise and matched initialization."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.env.reference_tracking.mdp import OBS_NOISE
from holomotion.src.env.reference_tracking.moe_observation import (
    add_sensor_noise,
    observation,
    prepare_reference,
)
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_quat,
    quat_to_mat,
)
from holomotion.src.motion_tracking.actor_observation import (
    MotionActorObservationInput,
    build_motion_actor_observation_torch,
)


def fixture(stride=1):
    torch.manual_seed(123)
    frames = 32
    quaternion = torch.randn(frames, 4)
    quaternion /= quaternion.norm(dim=-1, keepdim=True)
    motion = SimpleNamespace(
        goal_stride=stride,
        root_p=torch.randn(frames, 3),
        root_R=quat_to_mat(quaternion),
        q=torch.randn(frames, 29),
        clip_start=torch.tensor([0]),
        clip_len=torch.tensor([frames]),
    )
    motion.future_frames = lambda f, k: (
        f.unsqueeze(-1) + 1 + torch.arange(k) * stride
    ).clamp_max(frames - 1)
    prepare_reference(motion)
    return motion


@pytest.mark.parametrize("stride", [1, 2])
def test_original_term_order_and_canonical_values(stride):
    motion = fixture(stride)
    frame = torch.tensor([0, 3, 12, 28, 31])
    batch = len(frame)
    quat = torch.randn(batch, 4)
    quat /= quat.norm(dim=-1, keepdim=True)
    rotation = quat_to_mat(quat)
    q, qd, previous = (torch.randn(batch, 29) for _ in range(3))
    angular = torch.randn(batch, 3)
    default = torch.randn(29)
    state = (
        torch.randn(batch, 3),
        rotation,
        torch.randn(batch, 3),
        angular,
        q,
        qd,
    )
    actual = observation(state, previous, frame, motion, default)
    expected = []
    qpos = torch.cat((motion.root_p, mat_to_quat(motion.root_R), motion.q), -1)
    # Derive every dense 50 Hz frame before selecting spaced future slots.
    last_offset = 1 + 9 * stride
    for i, f in enumerate(frame.tolist()):
        context = torch.arange(f - 1, f + last_offset + 2).clamp(
            0, len(qpos) - 1
        )
        expected.append(
            (
                i,
                build_motion_actor_observation_torch(
                    MotionActorObservationInput(
                        reference_qpos=qpos[context],
                        robot_root_quat_wxyz=quat[i : i + 1],
                        robot_root_angvel_local=(
                            rotation[i : i + 1].transpose(-1, -2)
                            @ angular[i : i + 1, :, None]
                        ).squeeze(-1),
                        robot_dof_pos=q[i : i + 1],
                        robot_dof_vel=qd[i : i + 1],
                        last_action=previous[i : i + 1],
                        default_dof_pos=default[None],
                    ),
                    current_index=1,
                    num_future_frames=last_offset,
                )[0],
            )
        )
    assert actual.shape == (batch, 604)
    # Every original term, including each future term block, is compared.
    widths = [3, 3, 3, 29, 1, 2, 3, 3, 29, 29, 29, 290, 10, 30, 30, 30, 20, 60]
    for i, reference in expected:
        current = reference[:134]
        future = reference[134:]
        terms = future.split([last_offset * w for w in [29, 1, 3, 3, 3, 2, 6]])
        reference = torch.cat(
            [current]
            + [
                term.reshape(last_offset, -1)[::stride].flatten()
                for term in terms
            ]
        )
        start = 0
        for width in widths:
            torch.testing.assert_close(
                actual[i, start : start + width],
                reference[start : start + width],
                atol=4e-5,
                rtol=4e-5,
            )
            start += width
        assert start == 604
    # Last-frame repetition includes absolute future height and q, not zeros.
    tail = actual[-1]
    torch.testing.assert_close(tail[134:424].reshape(10, 29)[-1], motion.q[-1])
    torch.testing.assert_close(tail[424:434][-1], motion.root_p[-1, 2])


@pytest.mark.parametrize("stride", [1, 2])
def test_history_and_imagination_gradients(stride):
    motion = fixture(stride)
    for key in (
        "root_R",
        "root_p",
        "q",
        "actor_ref_linear",
        "actor_ref_angular",
    ):
        setattr(motion, key, getattr(motion, key).double())
    frame = torch.tensor([[2, 3, 4], [6, 7, 8]])
    quaternion = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    rotation = quat_to_mat(quaternion / quaternion.norm(dim=-1, keepdim=True))
    angular = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)
    q = torch.randn(2, 3, 29, dtype=torch.float64, requires_grad=True)
    qd = torch.randn(2, 3, 29, dtype=torch.float64, requires_grad=True)
    previous = torch.randn(2, 3, 29, dtype=torch.float64, requires_grad=True)
    state = (
        torch.zeros(2, 3, 3),
        rotation,
        torch.zeros(2, 3, 3),
        angular,
        q,
        qd,
    )
    result = observation(state, previous, frame, motion, torch.zeros(29))
    assert result.shape == (2, 3, 604)
    weights = torch.linspace(0.1, 1.0, 604, dtype=torch.float64)
    grads = torch.autograd.grad(
        (result * weights).sum(), (quaternion, angular, q, qd, previous)
    )
    for grad in grads:
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    # Independently check the orientation chain with centered differences.
    index = (0, 0, 1)
    epsilon = 1e-6
    values = []
    for sign in (-1, 1):
        changed = quaternion.detach().clone()
        changed[index] += sign * epsilon
        rotation_updated = quat_to_mat(
            changed / changed.norm(dim=-1, keepdim=True)
        )
        altered = (state[0], rotation_updated, state[2], angular, q, qd)
        values.append(
            (
                observation(altered, previous, frame, motion, torch.zeros(29))
                * weights
            ).sum()
        )
    torch.testing.assert_close(
        grads[0][index],
        (values[1] - values[0]) / (2 * epsilon),
        atol=2e-6,
        rtol=2e-6,
    )


def test_sensor_noise_keeps_reference_clean_and_rng_order():
    obs = torch.zeros(2, 3, 604)
    torch.manual_seed(52)
    original = (2 * torch.rand(2, 3, 93) - 1) * OBS_NOISE[:93]
    rng = torch.get_rng_state()
    torch.manual_seed(52)
    actual = add_sensor_noise(obs, OBS_NOISE)
    assert torch.equal(rng, torch.get_rng_state())
    assert not actual[..., :41].any() and not actual[..., 134:].any()
    for new, old in [
        (slice(41, 44), slice(61, 64)),
        (slice(44, 47), slice(58, 61)),
        (slice(47, 76), slice(0, 29)),
        (slice(76, 105), slice(29, 58)),
        (slice(105, 134), slice(64, 93)),
    ]:
        assert torch.equal(actual[..., new], original[..., old])


@pytest.mark.parametrize("hist", [16, 20, 24, 28, 32])
def test_matched_fresh_initialization_and_body_architecture(hist):
    from holomotion.src.algo.supermimic.networks import Critic, WorldModel
    from holomotion.src.algo.supermimic.transformer import (
        SharedTransformerPolicy,
    )
    from holomotion.src.env.reference_tracking.mdp import CRITIC_EXTRA, INV_DIM

    def initialize(original):
        torch.manual_seed(0)
        world = WorldModel()
        actor = SharedTransformerPolicy(
            604 if original else 93,
            730,
            hist=hist,
            kv_reuse=True,
            input_representation="original_moe" if original else "supermimic",
        )
        critic = Critic(INV_DIM + CRITIC_EXTRA + 730)
        return world, actor, critic, torch.get_rng_state()

    before = initialize(False)
    after = initialize(True)
    assert torch.equal(before[-1], after[-1])
    for left, right in ((before[0], after[0]), (before[2], after[2])):
        for key, value in left.state_dict().items():
            assert torch.equal(value, right.state_dict()[key])
    changed = []
    for key, value in before[1].named_parameters():
        other = dict(after[1].named_parameters())[key]
        if value.shape != other.shape or not torch.equal(value, other):
            changed.append(key)
    assert changed == ["net.obs_embed.0.weight", "net.obs_embed.0.bias"]
    assert sum(p.numel() for p in after[1].parameters()) == 3752093
    assert sum(p.numel() for p in before[1].parameters()) == 4200605
    for key in (
        "d_model",
        "n_heads",
        "n_kv_heads",
        "n_layers",
        "num_shared_experts",
        "num_fine_experts",
        "top_k",
        "ff_mult",
    ):
        assert getattr(before[1].net, key) == getattr(after[1].net, key)
    actor = after[1]
    obs = torch.randn(2, 604)
    goal = torch.randn(2, 730)
    assert torch.equal(actor._token(obs, goal), actor.obs_norm(obs))
    assert torch.equal(actor._token(obs, goal), actor._token(obs, goal * 4))
