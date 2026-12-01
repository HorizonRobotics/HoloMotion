"""Check the public adapter against the released inference path on CUDA."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from holomotion.scripts.evaluation.supermimic_benchmark_policy import (
    TensorSuperMimic,
)
from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES

from convert_weights import convert
from tensor_adapter import HoloMotionPolicy


def inputs(policy, slots, generator, device):
    """Generate repeatable robot states and reference trajectories."""

    def noise(*shape):
        return torch.randn(shape, generator=generator, device=device)

    def quaternion(*shape):
        rotation = noise(*shape, 4) * 0.1
        rotation[..., 3] += 1
        return torch.nn.functional.normalize(rotation, dim=-1)

    state = SimpleNamespace(
        joint_position_rad=policy.default + 0.05 * noise(slots, 29),
        joint_velocity_rad_s=0.1 * noise(slots, 29),
        root_orientation_xyzw=quaternion(slots),
        root_angular_velocity_world_rad_s=0.2 * noise(slots, 3),
    )
    reference = SimpleNamespace(
        root_position_world_m=0.1 * noise(slots, 5, 3),
        root_orientation_xyzw=quaternion(slots, 5),
        joint_position_rad=policy.default + 0.05 * noise(slots, 5, 29),
    )
    return state, reference


def validate(checkpoint, device):
    """Compare observations, actions and partial resets for all 4096 slots."""
    root = Path(__file__).resolve().parent
    runtime = json.loads((root / "runtime.mjwarp.json").read_text())
    slots = 4096
    generator = torch.Generator(device=device).manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with TemporaryDirectory() as temporary:
        cache = Path(temporary)
        convert(root, runtime, checkpoint, cache, {}, device)
        args = (root, runtime, G1_JOINT_NAMES, slots, device, cache)
        adapted = HoloMotionPolicy(*args)
        released = TensorSuperMimic(*args, checkpoint=checkpoint)
        reset_slots = torch.arange(0, slots, 7, device=device)
        preserved = torch.ones(slots, dtype=torch.bool, device=device)
        preserved[reset_slots] = False
        for step in range(5):
            if step == 3:
                previous_actions = adapted.last[preserved].clone()
                adapted.reset(reset_slots)
                released.reset(reset_slots)
                torch.testing.assert_close(
                    adapted.last[preserved], previous_actions, rtol=0, atol=0
                )
                assert adapted.fresh.sum().item() == reset_slots.numel()
                assert adapted.fresh[reset_slots].all().item()
            state, reference = inputs(released, slots, generator, device)
            torch.testing.assert_close(
                adapted.observation(state, reference),
                released.observation(state, reference),
                rtol=0,
                atol=0,
            )
            actual = adapted.act(state, reference)
            expected = released.act(state, reference)
            assert actual.shape == (slots, 5, 29)
            assert torch.isfinite(actual).all().item()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return {
        "status": "passed",
        "checkpoint_sha256": runtime["weights_sha256"],
        "environments": slots,
        "consecutive_steps": 5,
        "reset_slots": reset_slots.numel(),
        "observation_max_abs_error": 0.0,
        "command_max_abs_error": 0.0,
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    options = parser.parse_args()
    print(json.dumps(validate(options.weights, options.device), indent=2))
