"""Differential CUDA gate for all anomaly bits and float32 threshold edges."""

import pytest
import torch


@pytest.mark.parametrize("scale_range", [None, (-72, 65)])
def test_fused_detector_matches_torch_at_thresholds_and_nonfinite_states(
    scale_range,
):
    wp = pytest.importorskip("warp")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for native guard")
    from holomotion.src.env.reference_tracking.physics_sanity import (
        PhysicalSanity,
    )
    from holomotion.src.env.reference_tracking.physics_sanity_kernels import (
        detect_worlds,
    )

    wp.init()
    device = "cuda:0"
    count = 65536
    generator = torch.Generator(device=device).manual_seed(4302)
    policy = PhysicalSanity([40.0] * 29, [[-3.0, 3.0]] * 29, device=device)
    qpos = torch.randn(count, 36, generator=generator, device=device)
    if scale_range is None:
        qpos[:, 3:7] /= qpos[:, 3:7].norm(dim=-1, keepdim=True)
    else:
        qpos *= torch.exp2(
            torch.randint(
                *scale_range, qpos.shape, generator=generator, device=device
            ).float()
        )
    qvel = torch.randn(count, 35, generator=generator, device=device) * 30
    if scale_range is not None:
        qvel *= torch.exp2(
            torch.randint(
                *scale_range, qvel.shape, generator=generator, device=device
            ).float()
        )
    fields = [
        torch.randn(
            count, 29 if i < 2 else 35, generator=generator, device=device
        )
        for i in range(6)
    ]
    overflow = (torch.arange(count, device=device) % 1024).int()
    capacity = 0x1F
    # Both sides of every hinge, speed and quaternion threshold.
    row = 0
    for joint in range(29):
        for bound in (policy.joint_low[joint], policy.joint_high[joint]):
            for toward in (float("-inf"), float("inf")):
                qpos[row, joint + 7] = torch.nextafter(
                    bound, torch.full_like(bound, toward)
                )
                row += 1
        for bound in (policy.joint_speed[joint], -policy.joint_speed[joint]):
            for toward in (float("-inf"), float("inf")):
                qvel[row, joint + 6] = torch.nextafter(
                    bound, torch.full_like(bound, toward)
                )
                row += 1
    for coordinate in range(3):
        for bound in (-100.0, 100.0):
            for toward in (float("-inf"), float("inf")):
                value = torch.tensor(bound, device=device)
                qvel[row, coordinate] = torch.nextafter(
                    value, torch.full_like(value, toward)
                )
                row += 1
    for bound in (0.5, 1.5):
        value = torch.tensor(bound, device=device).sqrt()
        for toward in (float("-inf"), float("inf")):
            qpos[row, 3:7] = 0
            qpos[row, 3] = torch.nextafter(
                value, torch.full_like(value, toward)
            )
            row += 1
    for bound in (-policy.angular_speed, policy.angular_speed):
        for toward in (float("-inf"), float("inf")):
            qvel[row, 3:6] = 0
            value = torch.tensor(bound, device=device)
            qvel[row, 3] = torch.nextafter(
                value, torch.full_like(value, toward)
            )
            row += 1
    for tensor in (qpos, qvel, *fields):
        for coordinate in range(tensor.shape[1]):
            for bad in (float("nan"), float("inf"), float("-inf")):
                tensor[row, coordinate] = bad
                row += 1
    # Include exact boundaries and all-bits combinations.
    qpos[1000, 3:7] = torch.tensor([0.5, 0.5, 0.0, 0.0], device=device)
    qpos[1001, 3:7] = torch.tensor([1.0, 0.5, 0.5, 0.0], device=device)
    qpos[1002, 7:] = policy.joint_low
    qpos[1003, 7:] = policy.joint_high
    qvel[1004, 6:] = policy.joint_speed
    qvel[1005, 6:] = -policy.joint_speed
    qvel[1006, :3] = policy.linear_speed
    qvel[1007, :3] = -policy.linear_speed
    qvel[1008, 3:6] = torch.tensor(
        [policy.angular_speed, 0.0, 0.0], device=device
    )
    qvel[2000:3000] = float("inf")
    qpos[2500:3500] = float("nan")
    for phase in (0, 1, 2):
        invalid = torch.arange(count, device=device) % 7 == 0
        reason = torch.full((count,), 4, device=device, dtype=torch.int32)
        first_step = torch.full_like(reason, 1)
        first_phase = torch.full_like(reason, 0)
        new_event = torch.zeros_like(invalid)
        needs_quarantine = torch.zeros(1, dtype=torch.int32, device=device)
        bits = policy.native_reasons(qpos, qvel)
        control_bad = ~torch.isfinite(fields[0]).all(-1) | ~torch.isfinite(
            fields[1]
        ).all(-1)
        if phase == 2:
            for value in fields[2:]:
                control_bad |= ~torch.isfinite(value).all(-1)
        bits = bits + control_bad.int() * 64
        if phase == 2:
            bits = bits + ((overflow & capacity) != 0).int() * 128
        expected_new = (bits != 0) & ~invalid
        expected = (
            invalid | (bits != 0),
            reason | bits,
            torch.where(expected_new, 3, first_step),
            torch.where(expected_new, phase, first_phase),
            expected_new,
            (invalid | (bits != 0)).any().int().reshape(1),
        )
        quaternion = qpos[:, 3:7].square().sum(-1)
        angular = qvel[:, 3:6].square().sum(-1)
        reference_quaternion = quaternion.clone()
        reference_angular = angular.clone()
        arrays = [
            qpos,
            qvel,
            *fields,
            overflow,
            policy.joint_low,
            policy.joint_high,
            policy.joint_speed,
            quaternion,
            angular,
        ]
        outputs = [
            invalid,
            reason,
            first_step,
            first_phase,
            new_event,
            needs_quarantine,
        ]
        with wp.ScopedStream(
            wp.stream_from_torch(torch.cuda.current_stream())
        ):
            wp.launch(
                detect_worlds,
                dim=count,
                inputs=[wp.from_torch(x) for x in arrays]
                + [
                    1,
                    policy.linear_speed,
                    policy.angular_speed**2,
                    capacity,
                    3,
                    phase,
                ]
                + [wp.from_torch(x) for x in outputs],
            )
        for actual, wanted in zip(outputs, expected, strict=True):
            assert torch.equal(actual, wanted), phase

        for actual, wanted in [
            (quaternion, reference_quaternion),
            (angular, reference_angular),
        ]:
            finite = torch.isfinite(wanted)
            assert torch.equal(
                actual[finite].view(torch.int32),
                wanted[finite].view(torch.int32),
            )
