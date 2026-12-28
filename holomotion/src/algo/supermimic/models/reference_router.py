"""Select reference-motion fields from the SuperMimic input schema.

The actor token also carries proprioception and tracking errors. Select fields
before the actor embedding or temporal attention can mix those inputs.
"""

from holomotion.src.env.reference_tracking.representation_observation import DIMS


# Per-frame widths and ordering come from representation_observation.observation.
# Values in robot-relative coordinates (including residuals) are excluded.
_HEFT_REFERENCE_FIELDS = (*range(3), *range(9, 38), *range(67, 71))
_REFERENCE_FIELDS = {
    "heft_style": _HEFT_REFERENCE_FIELDS,
    "heft_endpos": (*_HEFT_REFERENCE_FIELDS, *range(71, 83)),
    "heft_heading": _HEFT_REFERENCE_FIELDS,
    "heft_refvel": (*_HEFT_REFERENCE_FIELDS, *range(71, 77)),
    "sonic_style": tuple(range(58)),
    "sonic11_style": tuple(range(58)),
    "humanoidgpt_style": tuple(range(39)),
    **{name: tuple(range(DIMS[name])) for name in (
        "sm823_style", "old38", "vel35", "new38", "grit_style", "cuboi_style", "humit_style"
    )},
}


def reference_motion_indices(representation, obs_dim, goal_dim=0):
    if representation == "supermimic" and goal_dim > 0:
        # MotionLib.goal is computed entirely in the reference heading frame.
        return tuple(range(obs_dim, obs_dim + goal_dim))
    if representation == "original_moe":
        frames, remainder = divmod(obs_dim - 134, 47)
        if frames > 0 and remainder == 0:
            # Current reference channels precede yaw error and sensors. Future
            # channels are term-major; the final 6D term uses robot orientation.
            return (*range(39), *range(134, 134 + 41 * frames))
    if representation in _REFERENCE_FIELDS:
        start = 93 if representation == "sm823_style" else 99
        width = DIMS[representation]
        frames, remainder = divmod(obs_dim - start, width)
        if frames > 0 and remainder == 0:
            return tuple(
                start + i * width + offset
                for i in range(frames)
                for offset in _REFERENCE_FIELDS[representation]
            )
    raise ValueError(
        f"Reference-only routing has no validated features for {representation!r} "
        f"with observation width {obs_dim} and goal width {goal_dim}"
    )
