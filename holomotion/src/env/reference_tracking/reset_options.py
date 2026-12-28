"""Shared reset-guard options for reference-tracking physics backends."""


def _reset_options(args):
    if not getattr(args, "reset_ground_guard", False):
        return {}
    return dict(
        reset_ground_guard=True,
        reset_ground_max_penetration=args.reset_ground_max_penetration,
        reset_velocity_guard=getattr(args, "reset_velocity_guard", False),
    )
