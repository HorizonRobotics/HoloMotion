"""Allocation-only workaround for MuJoCo-Warp 3.11 EPA horizon overflow."""

from importlib.metadata import version


def configure_epa_horizon(*, enabled, ccd_iterations):
    if type(enabled) is not bool:
        raise ValueError("epa_horizon_face_bound must be boolean")
    if not enabled:
        return None
    if type(ccd_iterations) is not int or ccd_iterations < 0:
        raise ValueError("Invalid native CCD iteration count")
    if version("mujoco-warp") != "3.11.0":
        raise RuntimeError("EPA allocation workaround requires reviewed MuJoCo-Warp 3.11.0")
    from mujoco_warp._src import collision_convex, collision_flex, types

    # Each allocated face contributes at most three pending horizon edges.
    # Convex collision uses 16 iterations for box-only pairs, otherwise CCD's
    # existing iteration count. No solver, tolerance or contact rule changes.
    iterations = max(16, ccd_iterations)
    faces = 6 + types.MJ_MAX_EPAFACES * iterations
    capacity = max(3 * faces, types.MJ_MAX_EPAHORIZON,
                   collision_convex.MJ_MAX_EPAHORIZON,
                   collision_flex.MJ_MAX_EPAHORIZON)
    previous = collision_convex.MJ_MAX_EPAHORIZON
    # Keep this process-wide override for later forward calls and graph rebuilds.
    types.MJ_MAX_EPAHORIZON = capacity
    collision_convex.MJ_MAX_EPAHORIZON = capacity
    collision_flex.MJ_MAX_EPAHORIZON = capacity
    return dict(mujoco_warp="3.11.0", previous=previous, capacity=capacity,
                face_capacity_bound=faces, ccd_iterations=ccd_iterations,
                allocation_only=True, overflow_guard_unchanged=True)
