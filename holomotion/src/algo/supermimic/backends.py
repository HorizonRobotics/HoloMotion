"""Select physics and complete-clip evaluation backends."""

from functools import partial


def _reset_options(args):
    if not getattr(args, "reset_ground_guard", False):
        return {}
    return dict(
        reset_ground_guard=True,
        reset_ground_max_penetration=args.reset_ground_max_penetration,
        reset_velocity_guard=getattr(args, "reset_velocity_guard", False),
    )


def backend_class(args):
    if getattr(args, "benchmark_plants", None) is not None:
        from holomotion.src.env.reference_tracking.benchmark_backend import BenchmarkBatch
        return partial(BenchmarkBatch, args=args)
    if getattr(args, "deterministic", False):
        from holomotion.src.env.reference_tracking.deterministic_gpu import (
            DeterministicTrackingBackend,
        )

        options = _reset_options(args)
        if getattr(args, "physics_sanity_v1", False):
            options.update(physics_sanity_v1=True,
                           protection_output=args.output / "physics_quarantine")
        if getattr(args, "reuse_collision_workspace", False):
            options["reuse_collision_workspace"] = True
        integrator = getattr(args, "training_physics_integrator", "implicitfast")
        if integrator != "implicitfast":
            options["training_integrator"] = integrator
        substeps = getattr(args, "training_physics_substeps", 4)
        if substeps != 4:
            options["training_substeps"] = substeps
        return (partial(DeterministicTrackingBackend, **options)
                if options else DeterministicTrackingBackend)
    if getattr(args, "physics_backend", "mujoco_warp") == "isaac_physx":
        from holomotion.src.env.reference_tracking.isaac_backend import (
            IsaacTrackingBackend,
        )

        return partial(
            IsaacTrackingBackend,
            robot_urdf=args.robot_urdf,
            cache_dir=args.output / "isaac_usd",
        )
    from holomotion.src.env.reference_tracking.warp_backend import (
        WarpTrackingBackend,
    )

    if getattr(args, "reset_ground_guard", False):
        return partial(WarpTrackingBackend, reset_ground_guard=True,
            reset_velocity_guard=getattr(args, "reset_velocity_guard", False),
            reset_ground_max_penetration=args.reset_ground_max_penetration)
    return WarpTrackingBackend


def evaluator_class(args):
    if getattr(args, "physics_backend", "mujoco_warp") == "isaac_physx":
        from holomotion.src.evaluation.reference_tracking.isaac_evaluation import (  # noqa: E501
            IsaacFullClipEvaluator,
        )

        return partial(
            IsaacFullClipEvaluator,
            robot_urdf=args.robot_urdf,
            cache_dir=args.output / "isaac_usd",
        )
    from holomotion.src.evaluation.reference_tracking.evaluation import (
        FullClipEvaluator,
    )

    if getattr(args, "deterministic", False):
        from holomotion.src.evaluation.reference_tracking.deterministic_evaluation import (  # noqa: E501
            DeterministicFullClipEvaluator,
        )

        return (
            partial(
                DeterministicFullClipEvaluator, continue_after_failure=True
            )
            if getattr(args, "eval_continue_after_failure", False)
            else DeterministicFullClipEvaluator
        )
    return (
        partial(FullClipEvaluator, continue_after_failure=True)
        if getattr(args, "eval_continue_after_failure", False)
        else FullClipEvaluator
    )
