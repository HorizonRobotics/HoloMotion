"""HumanTracker sim2real policy runtime for the compact SuperMimic H8 actor."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from holomotion.scripts.evaluation.supermimic_benchmark_policy import (
    REFERENCE_OFFSETS,
    TensorSuperMimic,
)
from holomotion.src.env.reference_tracking.robot import (
    G1_JOINT_NAMES,
    _kd,
    _kp,
    motor_of,
)
from holomotion.src.env.reference_tracking.rotations import quat_to_mat
from humantracker.eval.backends import sim2real
from humantracker.eval.backends.sim2real import (
    compute_category_summary,
    compute_overall_summary,
    evaluate,
    print_category_summary,
    print_overall_summary,
)

__all__ = [
    "OPTIONS",
    "build_context",
    "validate",
    "evaluate",
    "compute_category_summary",
    "compute_overall_summary",
    "print_category_summary",
    "print_overall_summary",
]

OPTIONS = (
    ("--checkpoint", {"required": True}),
    ("--prepared-references", {"action": "store_true"}),
    ("--trace-policy-step", {"action": "store_true"}),
    ("--policy-sha256", {"required": True}),
    ("--sim_dt", {"type": float, "default": 0.005}),
    ("--seed", {"type": int, "default": 0}),
    ("--motion_view", {"required": True}),
)


def validate(args):
    if args.ref_noise != "none" or args.video_interval or args.sim_dt != 0.005:
        raise ValueError("Use the nominal HumanTracker sim2real protocol")


class Runtime:
    def __init__(self, actor):
        self.actor = actor
        self.state_processor = SimpleNamespace(
            **{
                name: np.zeros(n)
                for name, n in (
                    ("root_pos_w", 3),
                    ("root_quat_w", 4),
                    ("root_lin_vel_w", 3),
                    ("root_ang_vel_b", 3),
                    ("joint_pos", 29),
                    ("joint_vel", 29),
                    ("joint_torque", 29),
                )
            }
        )
        self.kp = np.array([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES])
        self.kd = np.array([_kd(motor_of(n)[2]) for n in G1_JOINT_NAMES])

    def reset(self):
        self.actor.reset([0])
        self.total_inference_cnt = 0
        self.state_dict = {"action": np.zeros(29)}

    def step(self):
        state = self.state_processor
        quat = torch.as_tensor(state.root_quat_w, dtype=torch.float32)
        rot = quat_to_mat(quat)
        robot = SimpleNamespace(
            joint_position_rad=torch.FloatTensor(state.joint_pos)[None],
            joint_velocity_rad_s=torch.FloatTensor(state.joint_vel)[None],
            root_orientation_xyzw=quat[[1, 2, 3, 0]][None],
            root_angular_velocity_world_rad_s=(
                rot @ torch.FloatTensor(state.root_ang_vel_b)[:, None]
            ).T,
        )
        idx = np.minimum(
            self.total_inference_cnt + np.array([0, 1, 6, 11, 16]),
            len(self.qpos) - 1,
        )
        frames = self.qpos[idx]
        ref = SimpleNamespace(
            root_position_world_m=frames[None, :, :3],
            joint_position_rad=frames[None, :, 7:],
            root_orientation_xyzw=frames[:, [4, 5, 6, 3]][None],
        )
        command = self.actor.act(robot, ref)[0].numpy()
        self.state_dict["action"] = self.actor.last[0].numpy().copy()
        return command[0], command[1], command[4], self.kp, self.kd


def _load_runtime(context, path):
    runtime = context["policy"]
    args = context["args"]
    # The official sim2real loader builds a view path for ONNX policies.
    # Native pi
    # consumes the released qpos directly, including on read-only bucket
    # mounts.
    relative = path.relative_to(Path(args.motion_view) / "motions")
    path = Path(args.mocap_path) / relative
    runtime.qpos = torch.as_tensor(
        sim2real.load_ref_traj(path)["qpos"], dtype=torch.float32
    )
    if args.prepared_references:
        runtime.prepare(runtime.qpos)
    return runtime


def build_context(args, xml_path):
    torch.set_num_threads(1)
    context = sim2real.build_context(args, xml_path)
    policy = TensorSuperMimic(
        None,
        {
            "reference_offsets_s": REFERENCE_OFFSETS,
            "weights_sha256": args.policy_sha256,
        },
        list(context["robot_cfg"].joint_names),
        1,
        "cpu",
        Path(args.checkpoint).parent,
        checkpoint=Path(args.checkpoint),
    )
    if args.trace_policy_step:
        from holomotion.scripts.evaluation.humantracker_fast_pi import (
            trace_policy_step,
        )

        trace_policy_step(policy.policy)
    if args.prepared_references:
        from holomotion.scripts.evaluation.humantracker_fast_pi import (
            PreparedReferenceRuntime,
        )

        context["policy"] = PreparedReferenceRuntime(policy)
    else:
        context["policy"] = Runtime(policy)
    # Each HumanTracker worker hosts exactly one tracker. Its official state
    # sync,
    # command application, rollout and scoring stay in sim2real.evaluate.
    sim2real._runtime_for_motion = _load_runtime
    return context
