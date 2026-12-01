"""SuperMimic inference with trajectory-constant references prepared once."""

import torch
from holomotion.scripts.evaluation.humantracker_pi_backend import Runtime
from holomotion.src.env.reference_tracking.rotations import (
    mat_to_6d,
    quat_to_mat,
)


class PreparedReferenceRuntime(Runtime):
    @torch.inference_mode()
    def prepare(self, qpos):
        steps = torch.arange(len(qpos))[:, None]
        offsets = torch.tensor([0, 1, 6, 11, 16])
        idx = (steps + offsets).clamp_max(len(qpos) - 1)
        rot = quat_to_mat(qpos[:, 3:7])[idx]
        pos = qpos[:, :3][idx]
        self.ref_rot = rot
        self.ref_joint = qpos[:, 7:][idx[:, 1:]]
        self.delta = (
            rot[:, :1].transpose(-1, -2)
            @ (pos[:, 1:] - pos[:, :1]).unsqueeze(-1)
        ).squeeze(-1)
        self.height = pos[:, 1:, 2:3]
        self.gravity = -rot[:, 1:, 2, :]

    @torch.inference_mode()
    def step(self):
        i = self.total_inference_cnt
        state = self.state_processor
        actor = self.actor
        q = torch.as_tensor(state.joint_pos, dtype=torch.float32)
        vel = torch.as_tensor(state.joint_vel, dtype=torch.float32)
        rot = quat_to_mat(
            torch.as_tensor(state.root_quat_w, dtype=torch.float32)
        )
        inv = rot.T
        omega_b = torch.as_tensor(state.root_ang_vel_b, dtype=torch.float32)
        # Preserve both frame transforms from the original adapter.
        omega = (inv[None] @ (rot @ omega_b[:, None])[None]).flatten()
        refs = self.ref_rot[i]
        joints = self.ref_joint[i]
        relative = inv[None, None] @ refs[None, 1:]
        target = torch.cat(
            (
                self.delta[i],
                relative[0, ..., :, :2].transpose(-1, -2).flatten(-2),
                joints,
                joints - q,
                self.height[i],
                self.gravity[i],
            ),
            -1,
        )
        obs = torch.cat(
            (
                q - actor.default,
                vel,
                omega,
                -rot[2],
                actor.last[0],
                mat_to_6d(inv[None] @ refs[:1])[0],
                target.flatten(),
            )
        )[None]
        actor.last.copy_(actor.policy.rollout_action(obs, None, actor.fresh))
        actor.fresh.zero_()
        command = (actor.default + actor.scale * actor.last)[0].numpy()
        self.state_dict["action"] = actor.last[0].numpy().copy()
        return command, self.zero, self.zero, self.kp, self.kd

    def __init__(self, actor):
        super().__init__(actor)
        self.zero = self.kp.copy()
        self.zero.fill(0)
        self.zero = self.zero.astype("float32")


class PolicyStep(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, token, cache, pos):
        action, (cache, pos) = self.policy._step(token, (cache, pos))
        return action, cache, pos


@torch.inference_mode()
def trace_policy_step(policy):
    token = torch.zeros(1, policy.obs_norm.mean.numel())
    cache, pos = policy._empty(token)
    traced = torch.jit.trace(
        PolicyStep(policy).eval(), (token, cache, pos), check_trace=False
    )

    def step(token, state):
        action, cache, pos = traced(token, *state)
        return action, (cache, pos)

    policy._step = step
