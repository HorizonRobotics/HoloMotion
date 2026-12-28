"""Autograd-safe FK from compiled MuJoCo body and hinge metadata.

MuJoCo is required during construction; tensor evaluation uses PyTorch only.
State71 is root XYZ/WXYZ, world linear/angular velocity, q29 and qvel29.
"""
from __future__ import annotations
from contextlib import contextmanager
import torch
from torch import nn
from holomotion.src.core.math.quaternion_wxyz import quat_exp
from holomotion.src.core.math.quaternion_wxyz import quat_multiply
from holomotion.src.core.math.quaternion_wxyz import quat_rotate
from holomotion.src.core.math.quaternion_wxyz import unit_quaternion


class TorchMujocoFK(nn.Module):
    """Exact free-root/hinge body-origin FK with autograd through q and root pose."""
    def __init__(self, mj_model, joint_names, root_body_name='pelvis'):
        super().__init__()
        import mujoco
        joint_names = tuple(joint_names)
        if len(joint_names) != 29 or len(set(joint_names)) != 29:
            raise ValueError('Explicit unique teacher-order 29 joint names required')

        def lookup(kind, name):
            for candidate in (name, 'robot/' + name):
                value = mujoco.mj_name2id(mj_model, kind, candidate)
                if value >= 0:
                    return value
            raise ValueError(f'MuJoCo name not found: {name}')

        root = lookup(mujoco.mjtObj.mjOBJ_BODY, root_body_name)
        joint_ids = [lookup(mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        joint_map = {jid: index for index, jid in enumerate(joint_ids)}
        bodies = []
        for body in range(1, mj_model.nbody):
            ancestor = body
            while ancestor and ancestor != root:
                ancestor = int(mj_model.body_parentid[ancestor])
            if ancestor == root:
                bodies.append(body)
        compact = {body: index for index, body in enumerate(bodies)}
        self.body_names = tuple((mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body) or '')
                                .removeprefix('robot/') for body in bodies)
        self.parents = tuple(-1 if body == root else compact[int(mj_model.body_parentid[body])]
                             for body in bodies)
        metadata = []
        for body in bodies:
            joints = []
            start = int(mj_model.body_jntadr[body])
            for jid in range(start, start + int(mj_model.body_jntnum[body])):
                kind = int(mj_model.jnt_type[jid])
                if kind == int(mujoco.mjtJoint.mjJNT_FREE):
                    if body != root:
                        raise ValueError('Only a single free root is supported')
                    continue
                if kind != int(mujoco.mjtJoint.mjJNT_HINGE) or jid not in joint_map:
                    raise ValueError('FK requires every non-root joint be a named hinge')
                joints.append((joint_map[jid], jid))
            metadata.append(tuple(joints))
        if sum(map(len, metadata)) != 29:
            raise ValueError('Teacher joints do not cover this robot subtree')
        self.joints = tuple(metadata)
        self.register_buffer('body_pos', torch.as_tensor(mj_model.body_pos[bodies].copy(), dtype=torch.float32))
        self.register_buffer('body_quat', torch.as_tensor(mj_model.body_quat[bodies].copy(), dtype=torch.float32))
        self.register_buffer('joint_axis', torch.as_tensor(mj_model.jnt_axis.copy(), dtype=torch.float32))
        self.register_buffer('joint_anchor', torch.as_tensor(mj_model.jnt_pos.copy(), dtype=torch.float32))
        self.register_buffer('joint_zero', torch.tensor([float(mj_model.qpos0[int(mj_model.jnt_qposadr[jid])])
                                                       for jid in joint_ids], dtype=torch.float32))

    def indices(self, names):
        try:
            return tuple(self.body_names.index(name.removeprefix('robot/')) for name in names)
        except ValueError as error:
            raise ValueError(f'Required body absent from FK: {names}') from error

    @contextmanager
    def reuse_results(self, *, stats=None, compile_compute=False, depth_batch_compute=False):
        """One rollout's cache, cleared before backward or the next batch.

        A differentiable reward's FK may serve the next detached Critic query.
        Every gradient-bearing request recomputes its own branch, including the
        terminal bootstrap. Sharing a gradient node can change FP accumulation
        through long, sensitive rollouts even when the algebra is equivalent.
        In-place state/geometry edits invalidate it; inference tensors bypass it.
        """
        previous = getattr(self, '_result_cache', None)
        stats = {} if stats is None else stats
        stats.update(requests=0, computations=0, hits=0)
        compute = self._compute
        if depth_batch_compute and compile_compute:
            raise ValueError('Depth-batched and compiled FK must be tested separately')
        if depth_batch_compute:
            compute = lambda state, *, return_velocities=False: self._compute_depth_batched(
                state, return_velocities=return_velocities, stats=stats)
        if compile_compute:
            compiled = getattr(self, '_compiled_fk_compute', None)
            if compiled is None:
                # Compile only the pure math, outside cache/version bookkeeping.
                # An unbound function also remains valid after module deepcopy.
                compiled = torch.compile(type(self)._compute, fullgraph=True, dynamic=False,
                    options={'triton.cudagraphs': False})
                self._compiled_fk_compute = compiled
            compute = lambda state, *, return_velocities=False: compiled(self, state, return_velocities=return_velocities)
        cache = dict(stats=stats, compute=compute)
        self._result_cache = cache
        try:
            yield stats
        finally:
            cache.clear()
            self._result_cache = previous

    def forward(self, state, *, return_velocities=False):
        cache = getattr(self, '_result_cache', None)
        if cache is None:
            return self._compute(state, return_velocities=return_velocities)
        stats = cache['stats']; stats['requests'] += 1
        compute = cache['compute']
        buffers = (self.body_pos, self.body_quat, self.joint_axis, self.joint_anchor, self.joint_zero)
        try:
            signature = (id(state), state._version, state.requires_grad, id(self.parents), id(self.joints),
                tuple((id(value), value._version, value.requires_grad) for value in buffers))
        except RuntimeError:
            # Inference tensors do not provide mutation version counters.
            stats['computations'] += 1
            return compute(state, return_velocities=return_velocities)
        needs_gradient = torch.is_grad_enabled() and (state.requires_grad or any(value.requires_grad for value in buffers))
        if (cache.get('signature') == signature and not needs_gradient
                and (cache['velocities'] or not return_velocities)):
            stats['hits'] += 1
            result = cache['result'] if return_velocities else cache['result'][:2]
            return tuple(value.detach() for value in result)
        stats['computations'] += 1
        result = compute(state, return_velocities=return_velocities)
        cache.update(signature=signature, velocities=bool(return_velocities),
                     result=result, state=state, buffers=buffers, topology=(self.parents, self.joints))
        # Strong references prevent identity reuse before invalidation.
        return result

    def _compute_depth_batched(
        self, state, *, return_velocities=False, stats=None
    ):
        """Batch independent bodies by depth without sharing gradient branches.

        Frozen geometry selections are invalidated on buffer/topology changes.
        Keep the legacy path available for trainable or inference-only geometry.
        """
        if state.shape[-1] != 71:
            raise ValueError("FK expects State71")
        bufs = tuple(
            getattr(self, k)
            for k in (
                "body_pos",
                "body_quat",
                "joint_axis",
                "joint_anchor",
                "joint_zero",
            )
        )
        if stats is not None:
            stats.update(depth_batching_applied=0, depth_groups=0)
        if any(b.requires_grad for b in bufs) or any(
            self.joints[i] for i, p in enumerate(self.parents) if p < 0
        ):
            return self._compute(state, return_velocities=return_velocities)
        try:
            key = (
                id(self.parents),
                id(self.joints),
                state.device,
                tuple((id(b), b._version) for b in bufs),
            )
        except RuntimeError:
            return self._compute(state, return_velocities=return_velocities)
        cache = self.__dict__.get("_depth_batch_groups")
        if cache is None or cache[0] != key:
            depths = []
            roots = []
            buckets = {}
            for i, parent in enumerate(self.parents):
                if parent < 0:
                    assert not self.joints[i]
                    depths.append(0)
                    roots.append(i)
                    continue
                assert parent < i
                depth = depths[parent] + 1
                depths.append(depth)
                buckets.setdefault((depth, len(self.joints[i])), []).append(i)
            groups = []
            for (_depth, count), nodes in sorted(buckets.items()):
                idx = torch.tensor(nodes, device=self.body_pos.device)
                joints = []
                for col in range(count):
                    qi = torch.tensor(
                        [self.joints[n][col][0] for n in nodes],
                        device=state.device,
                    )
                    ji = torch.tensor(
                        [self.joints[n][col][1] for n in nodes],
                        device=self.joint_axis.device,
                    )
                    joints.append(
                        (
                            qi,
                            qi + 42,
                            self.joint_zero.index_select(0, qi),
                            self.joint_axis.index_select(0, ji),
                            self.joint_anchor.index_select(0, ji),
                        )
                    )
                groups.append(
                    (
                        tuple(nodes),
                        tuple(self.parents[n] for n in nodes),
                        self.body_pos.index_select(0, idx),
                        self.body_quat.index_select(0, idx),
                        joints,
                    )
                )
            cache = (
                key,
                tuple(roots),
                tuple(groups),
                len(buckets),
                max(depths),
                bufs,
                (self.parents, self.joints),
            )
            self.__dict__["_depth_batch_groups"] = cache
        roots, groups = cache[1:3]
        if stats is not None:
            stats.update(depth_batching_applied=1, depth_groups=len(groups))
        q = state[..., 13:42]
        positions = [None] * len(self.parents)
        quaternions = [None] * len(self.parents)
        linear = [None] * len(self.parents)
        angular = [None] * len(self.parents)
        for i in roots:
            positions[i] = state[..., :3]
            quaternions[i] = unit_quaternion(state[..., 3:7])
            if return_velocities:
                linear[i] = state[..., 7:10]
                angular[i] = state[..., 10:13]
        for nodes, parents, body_pos, body_quat, joints in groups:
            pp = torch.stack([positions[i] for i in parents], -2)
            pq = torch.stack([quaternions[i] for i in parents], -2)
            position = pp + quat_rotate(pq, body_pos.expand_as(pp))
            orientation = quat_multiply(pq, body_quat.expand_as(pq))
            if return_velocities:
                displacement = quat_rotate(pq, body_pos.expand_as(pp))
                omega = torch.stack([angular[i] for i in parents], -2)
                velocity = torch.stack(
                    [linear[i] for i in parents], -2
                ) + torch.cross(omega, displacement, dim=-1)
            for qi, vi, zero, axis, anchor in joints:
                rotation = quat_exp(
                    (q.index_select(-1, qi) - zero)[..., None] * axis
                )
                a = anchor.expand_as(position)
                if return_velocities:
                    pivot = quat_rotate(orientation, a)
                    pivot_velocity = velocity + torch.cross(
                        omega, pivot, dim=-1
                    )
                    world_axis = quat_rotate(
                        orientation, axis.expand_as(position)
                    )
                    next_omega = (
                        omega
                        + world_axis * state.index_select(-1, vi)[..., None]
                    )
                    rotated_anchor = quat_rotate(
                        quat_multiply(orientation, rotation), a
                    )
                    velocity = pivot_velocity - torch.cross(
                        next_omega, rotated_anchor, dim=-1
                    )
                    omega = next_omega
                position = position + quat_rotate(
                    orientation, a - quat_rotate(rotation, a)
                )
                orientation = quat_multiply(orientation, rotation)
            for j, i in enumerate(nodes):
                positions[i] = position[..., j, :]
                quaternions[i] = orientation[..., j, :]
                if return_velocities:
                    linear[i] = velocity[..., j, :]
                    angular[i] = omega[..., j, :]
        poses = torch.stack(positions, -2), torch.stack(quaternions, -2)
        return (
            (*poses, torch.stack(linear, -2), torch.stack(angular, -2))
            if return_velocities
            else poses
        )

    def _compute(self, state, *, return_velocities=False):
        if state.shape[-1] != 71:
            raise ValueError('FK expects State71')
        q = state[..., 13:42]
        positions, quaternions = [], []
        linear, angular = [], []
        for index, parent in enumerate(self.parents):
            if parent < 0:
                position, orientation = state[..., :3], unit_quaternion(state[..., 3:7])
                if return_velocities:
                    velocity, omega = state[..., 7:10], state[..., 10:13]
            else:
                position = positions[parent] + quat_rotate(quaternions[parent], self.body_pos[index].expand_as(state[..., :3]))
                orientation = quat_multiply(quaternions[parent], self.body_quat[index].expand_as(state[..., 3:7]))
                if return_velocities:
                    displacement = quat_rotate(quaternions[parent], self.body_pos[index].expand_as(state[..., :3]))
                    omega = angular[parent]
                    velocity = linear[parent] + torch.cross(omega, displacement, dim=-1)
            for qindex, jid in self.joints[index]:
                rotation = quat_exp((q[..., qindex] - self.joint_zero[qindex])[..., None] * self.joint_axis[jid])
                anchor = self.joint_anchor[jid].expand_as(position)
                if return_velocities:
                    pivot = quat_rotate(orientation, anchor)
                    pivot_velocity = velocity + torch.cross(omega, pivot, dim=-1)
                    axis = quat_rotate(orientation, self.joint_axis[jid].expand_as(position))
                    next_omega = omega + axis * state[..., 42 + qindex, None]
                    rotated_anchor = quat_rotate(quat_multiply(orientation, rotation), anchor)
                    velocity = pivot_velocity - torch.cross(next_omega, rotated_anchor, dim=-1)
                    omega = next_omega
                position = position + quat_rotate(orientation, anchor - quat_rotate(rotation, anchor))
                orientation = quat_multiply(orientation, rotation)
            positions.append(position)
            quaternions.append(orientation)
            if return_velocities:
                linear.append(velocity); angular.append(omega)
        poses = torch.stack(positions, -2), torch.stack(quaternions, -2)
        return (*poses, torch.stack(linear, -2), torch.stack(angular, -2)) if return_velocities else poses
