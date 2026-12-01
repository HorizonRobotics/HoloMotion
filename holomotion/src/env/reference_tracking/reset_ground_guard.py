"""Training reset validation against the compiled robot's ground geometry."""

from __future__ import annotations
import itertools
import math
import os
import time

import mujoco
import numpy as np
import torch


class ResetGroundGuard:
    """Reject deep penetration; project only bounded shallow penetration.

    Geometry comes from the compiled model. Mesh support uses its
    convex-hull vertices, preserving the plane-contact support of that mesh.
    This checks ground contact, not self-collision or dynamic feasibility.
    """

    def __init__(self, model, kin, *, max_penetration=0.02, clearance=0.001, floor_name="floor", benchmark_graphs=False):
        if not (
            math.isfinite(max_penetration)
            and max_penetration > 0
            and math.isfinite(clearance)
            and 0 <= clearance <= max_penetration
        ):
            raise ValueError("Invalid ground reset correction bounds")
        self.kin = kin
        self.max_penetration, self.clearance = max_penetration, clearance
        self.attempts = self.rejected = self.corrected = self.accepted = 0
        self.check_seconds = 0.0
        self.last_rejected_count = 0
        self.lift_sum = self.lift_max = self.worst_penetration = 0.0
        self.rejected_examples = []
        floor = model.geom(floor_name).id
        if (
            model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE
            or model.geom_bodyid[floor] != 0
        ):
            raise ValueError(
                "Reset ground guard requires a fixed horizontal floor"
            )

        def rotation(q):
            r = np.empty(9)
            mujoco.mju_quat2Mat(r, q)
            return r.reshape(3, 3)

        if not np.allclose(
            rotation(model.geom_quat[floor])[:, 2], [0, 0, 1], atol=1e-6
        ):
            raise ValueError("Reset ground guard requires a horizontal floor")
        self.floor_z = float(model.geom_pos[floor, 2])
        points, bodies, radii, cylinders, ellipsoids = [], [], [], [], []
        explicit_floor_contacts = {
            int(b if a == floor else a)
            for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)
            if a == floor or b == floor
        }
        for g in range(model.ngeom):
            if g == floor or not (
                g in explicit_floor_contacts or
                (model.geom_contype[g] & model.geom_conaffinity[floor])
                or (model.geom_contype[floor] & model.geom_conaffinity[g])
            ):
                continue
            body = int(model.geom_bodyid[g])
            p = model.geom_pos[g].copy()
            r = rotation(model.geom_quat[g])
            while model.body(body).name not in kin.body_names:
                if body == 0:
                    raise ValueError(
                        "Unsupported static obstacle in ground reset guard"
                    )
                br = rotation(model.body_quat[body])
                p, r = model.body_pos[body] + br @ p, br @ r
                body = int(model.body_parentid[body])
            b = kin.body_names.index(model.body(body).name)
            kind = int(model.geom_type[g])
            size = model.geom_size[g]
            radius = 0.0
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[
                    start : start + model.mesh_vertnum[mesh]
                ].astype(float)
                from scipy.spatial import ConvexHull, QhullError

                try:
                    vertices = vertices[ConvexHull(vertices).vertices]
                except QhullError:
                    # All vertices retain support for degenerate meshes.
                    pass
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                vertices = (
                    np.array(list(itertools.product([-1, 1], repeat=3))) * size
                )
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                vertices = np.zeros((1, 3))
                radius = float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                vertices = np.array([[0, 0, -size[1]], [0, 0, size[1]]])
                radius = float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                cylinders.append(
                    (b, p, r[:, 2], float(size[0]), float(size[1]))
                )
                continue
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                ellipsoids.append((b, p, r, size.copy()))
                continue
            else:
                raise ValueError(f"Unsupported collision geometry type {kind}")
            vertices = vertices @ r.T + p
            points.extend(vertices)
            bodies.extend([b] * len(vertices))
            radii.extend([radius] * len(vertices))
        if not points and not cylinders and not ellipsoids:
            raise ValueError("No robot geometry collides with the floor")
        device = kin.device
        self.points = torch.tensor(
            np.array(points).reshape(-1, 3), dtype=torch.float32, device=device
        )
        self.bodies = torch.tensor(bodies, dtype=torch.long, device=device)
        self.radii = torch.tensor(radii, dtype=torch.float32, device=device)
        self.cylinders = [
            (
                b,
                torch.tensor(p, dtype=torch.float32, device=device),
                torch.tensor(axis, dtype=torch.float32, device=device),
                radius,
                half,
            )
            for b, p, axis, radius, half in cylinders
        ]
        self.ellipsoids = [
            (
                b,
                torch.tensor(p, dtype=torch.float32, device=device),
                torch.tensor(r, dtype=torch.float32, device=device),
                torch.tensor(size, dtype=torch.float32, device=device),
            )
            for b, p, r, size in ellipsoids
        ]

        self._small_graphs = {}
        self._graph_limit = 4
        self._graph_checks = {}
        self._small_graphs_enabled = (
            torch.device(device).type == "cuda"
            and os.environ.get("HOLOMOTION_SMALL_RESET_CUDA_GRAPHS", "1" if benchmark_graphs else "0") == "1"
        )
        self._distance = (
            torch.compile(self._minimum_distance, fullgraph=True, dynamic=True)
            if torch.device(device).type == "cuda"
            else self._minimum_distance
        )

    def minimum_distance(self, state):
        return self._distance(state)

    def _minimum_distance(self, state):
        bp, br, _, _ = self.kin.forward(*state, all_bodies=True)
        minimum = torch.full(bp.shape[:-2], float("inf"), device=bp.device)
        for begin in range(0, len(self.points), 128):
            ids = self.bodies[begin : begin + 128]
            z = bp[..., ids, 2] + (
                br[..., ids, 2, :] * self.points[begin : begin + 128]
            ).sum(-1)
            minimum = torch.minimum(
                minimum, (z - self.radii[begin : begin + 128]).amin(-1)
            )
        for b, p, axis, radius, half in self.cylinders:
            row = br[..., b, 2, :]
            axis_z = (row * axis).sum(-1)
            z = bp[..., b, 2] + (row * p).sum(-1)
            support = (
                radius * (1 - axis_z.square()).clamp_min(0).sqrt()
                + half * axis_z.abs()
            )
            minimum = torch.minimum(minimum, z - support)
        for b, p, r, size in self.ellipsoids:
            row = br[..., b, 2, :]
            z = bp[..., b, 2] + (row * p).sum(-1)
            support = ((row @ r) * size).square().sum(-1).sqrt()
            minimum = torch.minimum(minimum, z - support)
        return minimum - self.floor_z

    def _device_check(self, state):
        distance = self.minimum_distance(state)
        finite = torch.isfinite(distance)
        for value in state:
            finite &= torch.isfinite(value).reshape(len(distance), -1).all(-1)
        rejected = (~finite) | (distance < -self.max_penetration)
        lift = torch.where(
            rejected, 0.0, (self.clearance - distance).clamp_min(0)
        )
        corrected = (~rejected) & (distance < 0)
        lift = torch.where(corrected, lift, 0.0)
        stats = torch.stack([
            rejected.sum(),
            corrected.sum(),
            lift.sum(),
            lift.max(),
            torch.where(finite, (-distance).clamp_min(0), 0.0).max(),
        ])
        return rejected, lift, stats

    def _check(self, state):
        size = len(state[0])
        if not self._small_graphs_enabled or not 1 <= size <= self._graph_limit:
            return self._device_check(state)
        stream = torch.cuda.current_stream(state[0].device)
        key = (size, stream.cuda_stream)
        checks = self._graph_checks.get(key, 0)
        if checks < 0:
            return self._device_check(state)
        reference = self._device_check(state) if size > 4 and checks < 3 else None
        cached = self._small_graphs.get(key)
        if cached is None:
            # Keep the native tuple type used by the compiled distance function.
            inputs = tuple(v.detach().clone() for v in state)
            for _ in range(3):
                self._device_check(inputs)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = self._device_check(inputs)
            self._small_graphs[key] = (graph, inputs, outputs)
        else:
            graph, inputs, outputs = cached
        torch._foreach_copy_(inputs, list(state))
        graph.replay()
        # Callers overwrite rejection masks while resampling individual lanes.
        result = tuple(v.clone() for v in outputs)
        if reference is not None:
            if not all(torch.equal(a, b) for a, b in zip(reference, result, strict=True)):
                self._graph_checks[key] = -1
                self._small_graphs.pop(key, None)
                return reference
            self._graph_checks[key] = checks + 1
        return result

    def apply(self, state, frames):
        started = time.monotonic()
        rejected, lift, stats = self._check(state)
        state[0][:, 2].add_(lift)
        count, corrected_count, lift_sum, lift_max, worst = stats.detach().cpu().tolist()
        count = int(count)
        self.last_rejected_count = count
        self.attempts += len(frames)
        self.rejected += count
        self.accepted += len(frames) - count
        self.corrected += int(corrected_count)
        self.lift_sum += lift_sum
        self.lift_max = max(self.lift_max, lift_max)
        self.worst_penetration = max(self.worst_penetration, worst)
        room = 32 - len(self.rejected_examples)
        if count and room > 0:
            self.rejected_examples.extend(
                frames[rejected][:room].detach().cpu().tolist()
            )
        self.check_seconds += time.monotonic() - started
        return rejected

    def summary(self):
        return dict(
            mode="ground_geometry_v1",
            check_wall_s=self.check_seconds,
            max_penetration_m=self.max_penetration,
            clearance_m=self.clearance,
            candidate_resets=self.attempts,
            rejected_candidates=self.rejected,
            accepted_resets=self.accepted,
            rejected_fraction=self.rejected / max(1, self.attempts),
            corrected_resets=self.corrected,
            correction_sum_m=self.lift_sum,
            correction_max_m=self.lift_max,
            correction_mean_m=self.lift_sum / max(1, self.corrected),
            worst_candidate_penetration_m=self.worst_penetration,
            rejected_frame_examples=self.rejected_examples,
            scope=(
                "Training reset only; source references and evaluation "
                "unchanged; not a self-collision check"
            ),
        )
