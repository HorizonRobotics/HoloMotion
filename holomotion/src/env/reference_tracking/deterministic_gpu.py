"""Pinned G1 physics with independent worlds and ordered per-world updates.

The evaluation implementation supplies its source/model checks and numerical
ordering. This adapter removes its global contact-allocation serialization.
Training qualification is separate from canonical_gpu_v1 evaluation evidence.
"""

import inspect
import hashlib
from functools import lru_cache

import mujoco
import torch
import warp as wp
from mujoco_warp._src.types import ContactType

from holomotion.src.evaluation.reference_tracking.canonical_gpu.driver import (
    CanonicalDriver,
)
from holomotion.src.env.reference_tracking.warp_backend import (
    WarpTrackingBackend,
)


@lru_cache(maxsize=None)
def contact_init(is_sparse: bool, newton: bool, adhesion: bool):
    """Original pyramidal allocation, ascending contacts within each world."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        body_weldid: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        dof_parentid: wp.array[int],
        geom_bodyid: wp.array[int],
        njmax_in: int,
        njmax_nnz_in: int,
        nacon_in: wp.array[int],
        dist_in: wp.array[float],
        condim_in: wp.array[int],
        includemargin_in: wp.array[float],
        adhesion_in: wp.array[float],
        worldid_in: wp.array[int],
        geom_in: wp.array[wp.vec2i],
        type_in: wp.array[int],
        nefc_out: wp.array[int],
        contact_efc_address_out: wp.array2d[int],
        efc_id_out: wp.array2d[int],
        efc_jtdaj_adr_out: wp.array2d[int],
        efc_jtdaj_nrow_out: wp.array2d[int],
        efc_jtdaj_nblock_out: wp.array[int],
        efc_J_rownnz_out: wp.array2d[int],
        efc_J_rowadr_out: wp.array2d[int],
        efc_nnz_out: wp.array[int],
        world_contact_start: wp.array[int],
    ):
        worldid = wp.tid()
        for contact_index in range(
            world_contact_start[worldid], world_contact_start[worldid + 1]
        ):
            conid = int(contact_index)
            if conid >= nacon_in[0]:
                continue
            if not (type_in[conid] & ContactType.CONSTRAINT):
                continue
            condim = condim_in[conid]
            pos = dist_in[conid] - includemargin_in[conid]
            active = pos < 0.0
            if wp.static(adhesion):
                active = active or adhesion_in[conid] != 0.0
            if not active:
                continue
            ndim = int(1)
            if condim != 1:
                ndim = 2 * (condim - 1)
            base_efcid = wp.atomic_add(nefc_out, worldid, ndim)
            for dim in range(ndim):
                efcid = base_efcid + dim
                if efcid >= njmax_in:
                    contact_efc_address_out[conid, dim] = -1
                else:
                    contact_efc_address_out[conid, dim] = efcid
                    efc_id_out[worldid, efcid] = conid
            if wp.static(is_sparse and newton):
                if base_efcid < njmax_in:
                    jgid = wp.atomic_add(efc_jtdaj_nblock_out, worldid, 1)
                    efc_jtdaj_adr_out[worldid, jgid] = base_efcid
                    efc_jtdaj_nrow_out[worldid, jgid] = wp.min(
                        ndim, njmax_in - base_efcid
                    )
            if wp.static(is_sparse):
                geom = geom_in[conid]
                body1 = body_weldid[geom_bodyid[geom[0]]]
                body2 = body_weldid[geom_bodyid[geom[1]]]
                da1 = int(body_dofadr[body1] + body_dofnum[body1] - 1)
                da2 = int(body_dofadr[body2] + body_dofnum[body2] - 1)
                rownnz = int(0)
                while da1 >= 0 or da2 >= 0:
                    da = wp.max(da1, da2)
                    if da1 == da and da2 == da:
                        break
                    if da1 == da:
                        da1 = dof_parentid[da1]
                    if da2 == da:
                        da2 = dof_parentid[da2]
                    rownnz += 1
                rowadr = wp.atomic_add(efc_nnz_out, worldid, rownnz * ndim)
                if rowadr + rownnz * ndim > njmax_nnz_in:
                    continue
                for dim in range(ndim):
                    efcid = base_efcid + dim
                    if efcid < njmax_in:
                        efc_J_rowadr_out[worldid, efcid] = (
                            rowadr + dim * rownnz
                        )
                        efc_J_rownnz_out[worldid, efcid] = rownnz

    return kernel


class DeterministicDriver(CanonicalDriver):
    """Keep pinned reference ordering while allowing concurrent worlds."""

    def __init__(self, cpu_model, *, reuse_collision_workspace=False,
                 training_integrator="implicitfast", training_substeps=4):
        # Reuse the exact qualified G1 model/source boundary. This class owns
        # its training dispatch and must be qualified independently.
        from .unitree import is_unitree_model
        from .mixed_actuation import is_mixed_model

        self.mixed_actuators = is_mixed_model(cpu_model)
        self.unitree = is_unitree_model(cpu_model)
        self._initialize_pinned_g1(
            cpu_model,
            protocol_pin_name="curriculum_protocol_pin.json"
            if self.mixed_actuators
            else "unitree_protocol_pin.json"
            if self.unitree
            else "protocol_pin.json",
        )
        if training_integrator not in ("implicitfast", "implicit"):
            raise ValueError("Unsupported training physics integrator")
        if type(training_substeps) is not int or training_substeps not in (4, 8, 16, 32, 64):
            raise ValueError("Training substeps must divide the 20ms control interval")
        self.training_substeps = training_substeps
        self.base_model_digest = self.model_digest
        self.training_integrator = training_integrator
        if training_integrator == "implicit":
            # First verify the unchanged pinned base model above, then own this
            # explicitly requested integration-only change. Geometry and actuator
            # topology retain the verified base model's values.
            cpu_model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
            self.model_digest = hashlib.sha256(cpu_model.__getstate__()).hexdigest()
            self.known.update({
                "_map_m2d",
                "deriv_rne_cvel_cdof_dot",
                "deriv_rne_cacc_cfrcbody_forward",
                "deriv_rne_cfrcbody_backward",
                "deriv_rne_body2jnt_sparse",
                "_factor_solve_lu_sparse_fused__locals__kernel",
            })
            # Only the backward body pass has colliding floating-point writes:
            # siblings add to one parent. Order its node/DOF rows per world.
            self.modified.add("deriv_rne_cfrcbody_backward")
            self.world_rows.add("deriv_rne_cfrcbody_backward")
            from mujoco_warp._src import derivative
            from .implicit_workspace import ImplicitRNEWorkspace

            private_derivative = self.host.module(derivative)
            self.implicit_workspace = ImplicitRNEWorkspace(private_derivative.wp)
            private_derivative.wp = self.implicit_workspace
            private_derivative.deriv_rne_vel = self.implicit_workspace.wrap(
                private_derivative.deriv_rne_vel
            )
        if training_substeps != 4:
            cpu_model.opt.timestep = 0.02 / training_substeps
            self.model_digest = hashlib.sha256(cpu_model.__getstate__()).hexdigest()
        # A stable, content-addressed namespace reuses compiled code across
        # fresh processes. Native/evaluation dispatch remains instance-owned.
        digest = hashlib.sha256(
            (self.source_digest + self.model_digest + "training_v1").encode()
        ).hexdigest()[:16]
        self.namespace = "_deterministic_g1_" + digest
        self.world_contact_start = None
        self.collision_workspace = None
        if reuse_collision_workspace:
            from mujoco_warp._src import collision_convex

            from .collision_lanes import LaneCollisionWorkspace

            self.collision_workspace = LaneCollisionWorkspace(
                self.host.warp, self.host, self.namespace
            )
            self.collision_workspace.install(collision_convex)

    def seal_collision_workspace(self):
        if self.collision_workspace is not None:
            self.collision_workspace.seal()

    def sort_contacts(self, data):
        super().sort_contacts(data)
        worlds = wp.to_torch(data.contact.worldid)
        index = torch.arange(worlds.shape[0], device=worlds.device)
        valid_worlds = torch.where(
            index < wp.to_torch(data.nacon)[0], worlds, data.nworld
        )
        self.world_contact_start = torch.searchsorted(
            valid_worlds,
            torch.arange(data.nworld + 1, device=worlds.device),
            out_int32=True,
        )

    def launch(self, kernel, *args, **kwargs):
        if kernel.key == "_efc_contact_init__locals__kernel":
            values = [*kwargs.get("inputs", []), *kwargs.get("outputs", [])]
            assert not args and self.world_contact_start is not None
            names = inspect.signature(kernel.func).parameters
            mapping = dict(zip(names, values))
            if kernel.adj.resolve_external_reference("IS_ELLIPTIC"):
                raise ValueError(
                    "Deterministic G1 requires pyramidal contacts"
                )
            selected = contact_init(
                kernel.adj.resolve_external_reference("is_sparse"),
                kernel.adj.resolve_external_reference("newton"),
                kernel.adj.resolve_external_reference("flg_adhesion"),
            )
            self.stats[kernel.key] = self.stats.get(kernel.key, 0) + 1
            return wp.launch(
                selected,
                dim=mapping["nefc_out"].shape[0],
                inputs=[*values, wp.from_torch(self.world_contact_start)],
            )
        if kernel.key in (
            "_solve_done__locals__kernel",
            "_update_gradient_zero_grad_dot__locals__kernel",
        ):
            # _solve_done only shares an integer decrement of nsolving. Its
            # final value is independent of order. Other outputs have one
            # writer per world. zero_grad_dot also has one writer per world.
            self.stats[kernel.key] = self.stats.get(kernel.key, 0) + 1
            return wp.launch(kernel, *args, **kwargs)
        if self.collision_workspace is not None:
            kernel = self.collision_workspace.selected_kernel(
                kernel, kwargs.get("dim", args[0] if args else None)
            )
        return super().launch(kernel, *args, **kwargs)

    def metadata(self):
        result = super().metadata()
        result.update(
            mode="deterministic_g1_mixed_training_v1"
            if self.mixed_actuators
            else "deterministic_g1_unitree_training_v1"
            if self.unitree
            else "deterministic_g1_training_v1",
            new_evaluation_protocol=True,
            independent_world_contact_allocation=True,
            training_integrator=self.training_integrator,
            training_substeps=self.training_substeps,
            physics_timestep_s=0.02 / self.training_substeps,
            control_timestep_s=0.02,
            base_model_sha256=self.base_model_digest,
        )
        if self.training_integrator == "implicit":
            result["mode"] += "_implicit"
            result["integration_only_override"] = True
        if self.collision_workspace is not None:
            result["collision_workspace"] = self.collision_workspace.metadata()
        return result


class DeterministicTrackingBackend(WarpTrackingBackend):
    def __init__(self, model, *args, reuse_collision_workspace=False,
                 training_integrator="implicitfast", training_substeps=4, **kwargs):
        self.canonical = DeterministicDriver(
            model, reuse_collision_workspace=reuse_collision_workspace,
            training_integrator=training_integrator, training_substeps=training_substeps,
        )
        self._convex_kernel_builder = (
            self.canonical.collision_workspace.kernel_builder
            if self.canonical.collision_workspace is not None else None
        )
        super().__init__(model, *args, **kwargs)
        self.canonical.seal_collision_workspace()

    def _advance(self):
        if not self.model.is_sparse:
            raise ValueError("Deterministic G1 requires sparse constraints")
        for substep in range(self.canonical.training_substeps):
            if self.physics_protection is not None:
                self.physics_protection.before_substep(substep)
            self._update_actuator()
            if self.physics_protection is not None:
                self.physics_protection.after_actuator(substep)
            self.canonical.step(self.model, self.data)
            self._overflow_seen.bitwise_or_(wp.to_torch(self.data.overflow))
            if self.physics_protection is not None:
                self.physics_protection.after_substep(substep)

    def _capture_advance(self):
        # The ordering pass uses Torch sort/gather temporaries. Capturing only
        # with Warp does not register those allocations with Torch's graph
        # allocator. A later learner allocation or empty_cache could then
        # recycle captured pointers. Torch must own this graph's memory pool.
        canonical = getattr(self, "canonical", None)
        if canonical is not None:
            canonical.seal_collision_workspace()
        torch.cuda.synchronize(self.device)
        self.capture_torch_stream = torch.cuda.Stream(device=self.device)
        self.capture_stream = wp.stream_from_torch(self.capture_torch_stream)
        self.graph = torch.cuda.CUDAGraph()
        with (
            wp.ScopedStream(self.capture_stream),
            torch.cuda.graph(self.graph, stream=self.capture_torch_stream),
        ):
            with wp.ScopedCapture(
                stream=self.capture_stream,
                external=True,
                capture_mode=wp.CaptureMode.GLOBAL,
            ) as capture:
                self._advance()
        # Keep Warp's external-capture resources alive with the Torch graph.
        self.warp_capture_resources = capture.graph

    def enable_transition_graph(self):
        from holomotion.src.env.reference_tracking import (
            fixed_step_graph,
        )

        self._transition_graph = fixed_step_graph.FixedStepGraph(
            "transition_labels",
            self._transition_labels,
            stream=self.capture_torch_stream,
            clone_outputs=True,
        )

    def _replay_advance(self):
        # Retain the original Torch stream object. ExternalStream(0) can
        # create another stream instead of wrapping the legacy default.
        with torch.cuda.stream(self.torch_stream):
            self.graph.replay()
