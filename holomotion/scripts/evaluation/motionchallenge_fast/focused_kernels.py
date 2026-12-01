# Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted from mujoco_warp passive.py and solver.py for fixed-order GPU execution.
import warp as wp
from mujoco_warp._src import support


@wp.kernel(enable_backward=False)
def gravity(
    # Model:
    opt_gravity: wp.array[wp.vec3],
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_mass: wp.array2d[float],
    body_gravcomp: wp.array2d[float],
    dof_bodyid: wp.array[int],
    body_isdofancestor: wp.array2d[int],
    # Data in:
    xipos_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # Data out:
    qfrc_gravcomp_out: wp.array2d[float],
    nbodies: int,
):
    worldid, dofid = wp.tid()
    for bodyid in range(1, nbodies + 1):
        gravcomp = body_gravcomp[worldid % body_gravcomp.shape[0], bodyid]
        gravity = opt_gravity[worldid % opt_gravity.shape[0]]

        if gravcomp:
            force = (
                -gravity
                * body_mass[worldid % body_mass.shape[0], bodyid]
                * gravcomp
            )
            pos = xipos_in[worldid, bodyid]
            jac, _ = support.jac_dof(
                body_parentid,
                body_rootid,
                dof_bodyid,
                body_isdofancestor,
                subtree_com_in,
                cdof_in,
                pos,
                bodyid,
                dofid,
                worldid,
            )

            wp.atomic_add(
                qfrc_gravcomp_out[worldid], dofid, wp.dot(jac, force)
            )


@wp.func_native("__syncwarp();")
def sync_lanes(): ...


@wp.kernel(enable_backward=False)
def warp_force(
    count: wp.array[int],
    nnz: wp.array2d[int],
    adr: wp.array2d[int],
    col: wp.array3d[int],
    jac: wp.array3d[float],
    force: wp.array2d[float],
    mapping: wp.array2d[int],
    changed: wp.array[int],
    done: wp.array[bool],
    result: wp.array2d[float],
):
    world, lane = wp.tid()
    if done[world] or changed[world] == 0:
        return
    for row in range(count[world]):
        f = force[world, row]
        if f != 0.0:
            offset = adr[world, row]
            for j in range(lane, nnz[world, row], 32):
                idx = offset + j
                wp.atomic_add(
                    result[world], col[world, 0, idx], jac[world, 0, idx] * f
                )
            sync_lanes()
