from functools import lru_cache
import warp as wp
from mujoco_warp._src.collision_driver import _broadphase_filter


@lru_cache(None)
def mark_kernel(f, a, r, m, g):
    test = _broadphase_filter(f, a, r, m, g)

    @wp.kernel(module="unique", enable_backward=False)
    def mark(
        aabb: wp.array3d[wp.vec3],
        rb: wp.array2d[float],
        margin: wp.array2d[float],
        gap: wp.array2d[float],
        pairs: wp.array[wp.vec2i],
        ids: wp.array[wp.vec2i],
        pos: wp.array2d[wp.vec3],
        mat: wp.array2d[wp.mat33],
        flags: wp.array[int],
    ):
        world, i = wp.tid()
        pair = pairs[i]
        keep = (
            test(aabb, rb, margin, gap, pos, mat, pair[0], pair[1], world)
            or ids[i][1] >= 0
        )
        flags[world * pairs.shape[0] + i] = int(keep)

    return mark


@wp.kernel(enable_backward=False)
def emit(
    types: wp.array[int],
    pairs: wp.array[wp.vec2i],
    ids: wp.array[wp.vec2i],
    cap: int,
    flags: wp.array[int],
    prefix: wp.array[int],
    old: wp.array[int],
    out: wp.array[wp.vec2i],
    outids: wp.array[wp.vec2i],
    worlds: wp.array[int],
):
    world, i = wp.tid()
    idx = world * pairs.shape[0] + i
    if flags[idx] == 0:
        return
    dst = old[0] + prefix[idx] - 1
    if dst >= cap:
        return
    pair = pairs[i]
    if types[pair[0]] > types[pair[1]]:
        pair = wp.vec2i(pair[1], pair[0])
    out[dst] = pair
    outids[dst] = ids[i]
    worlds[dst] = world


@wp.kernel(enable_backward=False)
def finish(prefix: wp.array[int], total: wp.array[int]):
    total[0] = total[0] + prefix[prefix.shape[0] - 1]


def broadphase(launch, kernel, kw, cache):
    from warp.utils import array_scan

    get = kernel.adj.resolve_external_reference
    if get("enable_sleep") or get("incremental"):
        return False
    dim = kw["dim"]
    inp, out = kw["inputs"], kw["outputs"]
    key = (out[0].ptr, dim, wp.get_stream(out[0].device).is_capturing)
    if key not in cache:
        cache[key] = [
            wp.empty(dim[0] * dim[1], dtype=int, device=out[0].device)
            for _ in range(2)
        ]
    flags, prefix = cache[key]
    mark = mark_kernel(
        *(
            get(k)
            for k in (
                "opt_broadphase_filter",
                "ngeom_aabb",
                "ngeom_rbound",
                "ngeom_margin",
                "ngeom_gap",
            )
        )
    )
    launch(mark, dim=dim, inputs=[*inp[2:10], flags])
    array_scan(flags, prefix, inclusive=True)
    launch(
        emit,
        dim=dim,
        inputs=[inp[0], inp[6], inp[7], inp[11], flags, prefix, *out],
    )
    launch(finish, dim=1, inputs=[prefix, out[0]])
    return True
