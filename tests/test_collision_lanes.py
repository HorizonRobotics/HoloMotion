"""Qualification guards for lane-local scratch and untouched CCD semantics."""

import ast
import inspect
from textwrap import dedent
from types import SimpleNamespace

import pytest
from test_collision_workspace import Allocator

from holomotion.src.env.reference_tracking.collision_lanes import (
    SCRATCH_ARGUMENTS,
    LaneCollisionWorkspace,
    ScratchRows,
    lane_kernel,
)


def allocate_equal_roles(bank):
    first = bank.empty((1024, 16), dtype=float)
    second = bank.empty((1024, 16), dtype=float)
    return first, second


def test_lane_storage_is_bounded_and_does_not_alias_live_roles():
    provider = Allocator()
    bank = LaneCollisionWorkspace(provider, None, "_test")
    bank._rows = 8
    bank._original_capacity = 1024
    a, b = allocate_equal_roles(bank)
    assert a is not b and a.capacity == b.capacity == 8 * 16 * 4
    bank.seal()
    assert allocate_equal_roles(bank) == (a, b)
    with pytest.raises(ValueError, match="scratch allocation"):
        bank.empty((2048, 16))
    kernel = SimpleNamespace()
    bank._selected_ids.add(id(kernel))
    assert bank.selected_kernel(kernel, 8) is kernel
    with pytest.raises(ValueError, match="exceeds scratch lanes"):
        bank.selected_kernel(kernel, 9)


def test_only_scratch_rows_change_and_capacity_counters_stay_intact():
    source = """
def evaluate():
    ccdid = wp.atomic_add(nccd_in, geomgeomid, 1)
    if ccdid >= naccdmax_in:
        overflow_out[worldid] = 1
        return
    a = epa_vert_in[ccdid]
    b = epa_face_in[ccdid, faceid]
    nccd_in[geomgeomid] = ccdid
"""
    expected = source.replace(
        "epa_vert_in[ccdid]", "epa_vert_in[scratch_lane]"
    )
    expected = expected.replace(
        "epa_face_in[ccdid,", "epa_face_in[scratch_lane,"
    )
    tree = ScratchRows().visit(ast.parse(source))
    assert ast.dump(tree) == ast.dump(ast.parse(expected))
    with pytest.raises(ValueError, match="scratch index"):
        ScratchRows().visit(ast.parse("x = epa_vert_in[other]"))


def test_real_pinned_kernel_clone_preserves_original_closure_and_ast():
    wp = pytest.importorskip("warp")
    convex = pytest.importorskip("mujoco_warp._src.collision_convex")
    original = convex.ccd_kernel_builder(6, 6, 35, 16, True, 0, 128, 0)
    index = original.func.__code__.co_freevars.index("eval_ccd_write_contact")
    evaluator = original.func.__closure__[index].cell_contents
    original_tree = ast.dump(evaluator.adj.tree)
    original_globals = dict(original.func.__globals__)
    cloned = lane_kernel(wp, original, "_qualification_test")
    selected = cloned.func.__closure__[index].cell_contents
    assert selected is not evaluator
    assert ast.dump(evaluator.adj.tree) == original_tree
    assert original.func.__globals__ == original_globals
    transformed = ScratchRows()
    transformed.visit(ast.parse(dedent(inspect.getsource(evaluator.func))))
    assert set(transformed.counts) == SCRATCH_ARGUMENTS
    assert sum(transformed.counts.values()) == 20
    assert ast.dump(selected.adj.tree) != original_tree
    assert original.key == cloned.key
    assert original.options == cloned.options
    for left, right in zip(
        original.func.__closure__, cloned.func.__closure__, strict=True
    ):
        if left.cell_contents is not evaluator:
            assert left.cell_contents is right.cell_contents


def test_private_host_installs_builder_and_imported_dispatch_per_instance():
    wp = pytest.importorskip("warp")
    convex = pytest.importorskip("mujoco_warp._src.collision_convex")
    driver = pytest.importorskip("mujoco_warp._src.collision_driver")
    from holomotion.src.evaluation.reference_tracking.canonical_gpu import (
        private_host,
    )

    original = convex.convex_narrowphase
    builder = convex.ccd_kernel_builder
    imported = driver.convex_narrowphase
    host = private_host.PrivateHost(
        private_host.WarpFacade(wp, wp.launch, wp.launch_tiled)
    )
    bank = LaneCollisionWorkspace(host.warp, host, "_private_host_test")
    bank.install(convex)
    assert convex.convex_narrowphase is original
    assert convex.ccd_kernel_builder is builder
    assert driver.convex_narrowphase is imported
    assert (
        host.module(driver).convex_narrowphase
        is host.module(convex).convex_narrowphase
    )
    kernel = bank.kernel_builder(6, 6, 35, 16, True, 0, 128, 0)
    assert bank.kernel_builder(6, 6, 35, 16, True, 0, 128, 0) is kernel
    other_host = private_host.PrivateHost(
        private_host.WarpFacade(wp, wp.launch, wp.launch_tiled)
    )
    other = LaneCollisionWorkspace(
        other_host.warp, other_host, "_other_host_test"
    )
    other.install(convex)
    assert (
        host.module(convex).convex_narrowphase
        is not other_host.module(convex).convex_narrowphase
    )
