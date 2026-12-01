"""Scratch must preserve simultaneously live roles and backend isolation."""

import math
from types import SimpleNamespace

import pytest

from holomotion.src.env.reference_tracking.collision_workspace import (
    CollisionWorkspace,
)


class Allocator:
    def __init__(self):
        self.calls = []

    def get_device(self, device):
        return SimpleNamespace(alias=device or "cuda:0")

    def empty(self, *, shape, dtype, device):
        shape = (shape,) if isinstance(shape, int) else shape
        result = SimpleNamespace(capacity=math.prod(shape) * 4)
        self.calls.append(result)
        return result


def collision_step(facade, width=8):
    first = facade.empty((width,), dtype=float)
    second = facade.empty((width,), dtype=float)
    return first, second


def test_live_equal_size_roles_do_not_alias_and_repeated_steps_reuse():
    allocator = Allocator()
    facade = CollisionWorkspace(allocator)
    first, second = collision_step(facade)
    assert first is not second
    facade.seal()
    for _ in range(4):
        again = collision_step(facade)
        assert again[0] is first and again[1] is second
    assert len(allocator.calls) == 2
    assert facade.metadata()["allocated_bytes"] == 64


def test_sealed_capture_cannot_allocate_a_new_shape():
    facade = CollisionWorkspace(Allocator())
    collision_step(facade)
    facade.seal()
    with pytest.raises(RuntimeError, match="after warmup"):
        collision_step(facade, width=16)


def test_backend_banks_never_share_allocations_or_mutate_provider():
    allocator = Allocator()
    original = allocator.empty
    first, second = (CollisionWorkspace(allocator) for _ in range(2))
    a, b = collision_step(first), collision_step(second)
    assert all(x is not y for x, y in zip(a, b, strict=True))
    assert allocator.empty == original
    assert len(allocator.calls) == 4


def test_unqualified_allocation_options_fail_and_empty_warmup_is_rejected():
    facade = CollisionWorkspace(Allocator())
    with pytest.raises(ValueError, match="allocation options"):
        facade.empty(8, requires_grad=True)
    with pytest.raises(RuntimeError, match="warmed"):
        facade.seal()
