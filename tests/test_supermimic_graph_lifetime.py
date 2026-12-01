"""Torch temporaries in a Warp physics graph survive allocator reuse."""

import torch
import pytest
import warp as wp

from holomotion.src.env.reference_tracking.deterministic_gpu import (
    DeterministicTrackingBackend,
)


@wp.kernel
def add_values(source: wp.array[float], target: wp.array[float]):
    i = wp.tid()
    target[i] += source[i]


class TemporaryPhysics(DeterministicTrackingBackend):
    def __init__(self):
        self.device = "cuda:0"
        wp.init()
        self.torch_stream = torch.cuda.current_stream(self.device)
        self.stream = wp.stream_from_torch(self.torch_stream)
        self.source = torch.ones(4096, device=self.device)
        self.target = torch.zeros_like(self.source)

    def _advance(self):
        temporary = torch.arange(4096, device=self.device) * self.source
        wp.launch(
            add_values,
            dim=4096,
            inputs=[wp.from_torch(temporary)],
            outputs=[wp.from_torch(self.target)],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph interop")
def test_owned_graph_preserves_temporaries_and_default_stream_order():
    physics = TemporaryPhysics()
    with wp.ScopedStream(physics.stream):
        physics._advance()
    torch.cuda.synchronize()
    physics.target.zero_()
    physics._capture_advance()
    expected = torch.arange(4096, device=physics.device)
    for iteration in range(1, 7):
        trash = [
            torch.full((2**k,), float("nan"), device=physics.device)
            for k in range(8, 19)
        ]
        del trash
        torch.cuda.empty_cache()
        physics._replay_advance()
        # Immediate reads on the original default stream must observe the
        # current result, rather than a one-step-old value on another stream.
        assert torch.equal(physics.target, expected * iteration)
