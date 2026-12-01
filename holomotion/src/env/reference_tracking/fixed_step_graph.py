"""Serial CUDA graph replay for a fixed tensor input and output contract."""

import json
import time

import torch


def _map_tensors(fn, value):
    if isinstance(value, tuple):
        return tuple(_map_tensors(fn, item) for item in value)
    if isinstance(value, dict):
        return {key: _map_tensors(fn, item) for key, item in value.items()}
    return fn(value)


class FixedStepGraph:
    def __init__(
        self,
        name,
        function,
        parameters=(),
        *,
        stream=None,
        clone_outputs=False,
    ):
        self._name = name
        self._function = function
        self._parameters = tuple(parameters)
        self._stream = stream
        self._clone_outputs = clone_outputs
        self._warmups = 0
        self._graph = None
        self._signature = None

    def __call__(self, *inputs):
        device = inputs[0].device
        signature = tuple(
            (t.shape, t.stride(), t.dtype, t.device) for t in inputs
        )
        if self._signature is None:
            self._signature = signature
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
        elif signature != self._signature:
            raise RuntimeError(
                f"{self._name} CUDA graph input signature changed"
            )

        if self._warmups < 3:
            # Warm up on actual batches or transitions. Each call counts once.
            current = torch.cuda.current_stream(device)
            self._stream.wait_stream(current)
            with torch.cuda.stream(self._stream):
                result = self._function(*inputs)
            current.wait_stream(self._stream)
            _map_tensors(lambda t: t.record_stream(current), result)
            for param in self._parameters:
                if param.grad is not None:
                    param.grad.record_stream(current)
            self._warmups += 1
            return result

        first_replay = self._graph is None
        if first_replay:
            started = time.monotonic()
            self._inputs = tuple(t.clone() for t in inputs)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=self._stream):
                self._result = _map_tensors(
                    torch.Tensor.detach, self._function(*self._inputs)
                )
        else:
            for target, source in zip(self._inputs, inputs, strict=True):
                target.copy_(source)
        self._graph.replay()
        if first_replay:
            torch.cuda.current_stream(device).synchronize()
            pool = torch.cuda.memory_snapshot(self._graph.pool())
            print(
                json.dumps(
                    dict(
                        phase=f"{self._name}_cuda_graph_ready",
                        capture_and_first_replay_seconds=time.monotonic()
                        - started,
                        torch_reserved_bytes=torch.cuda.memory_reserved(
                            device
                        ),
                        graph_pool_reserved_bytes=sum(
                            segment["total_size"] for segment in pool
                        ),
                    )
                ),
                flush=True,
            )
        if self._clone_outputs:
            # A caller can retain a transition across subsequent replays.
            return _map_tensors(torch.clone, self._result)
        return self._result
