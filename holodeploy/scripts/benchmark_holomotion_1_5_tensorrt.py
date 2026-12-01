"""Replay a fixed-shape HEFT TensorRT engine without starting a controller."""

import argparse
import ctypes as c
import json
from ctypes.util import find_library
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorrt as trt

INPUTS = ("proprio", "reference", "previous_action", "memory", "step")
OUTPUTS = ("actions", "present_memory", "observation")


def load_cuda():
    cuda = c.CDLL(find_library("cudart") or "libcudart.so")
    for name, types in {
        "cudaMalloc": [c.POINTER(c.c_void_p), c.c_size_t],
        "cudaFree": [c.c_void_p],
        "cudaMemcpy": [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int],
    }.items():
        call = getattr(cuda, name)
        call.argtypes = types
        call.restype = c.c_int
    return cuda


def check_cuda(status):
    if status:
        raise RuntimeError(f"CUDA runtime returned error {status}")


def benchmark(engine_path, fixture, repeats):
    cuda = load_cuda()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    start = perf_counter()
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("TensorRT could not deserialize the engine")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("TensorRT could not create an execution context")
    load_seconds = perf_counter() - start
    names = tuple(
        engine.get_binding_name(i) for i in range(engine.num_bindings)
    )
    if (
        set(names) != set(INPUTS + OUTPUTS)
        or tuple(name for name in names if engine.binding_is_input(name))
        != INPUTS
    ):
        raise ValueError(f"Unexpected HEFT binding contract: {names}")
    host = {
        name: np.zeros(
            tuple(engine.get_binding_shape(name)),
            dtype=trt.nptype(engine.get_binding_dtype(name)),
        )
        for name in names
    }
    if (
        host["memory"].shape != host["present_memory"].shape
        or host["memory"].dtype != host["present_memory"].dtype
        or not np.issubdtype(host["step"].dtype, np.integer)
    ):
        raise ValueError("Incompatible recurrent or step bindings")
    count = len(fixture["resets"])
    if (
        not count
        or fixture["resets"][0] != 1
        or not np.isin(fixture["resets"], [0, 1]).all()
    ):
        raise ValueError(
            "Fixture requires binary reset flags and an initial reset"
        )
    for name in (*INPUTS[:3], "actions", "observation"):
        if host[name].shape[0] != 1 or fixture[name].shape != (
            count,
            *host[name].shape[1:],
        ):
            raise ValueError(f"Fixture shape does not match binding {name}")
    device = {}
    try:
        for name in names:
            pointer = c.c_void_p()
            check_cuda(cuda.cudaMalloc(c.byref(pointer), host[name].nbytes))
            device[name] = pointer
        bindings = [device[name].value for name in names]
        ms = []
        errors = {"actions": 0.0, "observation": 0.0}
        for replay in range(repeats + 1):
            step = 0
            for i, reset in enumerate(fixture["resets"]):
                if reset:
                    host["memory"].fill(0)
                    step = 0
                for name in INPUTS[:3]:
                    host[name][0] = fixture[name][i]
                host["step"].fill(step)
                start = perf_counter()
                for name in INPUTS:
                    array = host[name]
                    check_cuda(
                        cuda.cudaMemcpy(
                            device[name], array.ctypes.data, array.nbytes, 1
                        )
                    )
                if not context.execute_v2(bindings):
                    raise RuntimeError("TensorRT execution failed")
                for name in OUTPUTS:
                    array = host[name]
                    check_cuda(
                        cuda.cudaMemcpy(
                            array.ctypes.data, device[name], array.nbytes, 2
                        )
                    )
                host["memory"][:] = host["present_memory"]
                if replay:
                    ms.append((perf_counter() - start) * 1e3)
                else:
                    for name in errors:
                        delta = np.max(
                            np.abs(host[name][0] - fixture[name][i])
                        )
                        if not np.isfinite(delta):
                            raise ValueError(f"Non-finite {name} at frame {i}")
                        errors[name] = max(errors[name], float(delta))
                step += 1
            if replay == 0:
                delta = np.max(
                    np.abs(host["memory"] - fixture["final_memory"])
                )
                if not np.isfinite(delta):
                    raise ValueError("Non-finite final memory")
                errors["final_memory"] = float(delta)
    finally:
        for pointer in device.values():
            cuda.cudaFree(pointer)
    return {
        "tensorrt_version": trt.__version__,
        "engine_load_seconds": load_seconds,
        "warmup_steps": count,
        "measured_steps": len(ms),
        "step_ms": {
            f"p{q}": float(np.percentile(ms, q)) for q in (50, 95, 99)
        },
        "max_abs_error": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.repeats < 1 or not np.isfinite(args.atol) or args.atol <= 0:
        parser.error("repeats and atol must be positive")
    with np.load(args.fixture, allow_pickle=False) as fixture:
        report = benchmark(args.engine, dict(fixture), args.repeats)
    report["scope"] = "TensorRT step, host transfers and recurrent KV feedback"
    report["atol"] = args.atol
    report["passed"] = max(report["max_abs_error"].values()) <= args.atol
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
