"""Overlap the first Actor compilation with world-only updates on one GPU.

Set HOLOMOTION_ACTOR_SIGNATURE_EXPORT to record a real call's input tree.
Pass that JSON file through HOLOMOTION_ACTOR_SIGNATURE on a fresh worker.
The worker compiles locally and checks the actual inputs and lowered code
before applying the first update.
"""

import hashlib
import json
from concurrent.futures import Future
from pathlib import Path
from threading import Thread

import jax
import jax.numpy as jnp
from jax.experimental.layout import Layout


def signature(value):
    if isinstance(value, dict):
        return ["dict", [[k, signature(value[k])] for k in sorted(value)]]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [signature(item) for item in value]]
    if type(value) in (bool, int, float):
        return ["scalar", value]
    return [
        "array",
        list(value.shape),
        str(value.dtype),
        value.weak_type,
        value.committed,
    ]


def abstract(spec, device):
    kind, data, *attrs = spec
    if kind == "dict":
        return {key: abstract(item, device) for key, item in data}
    if kind == "tuple":
        return tuple(abstract(item, device) for item in data)
    if kind == "list":
        return [abstract(item, device) for item in data]
    if kind == "scalar":
        return data
    if kind != "array":
        raise ValueError(f"Unrecognized Actor signature field {kind}")
    dtype, weak, committed = attrs
    return jax.ShapeDtypeStruct(
        tuple(data),
        jnp.dtype(dtype),
        weak_type=weak,
        sharding=jax.sharding.SingleDeviceSharding(device)
        if committed
        else None,
    )


def fingerprint(lowered):
    return hashlib.sha256(lowered.as_text().encode()).digest()


class ActorPrecompile:
    def __init__(self, path):
        self.path = Path(path)
        self.ready = Future()

    def start(self, fn):
        def compile_signature():
            try:
                (device,) = jax.local_devices()
                spec = json.loads(self.path.read_text())
                lowered = fn.lower(*abstract(spec, device))
                result = (
                    fn,
                    spec,
                    fingerprint(lowered),
                    lowered.compile(),
                    device,
                )
            except Exception as exc:
                print(
                    json.dumps(
                        dict(
                            phase="actor_precompile_fallback", reason=str(exc)
                        )
                    ),
                    flush=True,
                )
                result = None
            self.ready.set_result(result)

        Thread(
            target=compile_signature, name="actor-precompile", daemon=True
        ).start()

    def match(self, fn, args, lowered):
        if not self.ready.done():
            return None
        prepared = self.ready.result()
        if prepared is None:
            return None
        original, spec, digest, executable, device = prepared
        if (
            original is not fn
            or signature(args) != spec
            or fingerprint(lowered) != digest
        ):
            return None
        # Require the dense single-device layout used by the DLPack inputs.
        for value in jax.tree.leaves(args):
            if isinstance(value, jax.Array):
                layout = value.format.layout
                expected = Layout(tuple(range(value.ndim)), tiling=())
                if value.devices() != {device} or layout != expected:
                    return None
        return executable
