"""Instance-owned scratch for the pinned, serial convex collision host path.

Only a PrivateHost module receives this facade. Kernel code, array shapes and
upstream globals remain unchanged. An eager physics advance populates every
allocation site before graph capture; sealing rejects later allocation growth.
The owning backend must serialize physics calls and retain the bank with its
graph. Separate backends never share scratch.
"""

import sys
import types


class CollisionWorkspace(types.ModuleType):
    def __init__(self, warp_facade):
        super().__init__("warp")
        self._fallback = warp_facade
        self._arrays = {}
        self._sealed = False
        self._reuses = 0

    def __getattr__(self, name):
        return getattr(self._fallback, name)

    def empty(self, shape, dtype=float, device=None, **kwargs):
        if kwargs:
            raise ValueError("Unsupported pinned collision allocation options")
        caller = sys._getframe(1)
        site = (caller.f_code, caller.f_lasti)
        del caller
        return self._acquire(shape, dtype, device, site)

    def _acquire(self, shape, dtype, device, site):
        # Equal-sized, simultaneously live arrays retain distinct upstream
        # allocation roles, including when a subclass changes their shapes.
        dimensions = (shape,) if isinstance(shape, int) else tuple(shape)
        selected_device = self._fallback.get_device(device)
        key = (site, dimensions, dtype, selected_device.alias)
        if key in self._arrays:
            self._reuses += 1
            return self._arrays[key]
        if self._sealed:
            raise RuntimeError(
                "Collision workspace allocation changed after warmup"
            )
        array = self._fallback.empty(
            shape=shape, dtype=dtype, device=selected_device
        )
        self._arrays[key] = array
        return array

    def seal(self):
        if not self._arrays:
            raise RuntimeError(
                "Collision workspace must be warmed before sealing"
            )
        self._sealed = True

    def metadata(self):
        return dict(
            policy="pinned_convex_scratch_reuse_v1",
            buffers=len(self._arrays),
            allocated_bytes=sum(
                array.capacity for array in self._arrays.values()
            ),
            host_reuse_calls=self._reuses,
            sealed=self._sealed,
            capacity_or_kernel_changes=False,
        )
