"""Instance-owned RNE scratch for sequential implicit physics substeps.

The pinned upstream function requests four zero-initialized arrays. Reusing
those same arrays on the owning physics stream avoids keeping four sets alive
in a CUDA graph. Every invocation zeros every array before its original use.
"""


class ImplicitRNEWorkspace:
    def __init__(self, facade):
        self.facade = facade
        self.slots = []
        self.index = None

    def __getattr__(self, name):
        return getattr(self.facade, name)

    def zeros(self, shape, dtype, **kwargs):
        if self.index is None:
            return self.facade.zeros(shape, dtype=dtype, **kwargs)
        index = self.index
        self.index += 1
        signature = (tuple(shape), dtype, tuple(sorted(kwargs.items())))
        if index == len(self.slots):
            array = self.facade.zeros(shape, dtype=dtype, **kwargs)
            self.slots.append((signature, array))
        else:
            expected, array = self.slots[index]
            if expected != signature:
                raise ValueError("Implicit RNE scratch shape/device changed")
            array.zero_()
        return array

    def wrap(self, operation):
        def managed(*args, **kwargs):
            if self.index is not None:
                raise RuntimeError(
                    "Concurrent implicit RNE dispatch unsupported"
                )
            self.index = 0
            try:
                result = operation(*args, **kwargs)
                if self.index != 4:
                    raise RuntimeError(
                        "Pinned implicit RNE allocation contract changed"
                    )
                return result
            finally:
                self.index = None

        return managed
