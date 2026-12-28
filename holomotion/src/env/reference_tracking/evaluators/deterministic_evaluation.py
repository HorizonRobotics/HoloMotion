"""Complete-clip evaluation using the same ordered physics as training."""

from .evaluation import FullClipEvaluator


class DeterministicFullClipEvaluator(FullClipEvaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, evaluation_mode="deterministic_g1_v1", **kwargs
        )
