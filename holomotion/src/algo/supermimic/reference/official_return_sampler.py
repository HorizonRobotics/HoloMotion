"""Re-export OfficialReturnSampler from data.reference.sampling."""
from holomotion.src.data.reference.sampling.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
    record_native_transition,
)

__all__ = ["OfficialReturnSampler", "ReturnSamplerConfig", "record_native_transition"]
