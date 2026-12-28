"""Reference motion datasets, window sampling, and clip batch cache."""

from holomotion.src.data.reference.cache import MotionClipBatchCache
from holomotion.src.data.reference.dataset import (
    Hdf5MotionDataset,
    Hdf5RootDofDataset,
)
from holomotion.src.data.reference.factory import build_motion_datasets_from_cfg
from holomotion.src.data.reference.types import (
    ClipBatch,
    MotionClipSample,
    MotionWindow,
)

__all__ = [
    "ClipBatch",
    "Hdf5MotionDataset",
    "Hdf5RootDofDataset",
    "MotionClipBatchCache",
    "MotionClipSample",
    "MotionWindow",
    "build_motion_datasets_from_cfg",
]
