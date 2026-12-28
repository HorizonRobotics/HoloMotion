"""Shared named spatial-control masks and NumPy command packing."""
import numpy as np


MODES = {"Pelvis-1": [0], "VR-3": [0, 10, 13], "VR-5": [0, 3, 6, 10, 13], "WholeBody-14": list(range(14))}


def mask_commands(command_values, offsets, time_valid, mode, *, locomotion_eligible,
                  reference_height=0.0, visible=None):
    if mode == "Pelvis-1" and not locomotion_eligible:
        raise ValueError("Pelvis-1 requires a locomotion-eligible window")
    x = np.asarray(command_values, dtype=np.float32)
    mask = np.zeros(x.shape[:-1], dtype=np.float32)
    mask[:, MODES[mode]] = 1
    valid = np.asarray(time_valid, dtype=np.float32).reshape(-1, 1)
    mask *= valid
    if visible is not None:
        mask *= np.asarray(visible, dtype=np.float32)[:, None]
    hidden = np.where(mask[..., None] > 0, x, 0).reshape(len(x), -1)
    return np.concatenate([hidden, mask, np.asarray(offsets, dtype=np.float32).reshape(-1, 1), valid, np.full_like(valid, reference_height) * mask[:, :1]], -1)
