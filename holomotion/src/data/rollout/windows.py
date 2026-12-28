"""Immutable trajectory shards, motion-family splits and sparse-mask sampling."""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract




from holomotion.src.core.representation.command_masks import MODES
from holomotion.src.core.representation.command_masks import mask_commands


def group_split(origin_family_id, val_fraction=.05):
    value = int(hashlib.sha256(origin_family_id.encode()).hexdigest()[:16], 16) / 2**64
    return "val" if value < val_fraction else "train"




def write_episode(directory, arrays, metadata, contract, *, split=None, metadata_sink=None):
    """One shard is one uninterrupted rollout/teacher shooting branch; no overwrites."""
    if split is not None and split not in ("train", "val"):
        raise ValueError("Explicit episode split must be train or val")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not metadata.get("origin_motion_family_id"):
        raise ValueError("Original motion family is mandatory for leakage-free splitting")
    required = ["proprio", "state", "teacher_action", "executed_action", "command_values", "command_offsets", "command_valid", "reference_height", "locomotion_eligible", "terminated", "truncated", "qpos", "qvel"]
    if metadata.get("sparse_condition_schema"):
        from holomotion.src.core.representation.sparse_goals import SCHEMA
        from holomotion.src.core.representation.sparse_goals import sparse_field_shapes
        if metadata["sparse_condition_schema"] != SCHEMA:
            raise ValueError("Unknown sparse condition schema")
        required += list(sparse_field_shapes(contract))
    if any(k not in arrays for k in required):
        raise ValueError("Missing required rollout fields")
    length = len(arrays["proprio"])
    if not length or any(len(arrays[k]) != length for k in required):
        raise ValueError("Unaligned trajectory arrays")
    for key, value in arrays.items():
        if np.asarray(value).dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite data: {key}")
    expected = {"proprio": (length, contract.proprio_dim), "state": (length, contract.state_dim), "teacher_action": (length, contract.num_actions), "executed_action": (length, contract.num_actions), "command_values": (length, contract.command_frames, contract.num_links, 9)}
    if metadata.get("sparse_condition_schema"):
        expected.update({key: (length, *shape) for key, shape in sparse_field_shapes(contract).items()})
    if any(arrays[k].shape != shape for k, shape in expected.items()):
        raise ValueError("Array shapes violate the trajectory contract")
    stem = str(metadata["episode_id"])
    path = directory / (stem + ".npz")
    meta_path = directory / (stem + ".json")
    if path.exists() or meta_path.exists():
        raise FileExistsError(path)
    with path.open("xb") as out:
        np.savez_compressed(out, **arrays)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {**metadata, "length": length, "file": path.name, "sha256": digest, "contract": asdict(contract), "contract_sha256": contract.fingerprint, "split": split if split is not None else group_split(metadata["origin_motion_family_id"])}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    if metadata_sink is not None:
        metadata_sink(meta)
    return meta_path


def rotation_from_xz(x):
    xaxis, zaxis = x[..., :3], x[..., 3:6]
    xaxis = xaxis / np.linalg.norm(xaxis, axis=-1, keepdims=True).clip(.000001)
    zaxis = zaxis - (zaxis * xaxis).sum(-1, keepdims=True) * xaxis
    zaxis = zaxis / np.linalg.norm(zaxis, axis=-1, keepdims=True).clip(.000001)
    yaxis = np.cross(zaxis, xaxis)
    return np.stack([xaxis, yaxis, zaxis], -1)


def xz_from_rotation(matrix):
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 2]], -1)


def anchor_states(states, anchor):
    result = states.copy()
    position = anchor[:3]
    rotation = rotation_from_xz(anchor[3:9])
    result[:, :3] = (states[:, :3] - position) @ rotation
    result[:, 3:9] = xz_from_rotation(np.einsum("ij,tjk->tik", rotation.T, rotation_from_xz(states[:, 3:9])))
    result[:, 9:12] = states[:, 9:12] @ rotation
    result[:, 12:15] = states[:, 12:15] @ rotation
    links = states[:, 73:].reshape(len(states), -1, 9)
    transformed = links.copy()
    transformed[..., :3] = (links[..., :3] - position) @ rotation
    transformed[..., 3:] = xz_from_rotation(np.einsum("ij,tnjk->tnik", rotation.T, rotation_from_xz(links[..., 3:])))
    result[:, 73:] = transformed.reshape(len(states), -1)
    return result.astype(np.float32)


def make_window(d, c, meta, row, start, mode_weights, *, mode=None, rng=None, time_sparse=False,
                posterior_uses_full_body=False):
    left, right = start - c.history_steps + 1, start + c.horizon
    eligible = bool(np.all(d["locomotion_eligible"][left:right]))
    modes = [key for key, value in mode_weights.items() if value > 0 and (key != "Pelvis-1" or eligible)]
    if not modes or (mode is not None and mode not in modes):
        raise ValueError("This window is not eligible for the requested control mode")
    if mode is None:
        weights = np.asarray([mode_weights[key] for key in modes], dtype=float)
        mode = str((rng if rng is not None else np.random).choice(modes, p=weights / weights.sum()))
    commands = None if time_sparse else mask_commands(d["command_values"][start], d["command_offsets"][start], d["command_valid"][start], mode, locomotion_eligible=eligible, reference_height=float(d["reference_height"][start]))
    states = anchor_states(d["state"][start:right], d["state"][start])
    target = np.concatenate([states, d["teacher_action"][start:right]], -1)
    if np.any(d["terminated"][left:right - 1]) or np.any(d["truncated"][left:right - 1]):
        raise ValueError("Trajectory contains an interior reset/termination")
    result = {"history": torch.from_numpy(d["proprio"][left:start + 1].copy()), "commands": None if time_sparse else torch.from_numpy(commands), "target": torch.from_numpy(target), "valid": torch.ones(c.horizon), "mode": mode, "locomotion_eligible": eligible, "row": row, "anchor": start, "source_id": meta["source_id"], "family_id": meta["origin_motion_family_id"]}
    if time_sparse:
        from holomotion.src.core.representation.sparse_goals import SCHEMA
        from holomotion.src.core.representation.sparse_goals import pack_goals
        if meta.get("sparse_condition_schema") != SCHEMA:
            raise ValueError("Sparse training cannot reuse old reference-origin trajectories")
        posterior_mode = "WholeBody-14" if posterior_uses_full_body else mode
        dense = pack_goals(d["sparse_dense_values"][start], np.arange(1, 6),
                           d["sparse_dense_valid"][start], posterior_mode)
        prior = pack_goals(d["sparse_prior_values"][start], d["sparse_offsets"][start],
                           d["sparse_valid"][start], mode, d["sparse_visible"][start])
        result.update(commands=torch.from_numpy(dense), prior_commands=torch.from_numpy(prior),
                      condition_profile=int(d["sparse_profile"][start]),
                      latent_noise=torch.from_numpy(d["sparse_noise"][start].copy()))
    return result


class RolloutWindows(Dataset):
    def __init__(self, roots, *, split="train", stride=1, mode_weights=None, seed=0, cache_size=4, deterministic_modes=False):
        self.mode_weights = mode_weights or {"Pelvis-1": .25, "VR-3": .25, "VR-5": .25, "WholeBody-14": .25}
        if any(k not in MODES or v < 0 for k, v in self.mode_weights.items()) or not any(v > 0 for v in self.mode_weights.values()):
            raise ValueError("Invalid mask probabilities")
        self.seed = seed
        self.stride = stride
        self.deterministic_modes = deterministic_modes
        self.rows, self.index = [], []
        self.contract = None
        for root in roots:
            for path in sorted(Path(root).glob("*.json")):
                meta = json.loads(path.read_text())
                if "contract" not in meta or meta["split"] != split or not meta.get("training_eligible", True) or meta.get("not_for_joint_trajectory_training", False):
                    continue
                contract = TrajectoryContract(**meta["contract"]).validate()
                if self.contract is not None and contract != self.contract:
                    raise ValueError("Incompatible datasets")
                self.contract = contract
                n = len(self.rows)
                self.rows.append((path.parent / meta["file"], meta))
                for start in range(contract.history_steps - 1, meta["length"] - contract.horizon + 1, stride):
                    self.index.append((n, start))
        if not self.index:
            raise ValueError("No complete uninterrupted history/future windows in this split")
        self._load = lru_cache(maxsize=cache_size)(self._read)

    @staticmethod
    def _read(path):
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    def __len__(self):
        return len(self.index)

    def get_item(self, index, mode=None):
        row, start = self.index[index]
        path, meta = self.rows[row]
        rng = np.random.default_rng([self.seed, int(row), int(start)]) if self.deterministic_modes else None
        return make_window(self._load(path), self.contract, meta, row, start, self.mode_weights, mode=mode, rng=rng)

    def __getitem__(self, index):
        return self.get_item(index)
