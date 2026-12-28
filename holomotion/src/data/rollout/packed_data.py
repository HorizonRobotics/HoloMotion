"""Checksum-verified local memory maps for efficient random-window BC training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.data.rollout.windows import MODES
from holomotion.src.data.rollout.windows import make_window


def field_shapes(c):
    return {"proprio": (c.proprio_dim,), "state": (c.state_dim,), "teacher_action": (c.num_actions,), "command_values": (c.command_frames, c.num_links, 9), "command_offsets": (c.command_frames,), "command_valid": (c.command_frames,), "reference_height": (), "locomotion_eligible": (), "terminated": (), "truncated": ()}


def _cache_manifest(root):
    root = Path(root).resolve()
    proof = json.loads((root / "COMPLETE.json").read_text())
    raw = (root / "manifest.json").read_bytes()
    if proof.get("cache_manifest_sha256") and hashlib.sha256(raw).hexdigest() != proof["cache_manifest_sha256"]:
        raise ValueError("Packed cache manifest changed")
    manifest = json.loads(raw)
    if proof["status"] != "passed" or manifest["input_manifest_sha256"] != proof["input_manifest_sha256"]:
        raise ValueError("Packed cache identity mismatch")
    return manifest, proof


def localized_goal_arrays(data, payload_sha256, half_width_m):
    """Reuse teacher labels; translate goals by one noisy actual-root reading."""
    import torch
    from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
    from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
    from holomotion.src.core.representation.link_observation.link_observation import root_orientation_from_gravity
    seed = int.from_bytes(hashlib.sha256((payload_sha256 + ":localization_v1").encode()).digest()[:8], "little")
    generator = torch.Generator().manual_seed(seed)
    qpos, proprio = torch.from_numpy(data["qpos"]), torch.from_numpy(data["proprio"])
    world_error = (2 * torch.rand(qpos[:, :3].shape, generator=generator) - 1) * half_width_m
    orientation = root_orientation_from_gravity(qpos[:, 3:7], proprio[:, :3])
    local_error = quat_apply_wxyz(quat_conjugate_wxyz(orientation), world_error).numpy()
    result = {}
    for name, valid in (("sparse_dense_values", data["sparse_dense_valid"] > 0),
                        ("sparse_prior_values", (data["sparse_valid"] > 0) | (data["sparse_offsets"] <= 0))):
        value = data[name].copy()
        value[..., :3] -= local_error[:, None, None, :] * valid[..., None, None]
        result[name] = value
    return result


def pack_rollouts(input_manifest, output, *, expected_sha256=None, workers=8,
                  progress_path=None, reuse_roots=(), include_dynamics=False, include_sparse=False,
                  sparse_localization_noise_m=None):
    """Verify each new payload once; reuse immutable prior memory-map chunks."""
    body = Path(input_manifest).read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Training episode manifest checksum mismatch")
    source_digest = digest
    noise_contract = None
    if sparse_localization_noise_m is not None:
        from holomotion.src.core.representation.sparse_goals import localization_noise_level
        if not include_sparse or not include_dynamics:
            raise ValueError("Localization adaptation requires sparse goals and physical states")
        noise_contract = dict(algorithm="world_uniform_from_payload_sha256_v1",
                              half_width_m=localization_noise_level(sparse_localization_noise_m))
        digest = hashlib.sha256(json.dumps(dict(source_manifest_sha256=source_digest,
            sparse_localization_adaptation=noise_contract), sort_keys=True).encode()).hexdigest()
    source = json.loads(body)
    if source["schema"] != "joint_sa_fm_episode_index_v1" or not (
            source.get("validated_payloads") or source.get("payload_validation") == "during_packing"):
        raise ValueError("An immutable episode index with payload verification is required")
    if workers < 1:
        raise ValueError("Packing workers must be positive")
    c = TrajectoryContract(**source["contract"]).validate()
    output = Path(output).resolve()
    if (output / "COMPLETE.json").exists():
        existing, proof = _cache_manifest(output)
        if bool(existing.get("include_sparse", False)) != include_sparse:
            raise ValueError("Packed cache sparse condition schema differs")
        if proof["input_manifest_sha256"] != digest:
            raise ValueError("Existing local cache belongs to a different dataset")
        return proof
    if output.exists():
        raise FileExistsError("Incomplete local cache; choose a fresh cache directory")
    root = Path(source["data_root"]).resolve()
    allowed_roots = [Path(p).resolve() for p in source.get("allowed_data_roots", [str(root)])]
    cached_rows, verified = {}, set()
    for previous in reuse_roots:
        previous = Path(previous).resolve()
        old, proof = _cache_manifest(previous)
        if not proof.get("all_indexed_payloads_verified") or old["contract"] != source["contract"]:
            raise ValueError("Replay cache lacks compatible complete verification")
        if include_dynamics and not old.get("include_dynamics"):
            raise ValueError("Replay cache lacks executed-action/physical-state fields")
        if old.get("sparse_localization_adaptation") != noise_contract:
            raise ValueError("Replay cache localization adaptation differs")
        if bool(old.get("include_sparse", False)) != include_sparse:
            raise ValueError("Replay cache sparse condition schema differs")
        verified.update(tuple(item) for item in old.get("verified_payloads", []))
        old_root = Path(old["source_data_root"])
        for item in old["rows"]:
            key = (str(old_root / item["file"]), item["sha256"])
            cached_rows[key] = {**item, "array_root": item.get("array_root", str(previous))}
    rows, tasks, families, frames, total_frames, reused = [], [], {}, 0, 0, 0
    verified_all = []
    for raw_original in source["episodes"]:
        original = raw_original
        if noise_contract is not None:
            from holomotion.src.core.representation.sparse_goals import localization_noise_level
            previous_noise = localization_noise_level(original.get("sparse_localization_noise_m", 0.0))
            if previous_noise not in (0.0, noise_contract["half_width_m"]):
                raise ValueError("Cannot replace a different existing localization noise level")
            original = {**original, "sparse_localization_noise_m": noise_contract["half_width_m"],
                        "sparse_localization_original_noise_m": previous_noise}
        path = root / original["file"]
        if ".." in Path(original["file"]).parts or not path.is_relative_to(root) or not any(path.is_relative_to(p) for p in allowed_roots):
            raise ValueError("Episode escaped its immutable data roots")
        key = (str(path), original["sha256"])
        verified_all.append(list(key))
        eligible = original.get("training_eligible", True) and original["length"] >= c.history_steps + c.horizon - 1
        if not eligible:
            if key not in verified:
                tasks.append((original, None))
            else:
                reused += 1
            continue
        if original["split"] not in ("train", "val"):
            raise ValueError("Unknown family split")
        if include_sparse:
            from holomotion.src.core.representation.sparse_goals import SCHEMA
            if original.get("sparse_condition_schema") != SCHEMA:
                raise ValueError("Sparse packing requires freshly collected actual-origin goals")
        family, split = original["origin_motion_family_id"], original["split"]
        if family in families and families[family] != split:
            raise ValueError("A motion family leaked across training and validation")
        families[family] = split
        old = cached_rows.get(key)
        if old is not None:
            for name in ("length", "source_id", "origin_motion_family_id", "split", "dagger_round", "teacher_step", "teacher_sha256", "supervision", "sparse_condition_schema", "sparse_localization_noise_m", "sparse_localization_original_noise_m", "sparse_profile_probabilities"):
                if old.get(name) != original.get(name):
                    raise ValueError("Cached trajectory metadata changed: " + name)
            row = {**original, "offset": old["offset"], "array_root": old["array_root"]}
            reused += 1
        else:
            row = {**original, "offset": frames, "array_root": str(output)}
            frames += int(row["length"])
            tasks.append((original, row))
        rows.append(row)
        total_frames += int(row["length"])
    shapes = field_shapes(c)
    if include_sparse:
        from holomotion.src.core.representation.sparse_goals import sparse_field_shapes
        shapes.update(sparse_field_shapes(c))
    boolean = {"locomotion_eligible", "terminated", "truncated"}
    if include_dynamics:
        shapes.update(qpos=(7 + c.num_actions,), qvel=(6 + c.num_actions,),
                      post_qpos=(7 + c.num_actions,), post_qvel=(6 + c.num_actions,),
                      executed_action=(c.num_actions,), post_state_valid=())
        boolean.add("post_state_valid")
    estimated = frames * sum((1 if name in boolean else 4) * int(np.prod(shape, dtype=int)) for name, shape in shapes.items())
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < estimated + (256 << 20):
        raise OSError("Insufficient local disk for the BC memory-map cache")
    output.mkdir()
    arrays = {name: np.lib.format.open_memmap(output / (name + ".npy"), mode="w+",
              dtype=np.bool_ if name in boolean else np.float32, shape=(frames, *shape))
              for name, shape in shapes.items()}
    def convert(task):
        original, row = task
        path = (root / original["file"]).resolve()
        if not path.is_relative_to(root) or not any(path.is_relative_to(p) for p in allowed_roots):
            raise ValueError("Episode escaped immutable roots through a symlink")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != original["sha256"]:
            raise ValueError("Episode checksum mismatch: " + original["file"])
        if row is None:
            return
        import io
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            adapted = {}
            if noise_contract and not original["sparse_localization_original_noise_m"]:
                # Raw metadata, not the adapted row, determines whether noise is already present.
                adapted = localized_goal_arrays(data, original["sha256"], noise_contract["half_width_m"])
            lo, hi = row["offset"], row["offset"] + row["length"]
            for name, shape in shapes.items():
                value = adapted[name] if name in adapted else data[name]
                if value.shape != (row["length"], *shape):
                    raise ValueError("Unexpected packed field shape: " + name)
                checked = value[data["post_state_valid"].astype(bool)] if name in ("post_qpos", "post_qvel") else value
                if checked.dtype.kind in "fc" and not np.isfinite(checked).all():
                    raise ValueError("Nonfinite packed field: " + name)
                arrays[name][lo:hi] = value
    started = time.monotonic()
    def progress(count, status="running"):
        value = dict(stage="packing_bc_cache", status=status, episodes=count,
                     total_episodes=len(tasks), cached_payloads_reused=reused,
                     eligible_episodes=len(rows), elapsed_seconds=time.monotonic() - started)
        print(json.dumps(value), flush=True)
        if progress_path:
            target = Path(progress_path); temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(value)); temp.replace(target)
    progress(0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(convert, tasks), 1):
            if count % 500 == 0 or count == len(tasks):
                progress(count)
    for value in arrays.values():
        value.flush()
    manifest = dict(schema="joint_sa_fm_memmap_v1", contract=source["contract"],
        input_manifest_sha256=digest, source_probabilities=source["source_probabilities"],
        source_data_root=str(root), frames=total_frames, local_frames=frames, rows=rows,
        include_dynamics=include_dynamics, include_sparse=include_sparse, verified_payloads=verified_all,
        fields={name: dict(shape=list(value.shape), dtype=str(value.dtype), file=name + ".npy")
                for name, value in arrays.items()})
    if noise_contract is not None:
        manifest.update(source_manifest_sha256=source_digest,
                        sparse_localization_adaptation=noise_contract)
    raw = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode()
    (output / "manifest.json").write_bytes(raw)
    proof = dict(status="passed", input_manifest_sha256=digest, episodes=len(rows),
        frames=total_frames, new_frames=frames, data_bytes=estimated, family_count=len(families),
        payloads_sha256_verified=len(tasks), cached_payloads_reused=reused,
        all_indexed_payloads_verified=True, cache_manifest_sha256=hashlib.sha256(raw).hexdigest())
    (output / "COMPLETE.json").write_text(json.dumps(proof, indent=2) + "\n")
    progress(len(tasks), "completed")
    return proof


class WindowIndex:
    def __init__(self, counts, history, stride):
        self.counts = np.asarray(counts, dtype=np.int64)
        self.ends = np.cumsum(self.counts)
        self.history, self.stride = history, stride

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = int(np.searchsorted(self.ends, index, side="right"))
        before = int(self.ends[row - 1]) if row else 0
        return row, self.history - 1 + (index - before) * self.stride


class PackedRolloutWindows(Dataset):
    def __init__(self, root, *, split="train", stride=2, mode_weights=None, seed=0,
                 deterministic_modes=False, time_sparse=False, posterior_uses_full_body=False):
        self.root = Path(root)
        self.root = self.root.resolve()
        manifest, proof = _cache_manifest(self.root)
        self.time_sparse = time_sparse
        self.posterior_uses_full_body = posterior_uses_full_body
        if time_sparse:
            from holomotion.src.core.representation.sparse_goals import sparse_mode_weights
            mode_weights = sparse_mode_weights(mode_weights)
        if time_sparse and not manifest.get("include_sparse"):
            raise ValueError("Sparse training requires a fresh actual-origin goal cache")
        self.fingerprint = manifest["input_manifest_sha256"]
        self.contract = TrajectoryContract(**manifest["contract"]).validate()
        self.mode_weights = mode_weights or {"Pelvis-1": .25, "VR-3": .25, "VR-5": .25, "WholeBody-14": .25}
        if any(key not in MODES or value < 0 for key, value in self.mode_weights.items()) or not any(self.mode_weights.values()) or stride < 1:
            raise ValueError("Invalid mode weights or window stride")
        self.seed, self.deterministic_modes = seed, deterministic_modes
        self.stride = stride
        self.rows = [(Path(row.get("array_root", self.root)), row) for row in manifest["rows"] if row["split"] == split]
        size = self.contract.history_steps + self.contract.horizon - 1
        self.window_counts = np.asarray([max(0, (row["length"] - size) // stride + 1) for _, row in self.rows], dtype=np.int64)
        self.index = WindowIndex(self.window_counts, self.contract.history_steps, stride)
        if not len(self.index):
            raise ValueError("No complete history/future windows for split: " + split)
        self.array_specs = manifest["fields"]
        self.array_specs_by_root = {str(self.root): self.array_specs}
        for array_root, _ in self.rows:
            if str(array_root) not in self.array_specs_by_root:
                chunk, _ = _cache_manifest(array_root)
                if chunk["contract"] != manifest["contract"]:
                    raise ValueError("Replay chunk contract differs")
                self.array_specs_by_root[str(array_root)] = chunk["fields"]
        self._open_arrays()

    def _open_arrays(self):
        self.arrays_by_root = {}
        for root, specs in self.array_specs_by_root.items():
            arrays = {name: np.load(Path(root) / spec["file"], mmap_mode="r", allow_pickle=False)
                      for name, spec in specs.items()}
            for name, value in arrays.items():
                if list(value.shape) != specs[name]["shape"] or str(value.dtype) != specs[name]["dtype"]:
                    raise ValueError("Corrupt packed array: " + name)
            self.arrays_by_root[root] = arrays
        self.arrays = self.arrays_by_root[str(self.root)]

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["arrays"] = None
        state["arrays_by_root"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open_arrays()

    def get_item(self, index, mode=None):
        row, start = self.index[index]
        array_root, meta = self.rows[row]
        lo, hi = meta["offset"], meta["offset"] + meta["length"]
        data = {name: array[lo:hi] for name, array in self.arrays_by_root[str(array_root)].items()}
        rng = np.random.default_rng([self.seed, row, start]) if self.deterministic_modes else None
        return make_window(data, self.contract, meta, row, start, self.mode_weights, mode=mode,
                           rng=rng, time_sparse=self.time_sparse, posterior_uses_full_body=self.posterior_uses_full_body)

    def __getitem__(self, index):
        return self.get_item(index)

    def condition_profiles(self):
        if not self.time_sparse:
            raise ValueError("Condition profiles require sparse data")
        c = self.contract
        return np.concatenate([
            self.arrays_by_root[str(root)]["sparse_profile"][
                metadata["offset"] + c.history_steps - 1:
                metadata["offset"] + metadata["length"] - c.horizon + 1:
                self.stride
            ]
            for root, metadata in self.rows
        ])


class PackedDynamicsTransitions(Dataset):
    """Physical transitions and issued-action history from the same replay cache."""
    def __init__(self, root, *, split="train", action_history_steps=2):
        self.replay = PackedRolloutWindows(root, split=split)
        if not json.loads((Path(root) / "manifest.json").read_text()).get("include_dynamics"):
            raise ValueError("Cache lacks physical transition fields")
        if action_history_steps < 0:
            raise ValueError("Action history must be nonnegative")
        self.history = action_history_steps
        counts = [max(0, row["length"] - action_history_steps) for _, row in self.replay.rows]
        self.index = WindowIndex(counts, action_history_steps + 1, 1)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        row, step = self.index[index]
        root, meta = self.replay.rows[row]
        data = self.replay.arrays_by_root[str(root)]
        offset = meta["offset"] + step
        return dict(qpos=data["qpos"][offset], qvel=data["qvel"][offset],
            next_qpos=data["post_qpos"][offset], next_qvel=data["post_qvel"][offset],
            action=data["executed_action"][offset],
            action_history=data["executed_action"][offset-self.history:offset],
            valid=bool(data["post_state_valid"][offset] and not data["terminated"][offset]
                       and not data["truncated"][offset]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-packed-root", action="append", default=[],
                        help="Reuse verified arrays from a previous stage; keep that cache in place")
    parser.add_argument("--sparse-localization-noise-m", type=float)
    args = parser.parse_args()
    sparse = args.sparse_localization_noise_m is not None
    print(json.dumps(pack_rollouts(args.manifest, args.output, expected_sha256=args.expected_sha256,
        workers=args.workers, reuse_roots=args.reuse_packed_root, include_sparse=sparse, include_dynamics=sparse,
        sparse_localization_noise_m=args.sparse_localization_noise_m)), flush=True)


if __name__ == "__main__":
    main()
