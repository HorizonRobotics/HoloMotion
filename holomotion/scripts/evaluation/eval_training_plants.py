"""Replay both training plants concurrently on the selected training clips."""

import argparse
import gc
import hashlib
import json
import multiprocessing
import os
import tarfile
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PLANTS = ("humantracker", "motionchallenge")
DEFAULT_ROBOT = (
    Path(__file__).resolve().parents[3]
    / "assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf"
)


def local_path(uri: str) -> Path:
    """Resolve local paths or map storage URIs beneath a configured mount."""
    scheme, separator, key = uri.partition("://")
    if not separator:
        return Path(uri).expanduser()
    if scheme == "file" and key.startswith("/"):
        return Path(key)
    root = os.environ.get("HOLOMOTION_STORAGE_ROOT")
    if not root or not key or key.startswith("/") or ".." in Path(key).parts:
        raise ValueError(
            "Use a local path or set HOLOMOTION_STORAGE_ROOT for storage URIs "
            "with relative object keys"
        )
    return Path(root).expanduser() / key


def evaluate_plant(payload, robot, mode):
    import torch

    from holomotion.src.algo.supermimic.models import networks
    from holomotion.src.algo.supermimic.models.transformer import (
        SharedTransformerPolicy,
    )
    from holomotion.src.env.reference_tracking.task import (
        load_task,
        standard_evaluation_mdp,
    )

    cfg = json.loads((payload / "legacy.json").read_bytes())
    out = Path(cfg["output"])
    torch.manual_seed(3)
    torch.set_num_threads(8)
    networks.AMP_DTYPE = torch.bfloat16

    def digest(p):
        checksum = hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        return checksum.hexdigest()

    def save(name, data):
        (out / name).write_text(json.dumps(data, allow_nan=False))

    manifest = local_path(cfg["source_uri"]) / "manifest.json"
    assert digest(manifest) == cfg["source_manifest_sha256"]
    raw = json.loads(manifest.read_bytes())
    selected_path = payload / "selected-manifest.json"
    selected = json.loads(selected_path.read_bytes())
    profile = json.loads((payload / "profile.json").read_bytes())
    if digest(selected_path) != profile["selected_manifest_sha256"]:
        raise ValueError("Training manifest digest mismatch")
    indices = None
    if "compact_clip_index" in selected:
        wanted = {Path(row["source_file"]) for row in selected["hdf5_shards"]}
        indices = {
            i
            for i, row in enumerate(raw["hdf5_shards"])
            if manifest.parent / row["file"] in wanted
        }
        if len(indices) != len(wanted):
            raise ValueError("Selected shards differ from source catalog")
    elif selected["sha256"] != cfg["source_manifest_sha256"]:
        raise ValueError("Training source digest mismatch")

    clips = raw["clips"]
    if not clips and (compact := raw.pop("compact_clip_index", None)):
        from holomotion.src.data.reference.h5_manifest import iter_clips

        if indices is not None:
            chosen = {raw["hdf5_shards"][i]["file"] for i in indices}
            parts = [
                part
                for part in compact["parts"]
                if part["output_shard_file"] in chosen
            ]
            compact.update(
                parts=parts,
                clip_count=sum(p["clip_count"] for p in parts),
                frame_count=sum(p["frame_count"] for p in parts),
            )
        clips = dict(
            iter_clips(dict(raw, compact_clip_index=compact), manifest.parent)
        )
    elif indices is not None:
        clips = {
            name: clip
            for name, clip in clips.items()
            if clip["shard"] in indices
        }

    assert (
        len(clips) == cfg["clips"]
        and sum(x["length"] for x in clips.values()) == cfg["frames"]
    )
    raw.pop("motion_keys", None)
    raw.pop("clips", None)
    pin = local_path(cfg["policy_uri"])
    assert digest(pin) == cfg["policy_sha256"]
    bundle = torch.load(pin, map_location="cpu", weights_only=True)
    actor_config = bundle["actor_config"]
    assert actor_config["num_fine_experts"] == cfg["experts"]
    assert actor_config["top_k"] in (2, cfg["experts"])
    short = {k: v["length"] for k, v in clips.items() if v["length"] < 44}
    save(mode + "-ineligible.json", short)
    rows = []
    recovered = set()
    if previous := cfg.get("previous_output"):
        for path in sorted(Path(previous).glob(mode + "-recovery-*.json")):
            try:
                batch = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                continue
            for row in batch:
                name = row["name"]
                if name in recovered or name not in clips or name in short:
                    raise ValueError("Invalid recovered clip identity")
                if row["evaluated_steps"] != clips[name]["length"] - 1:
                    raise ValueError("Incomplete recovered trajectory")
                recovered.add(name)
                rows.append(row)
        save(mode + "-recovery-prior.json", rows)
        print(json.dumps(dict(mode=mode, recovered=len(rows))), flush=True)
    keys = sorted(
        clips.keys() - short.keys() - recovered,
        key=lambda k: (-clips[k]["length"], k),
    )
    chunks = []
    offset = 0
    while offset < len(keys):
        length = clips[keys[offset]]["length"]
        n = min(4096, max(1, 2000000 // length))
        chunks.append(keys[offset : offset + n])
        offset += n

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        raw["root_quaternion_order"] = "xyzw"
        raw["motion_fps"] = 50
        for row in raw["hdf5_shards"]:
            row["file"] = str(manifest.parent / row["file"])
        from holomotion.src.env.reference_tracking.benchmark_plant import (
            BenchmarkPlant,
        )
        from holomotion.src.evaluation.reference_tracking.evaluation import (
            FullClipEvaluator,
        )

        inventory = json.loads(
            (payload / "benchmark_assets_inventory.json").read_bytes()
        )
        archive = local_path(profile["benchmark_assets_uri"])
        assert digest(archive) == inventory["archive_sha256"]
        with tarfile.open(archive) as tar:
            for member in tar:
                assert (
                    member.isfile()
                    and member.name.startswith("plants/")
                    and ".." not in Path(member.name).parts
                )
                tar.extract(member, base)
        plants = base / "plants"
        for row in inventory["files"]:
            assert digest(plants / row["path"]) == row["sha256"]
        layout = json.loads((plants / "c5.json").read_bytes())
        print(
            json.dumps(dict(phase="verified_training_plants", layout=layout)),
            flush=True,
        )
        plant = BenchmarkPlant.from_config(plants / (mode + ".json"))
        save(
            mode + "-plant.json",
            dict(
                name=plant.name,
                profile_sha256=plant.profile_sha256,
                archive_sha256=inventory["archive_sha256"],
                substeps=plant.substeps,
            ),
        )
        rejected = []

        def run(i, keys):
            d = base / mode / str(i)
            d.mkdir(parents=True)
            m = d / "manifest.json"
            m.write_text(
                json.dumps(
                    dict(
                        raw,
                        clips={k: clips[k] for k in keys},
                        motion_keys=keys,
                    )
                )
            )
            model, motion, mdp = load_task(
                robot_urdf=robot,
                manifest=m,
                output=d,
                device="cuda:0",
                profile="paper",
                actor_input="heft_style",
                actor_future_frames=4,
                goal_stride=5,
                actuator_model="implicit_pd",
            )
            assert set(motion.names) == set(keys)
            mdp = standard_evaluation_mdp(mdp)
            policy = (
                SharedTransformerPolicy(
                    mdp.obs_dim,
                    292,
                    hist=8,
                    kv_reuse=True,
                    options=dict(
                        num_fine_experts=cfg["experts"],
                        top_k=actor_config["top_k"],
                    ),
                    input_representation="heft_style",
                )
                .cuda()
                .eval()
            )
            policy.load_state_dict(bundle["pi"], strict=True)
            if "routed_expert_output_scale" in actor_config:
                policy.set_routed_expert_output_scale(
                    actor_config["routed_expert_output_scale"]
                )
            ev = FullClipEvaluator(
                plant,
                motion,
                mdp,
                evaluation_mode="c5_training_plant",
                device="cuda:0",
                history_length=8,
                future_frames=4,
                capture_graph=True,
                continue_after_failure=True,
            )
            try:
                result = ev.evaluate(policy)
            except RuntimeError as ex:
                if str(ex) not in (
                    "MuJoCo Warp status bitmask [8]; rollout stopped for "
                    "diagnosis",
                    "MuJoCo Warp status bitmask [12]; rollout stopped for "
                    "diagnosis",
                ):
                    raise
                print("isolating", str(ex), keys, flush=True)
                return None
            except FloatingPointError as ex:
                if "Invalid physical state" not in str(ex):
                    raise
                return None
            return result["clips"]

        pending = deque((str(i), keys) for i, keys in enumerate(chunks))
        while pending:
            i, keys = pending.popleft()
            try:
                batch = run(i, keys)
            except torch.OutOfMemoryError:
                if len(keys) == 1:
                    raise
                batch = None
            gc.collect()
            torch.cuda.empty_cache()
            if batch is None:
                if len(keys) > 1:
                    mid = len(keys) // 2
                    pending.extend(
                        [(i + "a", keys[:mid]), (i + "b", keys[mid:])]
                    )
                else:
                    rejected.extend(keys)
                    save(mode + "-invalid.json", rejected)
                continue
            assert {x["name"] for x in batch} == set(keys) and all(
                x["evaluated_steps"] == clips[x["name"]]["length"] - 1
                for x in batch
            )
            save(mode + "-recovery-" + i + ".json", batch)
            rows.extend(batch)
            print(
                json.dumps(
                    dict(mode=mode, completed=len(rows), invalid=len(rejected))
                ),
                flush=True,
            )
        assert (
            len(rows) + len(rejected) == len(clips) - len(short)
            and {r["name"] for r in rows} | set(rejected)
            == clips.keys() - short.keys()
        )
        return dict(
            success=sum(not r["failed"] for r in rows),
            scored=len(rows),
            invalid=len(rejected),
            source_count=len(clips),
            mean_full_body_mm=sum(
                r["mean_global_tracked_body_error_mm"] for r in rows
            )
            / len(rows)
            if rows
            else None,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set HOLOMOTION_STORAGE_ROOT to map storage URIs to a local mount. Local paths need no mapping.",
    )
    parser.add_argument(
        "--payload",
        required=True,
        type=Path,
        help="Directory containing the pinned job inputs.",
    )
    parser.add_argument("--robot-urdf", type=Path, default=DEFAULT_ROBOT)
    args = parser.parse_args(argv)
    payload = args.payload.resolve()
    output = Path(json.loads((payload / "legacy.json").read_bytes())["output"])
    output.mkdir(parents=True, exist_ok=True)
    result = output / "scores.json"
    if result.exists():
        raise FileExistsError(result)
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            mode: pool.submit(evaluate_plant, payload, args.robot_urdf, mode)
            for mode in PLANTS
        }
        scores = {mode: future.result() for mode, future in futures.items()}
    temporary = output / "scores.tmp"
    temporary.write_text(json.dumps(scores, allow_nan=False))
    temporary.replace(result)


if __name__ == "__main__":
    main()
