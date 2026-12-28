"""Index completed MJLab Teacher/DAgger replay for local BC/SFT packing."""

import argparse
import hashlib
import io
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.data.rollout.reference_selection import dataset_source_probabilities


def _json_object(raw, location):
    try:
        value = json.loads(raw)
    except ValueError as error:
        raise ValueError(f"Invalid JSON: {location}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {location}")
    return value


def _read_catalog(directory, rank, world_size):
    receipt = directory / "COMPLETE.json"
    if (directory / "FAILED.json").exists() or not receipt.is_file():
        raise ValueError(f"Missing or failed rank completion: {directory}")
    proof = _json_object(receipt.read_bytes(), receipt)
    if proof.get("status") != "completed":
        raise ValueError(f"Rank completion status is not completed: {receipt}")
    if any(
        type(proof.get(key)) is not int or proof[key] != expected
        for key, expected in (("rank", rank), ("world_size", world_size))
    ):
        raise ValueError(
            f"Incomplete or inconsistent rank topology: {receipt}"
        )

    path = directory / "episode_catalog.jsonl"
    if proof.get("metadata_index") != path.name:
        raise ValueError(f"Unexpected catalog name in {receipt}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if proof.get("metadata_index_sha256") != digest:
        raise ValueError(f"Catalog SHA-256 mismatch: {path}")

    lines = io.BytesIO(raw)
    header = _json_object(lines.readline(), f"{path}:1")
    if header.get("schema") != "joint_sa_episode_catalog_v1":
        raise ValueError(f"Unknown episode catalog schema: {path}")
    try:
        contract = TrajectoryContract(**header["contract"]).validate()
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid trajectory contract: {path}: {error}"
        ) from error
    rows = [
        _json_object(line, f"{path}:{index}")
        for index, line in enumerate(lines, start=2)
    ]
    count = proof.get("metadata_episodes")
    if type(count) is not int or count != len(rows):
        raise ValueError(f"Catalog episode count disagrees with {receipt}")
    return contract, digest, rows


def _episode_path(row, directory, split, round_number):
    name = row.get("file")

    def invalid(field):
        return ValueError(f"Invalid episode {field}: {directory} ({name!r})")

    if (
        not isinstance(name, str)
        or Path(name).name != name
        or not name.endswith(".npz")
    ):
        raise invalid("file")
    if row.get("split") != split:
        raise invalid("split")
    if (
        type(row.get("dagger_round")) is not int
        or row["dagger_round"] != round_number
    ):
        raise invalid("dagger_round")
    stage = "dagger_teacher_takeover" if round_number else "teacher_bc"
    if row.get("stage") != stage:
        raise invalid("stage")
    if type(row.get("length")) is not int or row["length"] < 1:
        raise invalid("length")
    if type(row.get("training_eligible", True)) is not bool:
        raise invalid("training_eligible")
    if not isinstance(row.get("sha256"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", row["sha256"]
    ):
        raise invalid("sha256")
    for key in ("source_id", "origin_motion_family_id"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise invalid(key)

    # Catalog paths are basenames under rank_NNNN/episodes, not cwd-relative.
    base = directory / "episodes"
    path = (base / name).resolve()
    if path.parent != base or not path.is_file():
        raise invalid("payload path (missing or outside rank episodes)")
    return path


def build_episode_index(teacher_replay, dagger_replays=(), *, recipe=None):
    """Verify rank metadata; defer NPZ checksum verification to the packer."""
    priors_by_split = {}
    teacher_hash = teacher_step = student_horizon = None
    if recipe is not None:
        dataset = recipe.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError(
                "Missing dataset mapping in the collection recipe"
            )
        priors_by_split = {
            split: dataset_source_probabilities(dataset, split=split)
            for split in ("train", "val")
        }
        teacher = recipe.get("teacher", {})
        teacher_step = teacher.get("iteration")
        teacher_hash = teacher.get("expected_actor_sha256")
        student_horizon = recipe.get("student", {}).get("horizon")
    roots = [
        Path(path).expanduser().resolve(strict=True)
        for path in (teacher_replay, *dagger_replays)
    ]
    if len(set(roots)) != len(roots):
        raise ValueError("Replay roots must be distinct")
    data_root = Path(os.path.commonpath(roots))
    contract = None
    catalogs, episodes = [], []
    families, payloads, train_sources = {}, set(), set()
    for round_number, root in enumerate(roots):
        for split in ("train", "val") if round_number == 0 else ("train",):
            split_dir = root / split
            ranks = set(split_dir.glob("rank_*"))
            if not ranks:
                raise ValueError(
                    f"Missing replay rank directories: {split_dir}"
                )
            eligible = False
            for rank in range(len(ranks)):
                directory = split_dir / f"rank_{rank:04d}"
                if directory not in ranks or directory.resolve() != directory:
                    raise ValueError(
                        f"Missing or aliased replay rank: {directory}"
                    )
                current, digest, rows = _read_catalog(
                    directory, rank, len(ranks)
                )
                if (
                    student_horizon is not None
                    and current.horizon != student_horizon
                ):
                    raise ValueError(
                        f"Replay horizon differs from the collection recipe: {directory}"
                    )
                if contract is None:
                    contract = current
                elif contract.fingerprint != current.fingerprint:
                    raise ValueError(
                        f"Trajectory contract differs: {directory}"
                    )
                catalogs.append(
                    dict(
                        directory=directory.relative_to(data_root).as_posix(),
                        split=split,
                        rank=rank,
                        world_size=len(ranks),
                        dagger_round=round_number,
                        metadata_index_sha256=digest,
                        metadata_episodes=len(rows),
                    )
                )
                minimum = current.history_steps + current.horizon - 1
                for row in rows:
                    path = _episode_path(row, directory, split, round_number)
                    if (
                        priors_by_split
                        and row["source_id"] not in priors_by_split[split]
                    ):
                        raise ValueError(
                            f"Unexpected replay source in {split}: {row['source_id']!r}"
                        )
                    if (
                        teacher_step is not None
                        and row.get("teacher_step") != teacher_step
                    ):
                        raise ValueError(
                            f"Replay teacher step differs from the collection recipe: {path}"
                        )
                    actor_hash = row.get("teacher_sha256")
                    if teacher_hash is not None and actor_hash != teacher_hash:
                        raise ValueError(
                            f"Replay teacher weights differ: {path}"
                        )
                    teacher_hash = actor_hash
                    if path in payloads:
                        raise ValueError(f"Duplicate episode payload: {path}")
                    payloads.add(path)
                    family = row["origin_motion_family_id"]
                    if families.setdefault(family, split) != split:
                        raise ValueError(
                            f"Motion family appears in both splits: {family!r}"
                        )
                    if (
                        row.get("training_eligible", True)
                        and row["length"] >= minimum
                    ):
                        eligible = True
                        if split == "train":
                            train_sources.add(row["source_id"])
                    row["file"] = path.relative_to(data_root).as_posix()
                    episodes.append(row)
            if not eligible:
                raise ValueError(f"No eligible replay windows: {split_dir}")

    if not priors_by_split:
        priors = {
            name: 1.0 / len(train_sources) for name in sorted(train_sources)
        }
    else:
        priors = priors_by_split["train"]
        if set(priors) != train_sources:
            raise ValueError(
                "Eligible training sources differ from the collection recipe: "
                f"missing={sorted(set(priors) - train_sources)}, "
                f"unexpected={sorted(train_sources - set(priors))}"
            )
    return dict(
        schema="joint_sa_fm_episode_index_v1",
        contract=asdict(contract),
        data_root=str(data_root),
        allowed_data_roots=[str(root) for root in roots],
        payload_validation="during_packing",
        source_probabilities=priors,
        catalogs=catalogs,
        episodes=episodes,
    )


def _write_index(output, index):
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with NamedTemporaryFile(
        dir=output.parent, mode="w+", encoding="utf-8"
    ) as temp:
        # Serialize in bounded chunks (rather than buffering the whole index).
        json.dump(
            index, temp, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        temp.write("\n")
        temp.seek(0)
        for chunk in iter(lambda: temp.buffer.read(1 << 20), b""):
            digest.update(chunk)
        # Publish only a complete index and never replace an existing one.
        os.link(temp.name, output)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-replay",
        type=Path,
        required=True,
        help="Collector --output root containing train and val.",
    )
    parser.add_argument(
        "--dagger-replay",
        type=Path,
        action="append",
        default=[],
        help="Train-only --output root; repeat in order from round 1.",
    )
    parser.add_argument(
        "--recipe",
        type=Path,
        help=(
            "Collection recipe for source priors and replay identity checks; "
            "otherwise use uniform weights over eligible training sources."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh output index JSON path.",
    )
    args = parser.parse_args()
    try:
        recipe = None
        if args.recipe is not None:
            recipe = _json_object(args.recipe.read_bytes(), args.recipe)
        index = build_episode_index(
            args.teacher_replay, args.dagger_replay, recipe=recipe
        )
        digest = _write_index(args.output, index)
    except (OSError, ValueError) as error:
        parser.exit(1, f"episode_index: {error}\n")
    print(
        json.dumps(
            dict(
                output=str(args.output),
                sha256=digest,
                episodes=len(index["episodes"]),
                catalogs=len(index["catalogs"]),
            )
        )
    )


if __name__ == "__main__":
    main()
