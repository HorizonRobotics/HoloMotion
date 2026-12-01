"""Copy independent benchmark files to private scratch or a fresh output."""
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def copy_files(source, target, names, workers, *, existing=False):
    target.mkdir(parents=True, exist_ok=existing)

    def copy(name):
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(copy, names):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("humantracker", "results", "traces"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.mode == "humantracker":
        inventory = Path(__file__).with_name("humantracker-e93959fe.sha256")
        names = ["test.json"]
        names.extend(row.split("  ", 1)[1] for row in inventory.read_text().splitlines())
        workers = 8
    elif args.mode == "traces":
        manifest = json.loads((args.source / "result.json").read_text())
        names = [entry["path"] for entry in manifest["traces"]]
        workers = 4
    else:
        names = [
            path.relative_to(args.source)
            for path in args.source.rglob("*")
            if path.is_file()
        ]
        workers = 4
    copy_files(args.source, args.target, names, workers)


if __name__ == "__main__":
    main()
