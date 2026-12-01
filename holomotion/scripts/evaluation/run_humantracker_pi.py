"""Register SuperMimic in the parent and each spawned HumanTracker worker."""

import json
import os
from pathlib import Path

from humantracker.eval import backends

backends.BACKEND_MODULES["supermimic-h8"] = (
    "holomotion.scripts.evaluation.humantracker_pi_backend"
)
backends.BACKEND_MODULES["supermimic-compact"] = backends.BACKEND_MODULES[
    "supermimic-h8"
]
backends.BACKEND_NAMES = tuple(backends.BACKEND_MODULES)


def use_longest_first(entry):
    make_tasks = entry.make_tasks
    print_summaries = entry.print_summaries

    def ordered_tasks(args, files, categories):
        tasks = make_tasks(args, files, categories)
        rows = json.loads(Path(args.test_json).read_text())
        if len(rows) != len(files) or any("frames" not in row for row in rows):
            return tasks
        return sorted(tasks, key=lambda task: -rows[task[0]]["frames"])

    def ordered_summary(backend, metrics):
        # The upstream writer receives this same list after printing.
        metrics.sort(key=lambda row: row["traj_id"])
        return print_summaries(backend, metrics)

    entry.make_tasks = ordered_tasks
    entry.print_summaries = ordered_summary


if __name__ == "__main__":
    from humantracker.eval import eval_parallel_tracker

    if os.environ.get("HOLOMOTION_EVAL_HT_LONGEST_FIRST") == "1":
        use_longest_first(eval_parallel_tracker)
    eval_parallel_tracker.main()
