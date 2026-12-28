"""Write complete ordered training reports with one bounded background task."""

import json
from concurrent.futures import ThreadPoolExecutor


def write_files(directory, pretty, line):
    path = directory / "progress.json"
    temp = directory / "progress.json.tmp"
    temp.write_text(pretty)
    temp.replace(path)
    with (directory / "metrics.jsonl").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


class ProgressReport:
    def __init__(self, directory, enabled):
        self.directory = directory
        self.enabled = enabled
        self.executor = None
        self.pending = None

    def flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def write(self, summary):
        self.flush()
        # Freeze all mutable monitoring state on the training thread.
        pretty = json.dumps(summary, indent=2) + "\n"
        line = json.dumps(summary)
        if self.enabled:
            if self.executor is None:
                self.executor = ThreadPoolExecutor(max_workers=1)
            self.pending = self.executor.submit(
                write_files, self.directory, pretty, line
            )
        else:
            write_files(self.directory, pretty, line)

    def close(self):
        try:
            self.flush()
        finally:
            if self.executor is not None:
                self.executor.shutdown()
