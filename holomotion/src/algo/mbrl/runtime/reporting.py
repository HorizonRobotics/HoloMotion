"""Training telemetry only; optional detailed diagnostics have one removable hook."""
import json
import math
from pathlib import Path
import time


def build_metric_row(metadata, values):
    row = dict(values)
    collisions = {key: row.pop(key) for key in metadata if key in row}
    if 'seconds' in collisions:
        key = 'collection_seconds' if metadata.get('stage') == 'real_collection' else 'stage_seconds'
        if key in row:
            collisions[key] = row[key]
        row[key] = collisions.pop('seconds')
    if collisions:
        if 'payload_metadata' in row:
            collisions['payload_metadata'] = row.pop('payload_metadata')
        row['payload_metadata'] = collisions
    row.update(metadata)
    return row


def compact_training_metrics(value):
    """Keep scalar telemetry; body arrays and rich probes belong to diagnostics."""
    if not isinstance(value, dict):
        return value
    output = {}
    for key, item in value.items():
        if key in {'profile', 'physical_diagnostics', 'body_names', 'joint_names',
                   'contact_body_names', 'training_rate_by_body'}:
            continue
        if isinstance(item, dict):
            reduced = compact_training_metrics(item)
            if reduced:
                output[key] = reduced
        elif isinstance(item, (tuple, list)):
            if key in {'checked_horizons', 'cycles', 'actor_updates'} and len(item)<=16 and all(isinstance(x,(bool,int,float,str)) or x is None for x in item):
                output[key] = list(item)
        else:
            output[key] = item
    return output


class RuntimeReporter:
    """Minimal JSONL/progress writer with optional isolated rich diagnostics.

    No model, optimizer, replay or tensor operations live here. Removing the
    detailed stream does not change the training stream or caller state.
    """
    def __init__(self, rank_output, output, rank, *, progress_interval=0., extra_diagnostics=False):
        if type(extra_diagnostics) is not bool:
            raise ValueError('extra_diagnostics_enabled must be boolean')
        if isinstance(progress_interval,bool) or not isinstance(progress_interval,(int,float)) or not math.isfinite(progress_interval) or progress_interval<0:
            raise ValueError('progress_interval_seconds must be finite and nonnegative')
        self.rank_output, self.output, self.rank = Path(rank_output), Path(output), rank
        self.stream = (self.rank_output/'metrics.jsonl').open('a',buffering=1<<20)
        self.details = ((self.rank_output/'diagnostics.jsonl').open('a',buffering=1<<20)
                        if extra_diagnostics else None)
        self.progress_interval = progress_interval
        self.last_progress = -math.inf
        self.last_flush = time.monotonic()
        self.progress_write_seconds = 0.

    @staticmethod
    def write_json(path, value):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        temporary.replace(path)

    def record(self, metadata, values):
        row=build_metric_row(metadata,values)
        self.stream.write(json.dumps(compact_training_metrics(row),ensure_ascii=False,allow_nan=False)+'\n')
        if self.details is not None:
            self.details.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        now=time.monotonic()
        if now-self.last_flush>=10:
            self.flush();self.last_flush=now

    def progress(self, metadata, values, *, force=False):
        now=time.monotonic()
        if not force and now-self.last_progress<self.progress_interval:
            return
        self.last_progress=now
        row=compact_training_metrics(build_metric_row(metadata,values))
        self.flush()
        self.write_json(self.rank_output/'progress.json',row)
        if self.rank==0:
            self.write_json(self.output/'progress.json',row)
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
        self.progress_write_seconds+=time.monotonic()-now

    def diagnostic_file(self, name, value, *, requested=False):
        if self.details is None and not requested:
            return None
        if Path(name).name != name:
            raise ValueError('Diagnostic name must be a filename')
        path=self.rank_output/'diagnostics'/name
        self.write_json(path,value)
        return str(path)

    def flush(self):
        self.stream.flush()
        if self.details is not None:self.details.flush()

    def close(self):
        self.flush();self.stream.close()
        if self.details is not None:self.details.close()
