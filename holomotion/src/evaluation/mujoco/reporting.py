# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.



import csv
from pathlib import Path
import re
import shutil

from loguru import logger

ONNX_IO_DUMP_DIRNAME = "onnx_io_npy"

def _checkpoint_tag_from_path(ckpt_path: Path) -> str:
    match = re.search(r"model_(\d+)", ckpt_path.name)
    if match:
        return f"model_{match.group(1)}"
    return ckpt_path.stem


def _build_eval_output_dir(ckpt_path: Path, dataset_name: str) -> Path:
    ckpt_tag = _checkpoint_tag_from_path(ckpt_path)
    dir_name = f"mujoco_eval_output_{ckpt_tag}_{dataset_name}"
    return ckpt_path.parent.parent / dir_name


def _build_onnx_io_dump_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / ONNX_IO_DUMP_DIRNAME


def _build_onnx_io_dump_path(
    output_dir: str | Path, source_file: str | Path
) -> Path:
    source_stem = Path(source_file).stem
    return _build_onnx_io_dump_dir(output_dir) / f"{source_stem}_onnx_io.npy"


def _build_onnx_io_dump_readme_text() -> str:
    return """# ONNX I/O Dump Guide

This directory stores ONNX input/output tensors dumped during MuJoCo sim2sim evaluation.

## Layout

- Each motion clip produces one `.npy` file named `<clip_name>_onnx_io.npy`.
- Each `.npy` file corresponds to one source motion `.npz` clip.
- Currently supported only in default `holomotion` / `MujocoEvaluator` batch mode (`motion_npz_dir`).

## Loading

Each `.npy` stores a pickled Python `dict`; load with `allow_pickle=True`:

```python
import numpy as np

npy_path = "onnx_io_npy/example_clip_onnx_io.npy"
payload = np.load(npy_path, allow_pickle=True).item()

print(payload.keys())
print(payload["input_names"])
print(payload["output_names"])
print(payload["inputs"]["obs"].shape)
print(payload["outputs"]["action"].shape)
```

## Fields

- `input_names`: List of ONNX input tensor names.
- `output_names`: List of ONNX output tensor names.
- `inputs`: Dict keyed by input name, stacked with frame index along axis 0.
- `outputs`: Dict keyed by output name, stacked with frame index along axis 0.
- `source_npz`: Source motion clip filename.
- `onnx_model`: Path to the ONNX model used for the rollout.

## Notes

A single `.npy` file stores one top-level object, so a pickled dict is used to bundle names and stacked arrays.
If no valid ONNX I/O was recorded, `inputs` and `outputs` may be empty dicts; check key existence before reading.
"""


def write_onnx_io_dump_readme(output_dir: str | Path) -> Path:
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    readme_path = output_dir_path / "README.md"
    readme_path.write_text(_build_onnx_io_dump_readme_text(), encoding="utf-8")
    return readme_path


def _infer_step_from_ckpt_name(ckpt_name: str):
    match = re.search(r"model_(\d+)", ckpt_name)
    if match:
        return int(match.group(1))
    fallback = re.search(r"(\d+)", ckpt_name)
    if fallback:
        return int(fallback.group(1))
    return None


def _read_total_macro_row(tsv_path: Path):
    if not tsv_path.is_file():
        return None
    with open(tsv_path, "r", encoding="utf-8", newline="") as tsv_file:
        reader = csv.DictReader(tsv_file, delimiter="\t")
        for row in reader:
            dataset_value = str(row.get("Dataset", "")).strip().lower()
            if "total" in dataset_value and "macro" in dataset_value:
                return row
    return None


def _write_total_macro_summary_table(
    eval_targets, job_log_dir: Path | None = None
):
    rows_by_parent = {}
    for target in eval_targets:
        output_dir_path = Path(target["output_dir"])
        ckpt_path = target["ckpt_path"]
        tsv_path = output_dir_path / "sub_dataset_macro_mean_metrics.tsv"
        total_row = _read_total_macro_row(tsv_path)
        if total_row is None:
            logger.warning(
                "Skipping aggregated total metrics entry because "
                f"Total (Macro) row is unavailable: {tsv_path}"
            )
            continue
        parent_dir = output_dir_path.parent
        if parent_dir not in rows_by_parent:
            rows_by_parent[parent_dir] = []
        rows_by_parent[parent_dir].append(
            {
                "step": _infer_step_from_ckpt_name(ckpt_path.stem),
                "total_row": total_row,
                "ckpt_name": ckpt_path.stem,
            }
        )

    for parent_dir, entries in rows_by_parent.items():
        if len(entries) == 0:
            continue
        entries.sort(
            key=lambda item: (
                item["step"] is None,
                item["step"] if item["step"] is not None else 0,
                item["ckpt_name"],
            )
        )
        metric_columns = list(entries[0]["total_row"].keys())
        available_steps = [
            entry["step"] for entry in entries if entry["step"] is not None
        ]
        if len(available_steps) > 0:
            step_range = f"{min(available_steps)}-{max(available_steps)}"
        else:
            step_range = "na-na"
        output_name = f"mujoco_model-{step_range}_total_metrics.tsv"
        output_path = parent_dir / output_name
        generated_artifacts = [output_path]
        with open(output_path, "w", encoding="utf-8", newline="") as out_file:
            writer = csv.writer(out_file, delimiter="\t", lineterminator="\n")
            writer.writerow(["step"] + metric_columns)
            for entry in entries:
                step_value = (
                    str(entry["step"]) if entry["step"] is not None else ""
                )
                writer.writerow(
                    [step_value]
                    + [
                        entry["total_row"].get(col, "")
                        for col in metric_columns
                    ]
                )
        logger.info(f"Saved aggregated total metrics table at: {output_path}")

        plot_metric_columns = [
            col for col in metric_columns if col != "Dataset"
        ]
        if len(plot_metric_columns) > 0:
            import matplotlib.pyplot as plt

            ncols = 4
            nrows = (len(plot_metric_columns) + ncols - 1) // ncols
            fig, axes = plt.subplots(
                nrows=nrows,
                ncols=ncols,
                figsize=(4.0 * ncols, 2.8 * nrows),
                squeeze=False,
            )

            for idx, metric_name in enumerate(plot_metric_columns):
                ax = axes[idx // ncols][idx % ncols]
                trend_pairs = []
                for entry in entries:
                    step_value = entry["step"]
                    if step_value is None:
                        continue
                    raw_metric = entry["total_row"].get(metric_name, "")
                    if str(raw_metric).strip() == "":
                        continue
                    trend_pairs.append((step_value, float(raw_metric)))

                if len(trend_pairs) == 0:
                    ax.text(
                        0.5,
                        0.5,
                        "No valid data",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                    )
                    ax.set_title(metric_name)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
                    continue

                trend_pairs.sort(key=lambda pair: pair[0])
                plot_steps = [pair[0] for pair in trend_pairs]
                plot_values = [pair[1] for pair in trend_pairs]
                ax.plot(plot_steps, plot_values, marker="o", linewidth=1.2)
                ax.set_title(metric_name)
                ax.set_xlabel("step")
                ax.grid(True, alpha=0.3)

            total_axes = nrows * ncols
            for idx in range(len(plot_metric_columns), total_axes):
                axes[idx // ncols][idx % ncols].axis("off")

            fig.tight_layout()
            plot_path = output_path.with_name(
                f"{output_path.stem}_all_metric_trends.pdf"
            )
            fig.savefig(plot_path, format="pdf")
            plt.close(fig)
            generated_artifacts.append(plot_path)
            logger.info(f"Saved combined metric trend plot at: {plot_path}")

        if job_log_dir is not None:
            for artifact_path in generated_artifacts:
                job_log_path = job_log_dir / artifact_path.name
                shutil.copy2(artifact_path, job_log_path)
                logger.info(f"Exported artifact to job log dir: {job_log_path}")
