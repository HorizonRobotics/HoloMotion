# Internal verification

These maintainer checks cover upstream/reference alignment, GPU/compiler
execution, CUDA Graphs and ONNX I/O diagnostics. They are separate from the
default public suite and excluded from installed runtime packages.

Run a selected check from the repository root, with its required dependencies:

```bash
python -m pytest -q holomotion/internal_tests/test_mbrl_execution_selection.py
```

GPU-specific checks require CUDA; simulator checks require the matching SDK.
Official HumanTracker comparisons also require a compatible upstream checkout
or `HUMANTRACKER_SOURCE`. Selecting a check does not install those dependencies.

The `_fixture.py` files contain only shared synthetic setup helpers.
They do not contain hidden test cases or launch training jobs.
Public interface checks remain under `holomotion/tests/`.
