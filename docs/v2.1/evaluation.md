# HoloMotion v2.1 Evaluation & Inference Guide

This guide covers **HoloMotion v2.1 (Prior6 + Flow)** evaluation and ONNX
inference. It is separate from the [v2.0 PPO evaluation guide](../evaluate_motion_tracking.md);
v2.0 PPO ONNX bundles and v2.1 Flow checkpoints are not interchangeable.

See [v2.1 pretrained models](models.md) for Hugging Face availability, file formats and local setup.

## 1. Evaluation Protocol (HumanTracker)

HoloMotion v2.1 evaluation adapters live in
`holomotion/src/evaluation/humantracker/` and connect v2.1 policies to a
compatible upstream [HumanTracker](https://huggingface.co/datasets/GalaxyGeneralRobotics/HumanTracker)
evaluation runner without modifying official scoring.

Supported protocol invariants (`holomotion.src.evaluation.humantracker.protocol.validate_protocol`):

| Field | Required setting |
| --- | --- |
| `evaluation_protocol` | `humantracker_whole_body` |
| `physics_profile` | `humantracker` |
| `physics_initialization` | `zero_velocity` (`source_warmup_steps: 0`) |
| `termination_metric` | `whole_body` (`complete_rollout_after_first_violation: true`) |
| `control_hz` / `physics_hz` | `50` / `200` |
| `collection_action_noise_std` | `0.0` (clean evaluation) |
| Supported spatial modes | `VR-3`, `VR-5`, `WholeBody-14` |

### Adapter Components

- `holomotion.src.evaluation.humantracker.adapters.NativeAtomicObserver`: builds canonical proprioceptive history and sparse future link commands in the policy frame.
- `holomotion.src.evaluation.humantracker.adapters.PolicyBridge`: pure policy/history/PD bridge (physics advancement stays owned by the official HumanTracker runner).
- `holomotion.src.evaluation.humantracker.metrics.capture_official_metric`: observes the official runner state list and verifies agreement with unmodified `whole_body` termination scoring.

### Offline Interface Verification

Verify the public HumanTracker protocol, observation packing, and policy bridge
on CPU without requiring private datasets or a simulator:

```bash
python -m pytest -q holomotion/tests/test_evaluation_humantracker.py
```

## 2. Exported Prior6 Flow5 ONNX Inference Interface

Exported v2.1 Prior-only Flow5 ONNX graphs embed history/target normalizers and
all 5 Euler flow steps inside the graph.

### Graph Inputs & Outputs

| Tensor | Dtype & Shape | Description |
| --- | --- | --- |
| `history` | `float32 [1, 10, 93]` | 10-frame proprioceptive history (oldest to newest): projected gravity (3), root angular velocity (3), joint positions (29), joint velocities (29), last action (29). |
| `commands` | `float32 [1, 5, 143]` | 5 temporal target slots: 142-D sparse prior goal features + 1 trailing zero-padded compatibility channel. |
| `noise` | `float32 [1, 5, 228]` | Caller-supplied initial Flow noise (typically standard normal). |
| `actions` | `float32 [1, 29]` | First-step normalized PD joint-position targets (before action clamp, PD scaling/offset, and joint-order mapping). |

### Sparse Command Slot Layout (`commands[..., 0:143]`)

| Slice | Field |
| --- | --- |
| `0:126` | 14 body-link target poses in the measured pelvis frame: 3-D position + 6-D rotation (X and Z rotation-matrix columns) per link. |
| `126:140` | 14-link binary visibility mask (masked links must have zeroed poses). |
| `140` | Target frame offset relative to current step (in frames). |
| `141` | Temporal slot validity flag (invalid slots must have zeroed poses and masks). |
| `142` | Zero-padded ONNX compatibility channel. |

Use the checkpoint's declared `link_names` and `joint_names` order. Changing the
spatial mode (e.g., `WholeBody-14`, `VR-5`, `VR-3`, `Pelvis-1`) toggles only the
visibility mask (`126:140`); tensor shapes remain fixed.

For a local RL checkpoint, [export and verify Flow5](models.md#export-flow5)
first. Read `onnx_sha256` from the generated `manifest.json`.

### Python Runtime Wrapper

After [local model setup](models.md#local-setup--本地配置), run this offline
smoke test from the repository root with NumPy and `onnxruntime`. It checks
the official single-file model and output shape using synthetic inputs.

```bash
python - <<'PYTHON'
import numpy as np
from holomotion.src.deploy.inference.flow_onnx import Flow5NumpyPolicy

onnx_path = "holodeploy/models/holomotion_v21/flow5.onnx"
onnx_sha256 = "ada7c569abf8705d85e0fd02d550ba1ab4be36cfac7154cae5215a07739b0cc1"
policy = Flow5NumpyPolicy.from_path(
    onnx_path, expected_sha256=onnx_sha256, provider="CPUExecutionProvider"
)
inputs = {name: np.zeros(shape, dtype=np.float32) for name, shape in policy.INPUTS.items()}
print(policy(**inputs).shape)  # (1, 29)
PYTHON
```

For FP32 CUDA inference, follow the [GPU setup](environment.md#python-onnx-inference)
and set `NVIDIA_TF32_OVERRIDE=0` before launching Python. CUDA remains the default.
With the same path and SHA-256 and your own history, goals and noise, use

```python
import numpy as np

from holomotion.src.deploy.inference.flow_onnx import Flow5NumpyPolicy

policy = Flow5NumpyPolicy.from_path(onnx_path, expected_sha256=onnx_sha256)
# prior_goals has shape [1, 5, 142] (see core/representation/sparse_goals.py)
commands = np.pad(prior_goals, ((0, 0), (0, 0), (0, 1)))
actions = policy(history, commands, noise)
```

For recorded-pose video rendering without loading policy weights, see
`holomotion/src/evaluation/rendering/recorded.py`.
