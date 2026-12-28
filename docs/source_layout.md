# Source layout

Use this page to locate code and choose its owner. All paths below are relative
to `holomotion/`. The compact directory map is also available in
[the source README](../holomotion/src/README.md).

## Main layers

| Directory | Owns |
| --- | --- |
| `src/core/` | Math, kinematics, command/observation contracts and backend-independent tensor rewards |
| `src/data/` | Retargeting utilities, reference sampling, caches and collected replay |
| `src/env/` | IsaacLab/MJLab environments, simulator-bound components and robot assets |
| `src/models/` | Policies, critics, world-model networks and reusable layers |
| `src/algo/` | PPO, BC/DAgger distillation and world-model reinforcement learning |
| `src/training/` | Independent stage commands and complete training orchestration |
| `src/evaluation/` | Evaluation, metrics, replay and reporting |
| `src/deploy/` | Export, checkpoint parity and inference |
| `src/utils/` | Shared configuration, input verification and small infrastructure helpers |

Core and model code do not import algorithms or execution entrypoints.
Data may depend on core; environments may depend on core and data.
Algorithms compose these layers without importing training, evaluation or deployment.
See the source README for the complete dependency rules.

## Shared contracts and model construction

- `core/representation/` owns sparse masks, temporal-goal schemas and observation packing.
- `data/reference/` owns target sampling and augmentation; `data/rollout/` owns collected training data.
- `core/kinematics/` owns differentiable FK and reference-motion derivatives.
- `core/rewards/` contains pure tensor reward functions. Simulator readers stay in `env/`.
- `models/policies/ppo/factory.py` selects PPO actor wrappers.
- `models/checkpoints.py` constructs actors and restores their configured state.
- `models/registry.py` maps configured PPO network names to their owning implementations in `models/layers/` and `models/policies/ppo/`.
- `data/reference/` owns HDF5 reference datasets, window sampling, and clip caching directly (`dataset.py`, `cache.py`, `window_sampling.py`, `factory.py`).

Network definitions use `src/models/`; network configuration uses `config/models/`.
These are different namespaces, not duplicate model implementations.

## Learning algorithms and execution

| Owner | Responsibility |
| --- | --- |
| `algo/ppo/` | PPO learners, rollout storage and optimization |
| `algo/distillation/` | Teacher/student collection and supervised BC/DAgger updates |
| `algo/mbrl/policy/` | Imagined rollouts, Actor updates and Critic fitting |
| `algo/mbrl/world_model/` | Dynamics fitting, normalization and validation |
| `algo/mbrl/motion_tracking/` | Differentiable task, tracking objective and Critic observations |
| `algo/mbrl/collection/` | Native simulation, measured dynamics context and replay |
| `algo/mbrl/runtime/` | Compilation, execution checks and runtime reporting |

The MBRL collector, tracking adapter and replay cooperate by composition.
The measured dynamics context includes only the physical fields configured for that run.
The network definitions remain in `models/`; fitting and rollout logic remain in `algo/`.
Optional runtime checks follow their configuration switches and are not deployment code.

`training/workflow.py` sequences BC, DAgger and RL. The MBRL runner coordinates
collection, dynamics fitting and policy updates within an RL stage.
Shared input checks live in `utils/runtime_inputs.py`; learning metrics live in
`env/learning_metrics.py`; source feedback lives in `data/reference/sampling/feedback.py`.

## Training, evaluation and deployment

| Workflow | Entry | Guide |
| --- | --- | --- |
| v2.0 PPO / IsaacLab | `src/training/train_ppo_isaaclab.py` | [PPO training](train_motion_tracking.md) |
| v2.1 PPO Teacher / MJLab | `src/training/train_ppo_mjlab.py` | [PPO Teacher (Native MJLab)](v2.1/training.md#ppo-teacher-native-mjlab) |
| v2.1 Prior + Flow | `src/training/train_pipeline.py` | [BC, DAgger and RL](v2.1/training.md) |
| v2.0 MuJoCo evaluation | `src/evaluation/eval_mujoco_sim2sim.py` | [Evaluation](evaluate_motion_tracking.md) |
| v2.1 evaluation & inference | `src/evaluation/humantracker/`, `src/deploy/inference/` | [v2.1 Evaluation](v2.1/evaluation.md) |

The shell wrappers under `scripts/` invoke these Python entries.
The public repository runs the stages; a separate platform adapter allocates
resources and submits cluster jobs. Public code does not import the outer adapter.

`deploy/export/` owns ONNX export, nominal action metadata and parity.
PPO receives export services through a callback from its training entry.
Pure observation packing lives in core; live simulator readback stays in env.
`evaluation/humantracker/` adapts the policy to a compatible upstream runner;
it does not replace official scoring.

## Saved configuration and checkpoints

`utils/import_targets.py` resolves moved Python bindings when reading an archived
configuration. It does not rewrite the saved file or change task values.
V2.1 checkpoints use model configuration and state dictionaries; arbitrary
historical full-object pickles are not a supported replacement.
Historical backend environment paths are resolved through `utils/import_targets.py`.

## Tests

From the repository root:

```bash
python -m pytest -q holomotion/tests
python -m pytest -q holomotion/tests/test_entrypoints_and_config.py
python -m pytest -q holomotion/tests/test_evaluation_humantracker.py
```

Public tests are grouped by entry/configuration, models, sparse interfaces,
training, export and evaluation. Shared synthetic inputs live in
`holomotion/tests/conftest.py`. Tests for HoloBoxing and HoloRetarget remain in
their own packages; repository-root `tests/` holds shared repository/asset checks.

Optional simulator tests
require their corresponding SDK and assets; a skip is not a runtime pass.

## Source attribution

Keep `NOTICE`, source headers and the original dependency notices.
`core/math/tensor_math.py` is an Apache-2.0 implementation built on
`quaternion_wxyz`, `quaternion_xyzw`, and BSD-licensed `rotations`. The latter's
original copyright and BSD terms are retained in [LICENSE.pytorch3d](../LICENSE.pytorch3d). See the
[release checks](open_source_release_check.md) for publication-specific review.
