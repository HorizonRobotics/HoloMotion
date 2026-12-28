# Source layout

Start here to locate the implementation. Training and simulation parameters
remain in `holomotion/config/`; this page describes Python code ownership.

| Directory | Responsibility |
| --- | --- |
| `core/` | Math, robot parameter calculations, kinematics, shared input contracts and pure tensor rewards |
| `data/` | Retargeting utilities, reference loading/sampling, and rollout storage/packing |
| `env/` | IsaacLab and MJLab integration, backend-bound observations/rewards/terminations, and robot asset preparation |
| `models/` | Policy, Critic and world-model networks, layers/operators, and model construction/state loading |
| `algo/` | PPO, BC/DAgger distillation, and world-model RL learning procedures |
| `training/` | Independent training commands and BC → DAgger → RL phase orchestration |
| `evaluation/` | Benchmark entrypoints, metrics, replay and reports |
| `deploy/` | Model export, parity verification and inference execution |
| `utils/` | Small shared configuration, input validation, telemetry and model-state utilities |

## Dependency direction

- `core` imports no environment, network, algorithm or execution entry.
- `data` may use `core`; `models` may use `core`.
- `env` may use `core` and `data`.
- `algo` may use `core`, `data`, `env` and `models`.
- `training`, `evaluation` and `deploy` compose the lower layers.
- Shared `utils` do not turn execution entrypoints into library dependencies.

`tests/test_entrypoints_and_config.py` checks the lower-layer import rules. It includes
relative imports and reports the offending file and import line.

## Contracts and backend adapters

`core/representation` owns schemas, masks and packing. Reference target
sampling belongs to `data/reference`; reading live simulator state belongs to
`env`. Pure tensor rewards live in `core/rewards`; functions that read a backend
command manager stay with that backend.

Models hold network structure and model state. Algorithms drive optimization
and normalization updates. The training entry supplies export callbacks to PPO;
the algorithm never imports a deployment entry to save an export.

The immutable source configuration of an earlier checkpoint is not rewritten.
`utils/import_targets.py` resolves its Python source bindings on load. Scalar
task settings, data identities and checkpoint bytes remain unchanged. This is a
configuration reader, not a set of obsolete Python import shims.

## Entry commands

From the public repository root:

```bash
bash holomotion/scripts/training/train_pipeline_v21.sh --help
bash holomotion/scripts/training/train_ppo_isaaclab.sh --help
bash holomotion/scripts/training/train_ppo_mjlab.sh --help
```

The v2.1 command supports independent `bc`, `dagger`, `rl` stages and a complete
`all` workflow. See the [v2.1 training guide](../../docs/v2.1/training.md) for inputs, dependencies and
phase budgets. Cluster submission remains in the separate outer repository.
