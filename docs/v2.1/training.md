# HoloMotion v2.1 Training Guide

HoloMotion v2.1 is a whole-body motion-tracking policy for Unitree G1 that maps
sparse body-point commands to whole-body joint targets. The default **Prior6**
model pairs a six-layer sparse prior encoder with a 5-step MoE Flow policy.

See [v2.1 pretrained models](models.md) for Hugging Face availability, file formats and local setup.

The v2.1.0 release includes the teacher actor and its MJLab configuration.
Stages that require a critic still need a compatible critic checkpoint.
`flow5.pt` contains compact policy weights. Resuming a training run requires
the corresponding training state.

## Pipeline Overview

**PPO Teacher → Behavior Cloning (BC) → DAgger (4 rounds) → World-Model RL (base + fine-tune)**

| Stage | Default parent | Default updates | Key differences |
| --- | --- | --- | --- |
| PPO Teacher | — | Native MJLab recipe | Trained separately via `train_ppo_mjlab` |
| BC | Configured student | 40,000 | Teacher replay collection + supervised fitting |
| DAgger (rounds 1–4) | Preceding round (`40k` then `10k`) | 10,000 / round | Student prefix + Teacher takeover replay |
| RL base | DAgger-4 (`model_10000.pt`) | 50,000 | 3/5/14-pt modes, periodic push randomization |
| RL fine-tune | RL base (`model_050000.pt`) | 50,000 | Adds `Pelvis-1` mode, stronger localization noise, and reset perturbation |

### Prerequisites

1. Set up and activate the [v2.1 MJLab environment](environment.md).
2. Prepare [G1 motion data and train/validation manifests](data.md).
3. Prepare a trained **PPO Teacher** and compatible **PPO Critic** checkpoint (or train one following [PPO Teacher (Native MJLab)](#ppo-teacher-native-mjlab) below).

All commands below run from the **HoloMotion repository root** on a single GPU node.
You can invoke `python -m holomotion.src.training.train_pipeline` or
`bash holomotion/scripts/training/train_pipeline_v21.sh` interchangeably
(set `PYTHON` if using the shell wrapper).

## 1. Prepare Configuration

Copy the public configuration tree to a writable directory so relative `$include`
paths stay intact:

```bash
PY=python
CONFIG_DIR=/absolute/path/to/my-v21-config
RUN_ROOT=/absolute/path/to/my-v21-runs
GPUS=8

mkdir -p "$CONFIG_DIR"
cp -R holomotion/config/. "$CONFIG_DIR/"
WORKFLOW="$CONFIG_DIR/training/motion_tracking/v21_flow.yaml"
```

Fill in your local dataset manifests and prerequisite checkpoints in these four
files under `$CONFIG_DIR` (absolute paths recommended):

| File (relative to `$CONFIG_DIR`) | Required local fields |
| --- | --- |
| `training/motion_tracking/dataset.yaml` | `train_manifest`, `val_manifest`, and your manifest `source_id` / weights (replace `baseline_amass`). |
| `training/motion_tracking/flow_distillation/recipe.yaml` | `teacher.saved_config` and `teacher.actor_directory`. |
| `training/motion_tracking/mbrl/recipe.yaml` | Optional: uses `environment.config_name: training/motion_tracking/mbrl/task` by default (world-frame 14-point task preset); replace with `environment.saved_config` to pin a resolved snapshot. No Teacher file is required. |
| `training/motion_tracking/mbrl/run.yaml` | `critic_source_checkpoint` (compatible native PPO Critic). |

For hyperparameter, architecture, or randomization tuning, see
[Configuration layout](../../holomotion/config/README.md).

## 2. Run the Complete Pipeline

Run BC, four DAgger rounds, RL base training, and RL fine-tuning end-to-end:

```bash
"$PY" -m holomotion.src.training.train_pipeline all \
  --workflow "$WORKFLOW" --output "$RUN_ROOT/full-run" --gpus "$GPUS"
```

Each stage automatically consumes the checkpoint and replay produced by the
preceding stage and stops the chain if any stage fails. `all` does not train a
new PPO Teacher.

## 3. Run Individual Stages

Each stage can also be launched independently with explicit parent checkpoints
and replay paths. Every `--output` directory must be new.

### PPO Teacher (Native MJLab)

The native MJLab PPO entry (`holomotion/src/training/train_ppo_mjlab.py`) trains
the prerequisite whole-body Teacher and Critic inside the [v2.1 MJLab environment](environment.md).
Launch one external `torchrun` per node via `holomotion/scripts/training/train_ppo_mjlab.sh`
(the launcher validates that `WORLD_SIZE` and `LOCAL_WORLD_SIZE` match `mjlab.total_gpus`
and `mjlab.gpus_per_worker`):

```bash
GPUS=8 bash holomotion/scripts/training/train_ppo_mjlab.sh \
  --config-name=training/motion_tracking/ppo/mjlab_teacher \
  mjlab.total_gpus=8 mjlab.gpus_per_worker=8 \
  experiment_name=my_mjlab_teacher base_dir=logs \
  'train_hdf5_roots=[data/train]' 'val_hdf5_roots=[data/val]' \
  'robot.motion.source_sampling.probabilities={my_source:1.0}'
```

- **Presets**: `training/motion_tracking/ppo/mjlab_teacher.yaml` selects the 14-point native Teacher recipe (`link_with_future_mask`, `motion_tracking_link_cross_attention`, `mjlab_wrist_load`); `training/motion_tracking/ppo/mjlab.yaml` keeps the sparse-control defaults.
- **Coordinate frame & sampling**: choose `env/rewards/motion_tracking/body_position=root_relative` or `world`; `data/sampling/motion_tracking/strategies.yaml` owns the sampling switches and adaptation parameters, while reward fragments keep their original merge order.
- **Diagnostics**: `mjlab.diagnostic_profile` defaults to `production` (retains finite-value and native-capacity checks without per-step snapshots). Set `mjlab.diagnostic_profile=debug` for detailed failure snapshots, and toggle per-rank iteration audits independently with `mjlab.iteration_audit.enabled=true mjlab.iteration_audit.interval=10`.
- **Config layout**: native presets compose the shared Hydra groups (`algo/`, `robot/`, `env/`, `models/`, `data/sampling/motion_tracking/`, `training/motion_tracking/`); keep private dataset paths outside the repository and archive the resolved config with each run. See [Configuration layout](../../holomotion/config/README.md) for group ownership.

### BC

```bash
"$PY" -m holomotion.src.training.train_pipeline bc \
  --workflow "$WORKFLOW" --output "$RUN_ROOT/bc" --gpus "$GPUS"
```

- Reuse existing Teacher replay: `--teacher-replay /path/to/teacher-replay`
- Fit directly from verified packed data: `--packed-root /path/to/packed-data`
- Default outputs: `teacher-replay/` (when collected) and `fit/model_40000.pt`

### DAgger (Rounds 1–4)

```bash
# Round 1: initialize from BC.
"$PY" -m holomotion.src.training.train_pipeline dagger \
  --workflow "$WORKFLOW" --output "$RUN_ROOT/dagger1" --gpus "$GPUS" \
  --round 1 \
  --parent-checkpoint "$RUN_ROOT/bc/fit/model_40000.pt" --parent-step 40000 \
  --teacher-replay "$RUN_ROOT/bc/teacher-replay"

# Round 2: initialize from round 1 and retain its replay.
"$PY" -m holomotion.src.training.train_pipeline dagger \
  --workflow "$WORKFLOW" --output "$RUN_ROOT/dagger2" --gpus "$GPUS" \
  --round 2 \
  --parent-checkpoint "$RUN_ROOT/dagger1/fit/model_10000.pt" --parent-step 10000 \
  --teacher-replay "$RUN_ROOT/bc/teacher-replay" \
  --previous-replay "$RUN_ROOT/dagger1/dagger-replay"
```

For rounds 3 and 4, pass the preceding round checkpoint and repeat
`--previous-replay` for every earlier DAgger round in order while keeping the
original `--teacher-replay`. If you change update budgets, pass the matching
`--parent-step` and `--kl-step-offset` (defaults: 40k/50k/60k/70k).
Default outputs: `dagger-replay/` and `fit/model_10000.pt`.

### World-Model RL (Base & Fine-Tuning)

```bash
# Base phase (from DAgger-4).
"$PY" -m holomotion.src.training.train_pipeline rl \
  --workflow "$WORKFLOW" --output "$RUN_ROOT/rl-base" --gpus "$GPUS" \
  --phase base \
  --parent-checkpoint "$RUN_ROOT/dagger4/fit/model_10000.pt" --parent-step 10000

# Fine-tuning phase (from RL base; loads Actor/normalizers with fresh WM/optimizer/replay).
"$PY" -m holomotion.src.training.train_pipeline rl \
  --workflow "$WORKFLOW" --output "$RUN_ROOT/rl-finetune" --gpus "$GPUS" \
  --phase finetune \
  --parent-checkpoint "$RUN_ROOT/rl-base/optimization/model_050000.pt" --parent-step 50000
```

Both RL phases read motion manifests directly (not BC/DAgger packed replay) and
output `optimization/model_050000.pt`. Follow [Export Flow5](models.md#export-flow5)
to convert a saved RL actor to ONNX and verify it against PyTorch.

## 4. Common Overrides & Notes

- `--dry-run`: print the resolved request without executing or writing files.
- `--config /path/to/config.yaml` (or `.json`): override stage fit/optimization settings.
- `--recipe /path/to/recipe.yaml` (or `.json`): override stage recipe (`--rl-recipe` for `all`).
- `--critic-checkpoint /path/to/model.safetensors`: override the PPO Critic checkpoint for `rl` or `all`.
- `--work-dir /path/to/cache`: choose local cache storage; use `--previous-packed-root` in DAgger to reuse a verified packed cache.
- Batch size in BC/DAgger is **2,048 per rank**; changing `--gpus` scales world size without modifying per-rank batch size or update budgets.
- For code ownership and lower-level per-stage Python modules (`train_distillation`, `train_mbrl`, `mjlab_rollout`, `episode_index`, `packed_data`), see [Source layout](../source_layout.md).

## 5. Next Steps: Evaluation & Deployment

- Evaluation and ONNX inference: [HoloMotion v2.1 Evaluation Guide](evaluation.md) (separate from v2.0 PPO evaluation).
- Real-world deployment status: [HoloMotion v2.1 Deployment](deployment.md).
