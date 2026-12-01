# HoloMotion-1.5 training data

English | [简体中文](holomotion_1_5_training.zh-CN.md)

Use one dataset manifest for each training run. A manifest records the data
groups, sampling weights, clip index and locations of prepared G1 reference
shards. Supply the local manifest with `--manifest`. Point its shard and
index entries at data you can read. The training code takes file locations
from the manifest, so users can keep their prepared references in their own
storage. Prepare 50 Hz robot HDF5 data with [HoloRetarget](../holoretarget/README.md).
For each `async_dataset_groups` entry, set `name`, `clip_prefix` to
`<name>::`, and either `reset_weight` or `reset_probability`. Give
the corresponding clip keys that same prefix. Use the six manifest names
in this order: `teleoperation_v14`, `v14-train_amass`,
`v14-train_lafan1`, `chingmu`, `bones`, `v14-train_motionmillion`.
The Stage 3 router manifest appends `omnihumo`. The Stage 2 combined
group orders its three entries as LAFAN1, teleoperation and AMASS.

| Phase | Data and sampling | Starting point |
| --- | --- | --- |
| Stage 1 generalist | LAFAN1, teleoperation, AMASS, BONES-SEED, ChingMu MotionDecode and MotionMillion. Weight LAFAN1 by 2 and each other library by 1. | Train from scratch with the [Stage 1 recipe](holomotion_1_5_stage1.md). Keep both the training checkpoint and its policy export. |
| Stage 2 specialists | Add OmniHuMo. Use the published G1 references of LAFAN1 and BONES-SEED. Partition into the 32 groups below. | Train 32 residual experts per group for two active hours. Use the same frozen Stage 1 policy and normalization for every group. |
| Stage 3 global router | Seven libraries, sampled uniformly by library. | Assemble the Stage 2 expert bank and local routers in the same group order. Distill the global router and train it for one active hour. |
| Stage 3 residual gate | The six Stage 1 libraries. For the reported checkpoint, LAFAN1 has probability 1/3 and the other five each have probability 2/15. | Start from the global-router checkpoint. Freeze the router and experts and fit the gate for two active hours. |

The Stage 2 groups, in bank order, are the LAFAN1/teleoperation/AMASS group,
two BONES-SEED shards, five ChingMu shards, eight MotionMillion shards and
sixteen OmniHuMo shards. Each shard uses a disjoint set of source clips within
its library. Keep HumanTracker evaluation motions outside the training catalog.
LAFAN1 and BONES-SEED use their published references in Stage 2, so report
those evaluations separately from held-out HumanTracker transfer.

The documented numbers describe the reported recipe. A short verification
uses the same model, optimizer and update sequence with a smaller active-time
budget. The trainer schedules annealing for that budget.
`--max-vector-steps` is a separate safety cap.
For the separate HoloMotion-2 trainer, see [motion tracking training](train_motion_tracking.md).

## Launch the recipe

Use a dedicated Python 3.11 environment on a Linux CUDA workstation.
The recipe uses CUDA 12, Torch 2.9.1, JAX 0.7.2, MuJoCo Warp 3.16.0 and
Warp 1.18.0. Install the CUDA and cuDNN runtime required by
[JAX's local CUDA build](https://docs.jax.dev/en/latest/installation.html).
For the reported runs, Warp v1.18.0 was built from upstream with CUDA 12.8.

```bash
python3.11 -m venv .venv-holomotion-1-5
source .venv-holomotion-1-5/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environments/requirements_holomotion_1_5.txt
python -m pip check

xmimic_source="$PWD/.venv-holomotion-1-5/xmimic-source"
git clone https://github.com/nico-bohlinger/xmimic "$xmimic_source"
git -C "$xmimic_source" checkout 54860e100251fa80143627565568d5e6b0ff2c2b
export PYTHONPATH="$xmimic_source${PYTHONPATH:+:$PYTHONPATH}"
```

Prepare the G1 URDF with the mesh files already shipped in the repository.
From the repository root, use a writable working directory and retain the
relative paths referenced by the URDF.

```bash
g1_assets=$(mktemp -d)
mkdir "$g1_assets/29dof"
cp assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf "$g1_assets/29dof/"
ln -s "$PWD/holoretarget/assets/unitree_g1/meshes" "$g1_assets/meshes"
g1_urdf="$g1_assets/29dof/g1_29dof_rev_1_0.urdf"
```

Copy [the dual-plant configuration](../holomotion/config/robot/benchmark_plants)
and supply the XMLs and matching meshes from HumanTracker and
MotionChallenge. The two profiles record their XML paths and SHA-256.
Set `plant_config` to the prepared `c5.json`.
[HumanTracker](https://github.com/GalaxyGeneralRobotics/HumanTracker) ·
[MotionChallenge](https://github.com/MotionChallenge-Project/MotionChallenge-Core)

Use separate output directories
for each phase and specialist. Add `--print-config` for a CPU-only recipe
check, or pass `--training-hours` to set a shorter active budget.

```bash
trainer=( python -m holomotion.scripts.training.train_holomotion_1_5 )
plant_args=( --robot-urdf "$g1_urdf" --benchmark-plants "$plant_config" )

"${trainer[@]}" generalist "${plant_args[@]}" \
  --manifest "$generalist_manifest" --output runs/generalist

"${trainer[@]}" specialist "${plant_args[@]}" \
  --manifest "$group_manifest" --output "runs/specialists/$group" \
  --frozen-parent-policy "$generalist_policy"
```

Run the specialist command for each group. Keep the shared policy export
(`*.policy.pt`) and the full training checkpoint (`*.pt`) from the same
generalist step. For the reported model we selected the checkpoint at
150,000 simulation steps. Place the terminal specialist exports in one
directory and name each file `<group>.policy.pt`. The group identifiers,
in order, are `smallmix-01`, `bones-01`–`02`, `chingmu-01`–`05`,
`million-01`–`08`, and `omni-01`–`16`.

```bash
python -m holomotion.scripts.training.assemble_holomotion_1_5_bank \
  --shared-policy "$generalist_policy" --specialists "$specialist_exports" \
  --output runs/expert-bank.pt

"${trainer[@]}" router "${plant_args[@]}" \
  --manifest "$router_manifest" --output runs/router \
  --stage3-bank runs/expert-bank.pt \
  --stage3-parent-training "$generalist_checkpoint" --stage3-calibration "$calibration"

"${trainer[@]}" gate "${plant_args[@]}" \
  --manifest "$gate_manifest" --output runs/gate \
  --stage3-bank runs/expert-bank.pt \
  --stage3-parent-training runs/router/checkpoint_final.pt --stage3-calibration "$calibration"
```

Prepare calibration references as a native 50 Hz HDF5 motion manifest.
Put the mapping from each calibration clip name to its specialist group
index (0–31 in the order above) in the adjacent `*.teachers.json`. Include
all groups and pick clips of at least 45 frames. The trainer samples four
interior frames per clip to distill the router.

The final checkpoint export is `runs/gate/checkpoint_final.policy.pt`. Use
the [HoloDeploy export guide](../holodeploy/docs/controller/holomotion_1_5_deployment.md)
for deployment preparation.

## Evaluate the final policy

Run the public HumanTracker, LAFAN1 and BONES-SEED datasets with the exported
Gate policy. Report success rate on held-out HumanTracker and full-motion
XY-aligned errors on the two MotionChallenge tracks. The [benchmark guide](../holomotion/scripts/evaluation/official_benchmarks.md)
provides data preparation, the three-suite command and single-suite alternatives.
