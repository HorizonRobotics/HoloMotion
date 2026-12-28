# Configuration layout

Configuration groups own parameter definitions.
The seven owners are algo, data, env, evaluation, models, robot and training.
The data owner contains augmentation/, sampling/ and retargeting/.
Renamed groups keep their existing runtime keys, including `modules.actor`.
Training stage files compose these groups without changing the learner's resolved input schema.

| Directory | Responsibility |
|---|---|
| `models/` | Policy, sparse encoder, Critic and dynamics architecture choices |
| `algo/` | PPO, supervised distillation and world-model RL learning parameters |
| `env/` | Commands, observations, rewards, terminations, DR, simulation and terrain |
| `robot/` | Robot assets, joints and actuator parameters |
| `data/` | Reference sampling, augmentation (e.g. sagittal mirroring via `robot.motion.reference_mirror` / `/data/augmentation: sagittal_mirror`, training-only) and retargeting |
| `training/` | Stage/workflow composition, runtime capacity and run budgets |
| `evaluation/` | Independent evaluators and shared MuJoCo defaults |
| `evaluation/training_hook/` | Optional evaluation hook used by PPO training |

## v2.1 configuration owners

Start with `training/motion_tracking/v21_flow.yaml`.

- `models/policies/sparse_moe_flow_prior6.yaml`: sparse encoder and MoE Flow architecture.
- `models/world_model/default.yaml` and `models/critics/default.yaml`: network and representation selections, using the existing learner keys.
- `algo/distillation/common.yaml`: shared BC/DAgger options. Their stage files retain only actual differences.
- `algo/mbrl/common.yaml`: model fitting and policy/value optimization.
- `env/motion_tracking/mbrl_overrides.yaml`: objective and native-task overrides.
- `env/domain_randomization/flat_common.yaml`: common flat-ground DR. The periodic_push and reset_perturbation profiles select phase-specific DR.
- `data/sampling/motion_tracking/mbrl.yaml`: failure guidance and target sampling.
- `training/motion_tracking/mbrl/runtime.yaml`: execution, collection capacity and reporting.
- `training/motion_tracking/dataset.yaml`: shared dataset manifests, source weights and sampling strategy.
- `training/motion_tracking/mjlab_task_base.yaml`: shared 14-point MJLab task base inherited independently by `ppo/mjlab_teacher.yaml` and `mbrl/task.yaml`.
- `training/motion_tracking/flow_distillation/recipe.yaml` (Teacher weights + saved Teacher config) and `training/motion_tracking/mbrl/recipe.yaml` (`environment.config_name: training/motion_tracking/mbrl/task` or `environment.saved_config`; does not require Teacher files).
- `training/motion_tracking/mbrl/run.yaml`: shared run budgets and Critic input pins.

Copy the complete config tree when editing a private workflow. Copying only
the files in `training/motion_tracking/` omits their shared dependencies.

## YAML composition

Repository configuration uses YAML. The lightweight
`holomotion.src.utils.config_io.load_config` reader also accepts external
JSON files. PyYAML is loaded only when reading YAML, so CLI help does not
require training dependencies. One directive is supported at the root or
inside a mapping:

```yaml
$include: ../../algo/distillation/common.yaml
steps: 10000
new_data_fraction: 0.8
```

An ordered list can combine several fragments. Later includes override earlier
ones; local values override all includes. Dictionaries merge recursively.
Lists, scalars, false, zero and null replace earlier values. Included paths
are relative to their containing file, independent of the working directory.
Normal dataset, checkpoint and output strings keep their existing runtime
interpretation. Cycles, invalid include declarations and missing files fail
before training starts.

Complete workflows, standalone supervised/RL processes and native collection
use this same reader. Result receipts and dataset manifests remain literal
JSON. Resolved run inputs contain no composition directives.

## MuJoCo evaluation

`evaluation/mujoco/common.yaml` owns the shared video, rollout and metric
defaults. Independent `evaluation/standalone/mujoco.yaml` and the PPO hook
`evaluation/training_hook/mujoco.yaml` retain their entry-specific settings and namespaces.

## Change boundaries

Model/schema definitions belong to Python modules; this tree selects values.
Keep cluster queues, images and submission records in the parent repository.
Compare fully resolved configurations after structural changes. In particular,
fine-tuning deliberately omits periodic pushing and enables reset perturbation.

## Parameter lookup

| Change | Owner |
|---|---|
| Network architecture | models/ |
| PPO learning | algo/ppo/ |
| BC and DAgger learning | algo/distillation/ |
| World-model RL learning | algo/mbrl/ |
| Training budgets and stages | training/ |
| Data locations and source ratios | training/motion_tracking/dataset.yaml |
| Sampling and failure guidance | data/sampling/ |
| Rewards and terminations | env/rewards/ and env/terminations/ |
| Flat-ground pushing or reset DR | env/domain_randomization/flat_push.yaml and flat_reset.yaml |
| Independent evaluation | evaluation/standalone/ |
| Optional PPO evaluation callback | evaluation/training_hook/ |

The callback retains the mujoco_eval runtime key. Shared fragments preserve
the original learner schema. Stage files select DR profiles instead of copying
their ranges. Normal runs keep profiling, full score dumps and sampled-key dumps
disabled; explicit diagnostic settings remain available.

## Naming conventions

- A directory already identifies the task or parameter family; filenames omit repeated prefixes.
- common contains shared definitions; base composes a usable baseline; backend names identify backend adaptations.
- *_overrides.yaml contains changes applied to an existing task, not a complete environment definition.
- mbrl names world-model learning and sampling. flow remains the policy-network family.
- Format versions such as pack_hdf5_v2 remain explicit when they identify a data schema.

Reward profiles live in env/rewards/motion_tracking/: common.yaml, root.yaml,
base.yaml, full_body_pose.yaml, mjlab.yaml and mbrl_overrides.yaml. The body_position group
selects root-relative or world-space body-position tracking.
Termination profiles are none.yaml, motion_tracking.yaml,
motion_tracking_mjlab.yaml, velocity_tracking.yaml and
motion_tracking_mbrl_overrides.yaml. An empty base profile does not remove
termination rules introduced by another configuration layer.

DR strengths use none/small/medium/strong. The mjlab_wrist_load profile adds wrist payloads. Observation profiles use
link, link_with_future_mask, mlp and transformer_moe. The standard policy
architecture is models/policies/sparse_moe_flow_prior6.yaml. Network geometry,
MDP rules and checkpoint schemas are unchanged by these filename choices.

## Functional profiles and release families

- Flow networks use `flow` names; world-model RL uses `mbrl`. The v2.1 workflow is `training/motion_tracking/v21_flow.yaml`.
- Do not distinguish implementations with `new` or `old`. A parent directory may supply the family name without repeating it in every filename.
- `env/motion_tracking/base.yaml` defines the complete base environment. `sparse.yaml` adds masked commands; `mbrl_overrides.yaml` only supplies native-collection overrides.
- `env/rewards/motion_tracking/full_body_pose.yaml` adds root XY, height and body-rotation tracking. It does not mask rewards according to command sparsity.
- `env/motion_tracking/mjlab.yaml` selects the environment backend. `env/simulation/mjlab.yaml` owns contact, solver and simulation execution settings.
- `env/domain_randomization/mjlab_wrist_load.yaml` adds bilateral wrist-pitch payloads of 0–0.4 kg. It is not a backend-wide DR default.
- MBRL `periodic_push.yaml` and `reset_perturbation.yaml` name the actual phase differences. Public stage selectors remain `base` and `finetune`.
- `sparse_control.yaml` defines supported link modes. Its unmodified default selects all 14 links; capability does not imply a nonzero sparse-mode probability.
- Data-schema versions, immutable run identities and checkpoint compatibility names remain explicit and unchanged.

## PPO motion-tracking configuration

`algo/ppo/base.yaml` defines common PPO settings. `motion_tracking.yaml` selects the motion-tracking learner and owns its optimizer settings, auxiliary supervision and expert-training losses. `mjlab.yaml` adds backend execution settings. Network structure belongs to `models/`. These PPO auxiliary losses are not enabled by the v2.1 Flow workflow.

## MJLab ownership

- `env/motion_tracking/mjlab.yaml`: the environment class and inherited sparse task.
- `env/simulation/mjlab.yaml`: physical capacity, contact priority, solver and forward-step settings.
- `robot/unitree/G1/29dof/mjlab_assets.yaml` and `mjlab_teacher_assets.yaml`: mesh lookup and collision representation.
- `training/motion_tracking/ppo/mjlab.yaml`: GPU topology, dry-run, diagnostics and export verification.

The defining file changes; resolved learner keys remain unchanged for compatibility.

## YAML and JSON

Existing PPO, robot, environment and evaluation entrypoints use Hydra YAML composition. Flow stage recipes use JSON and the shared config_io loader. This is a tooling boundary, not a requirement of PPO or Flow. Use file names and parent directories to identify the workflow family. Keep standalone commands and complete workflows on the same loader.

## MBRL fallback defaults

`training/motion_tracking/mbrl/prior6_defaults.yaml` owns the fallback Prior6 recipe. It reuses the algorithm, model, task, sampling and execution fragments used by the public workflow. Python validates and resolves explicit dependencies; it does not duplicate the recipe values.

Defaults only fill omitted input fields. Explicitly supplied false, zero and null values retain their original meaning. Retired experiment switches are filtered from implicit defaults and retain their existing validation for explicit inputs. The profile does not supply runtime dataset or checkpoint paths.
