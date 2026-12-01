# Evaluating HoloMotion-1.5 on public benchmarks

On a single-GPU cluster worker with the benchmark bucket mounted, run the
three full suites for one exported policy. Point `HOLOMOTION_BENCHMARK_ROOT`
and `HOLOMOTION_HUMANTRACKER_INPUTS` to the prepared bundles described below:

```bash
python -m holomotion.scripts.evaluation.eval_reference_policy \
  --checkpoint "$POLICY_PT" --output "$RESULTS/official"
```

The default evaluates each suite once. HumanTracker uses 16 workers, precomputed references, TorchScript policy inference and CUDA HumanScore. LAFAN1 uses 40 worlds and BONES-SEED uses 256. Both use ordered physics and 12 independent CPU verification workers. Each suite stages its inputs from the bucket and writes verified results back to the requested output. Add `--repeat-rollout` to replay both MotionChallenge suites twice and compare their metrics and trajectories. Use the single-suite `--official-physics` option for the upstream schedule. The HumanTracker single-suite command uses the original policy adapter unless the acceleration flags are supplied.
For Stage 2 training-set evaluation, run both training plants concurrently on
the checkpoint's training clips (or its selected partition):

```bash
python -m holomotion.scripts.evaluation.eval_reference_policy training-set --payload "$PAYLOAD"
```

Each plant reports its own success count and full-trajectory tracking error.
The combined scores are published after both workers finish.


Run these commands from the HoloMotion checkout with a fresh output directory.
Both evaluators support compact H8 and H32 `heft_style` transformers with four
future references at stride five. New policy exports carry their actor config.
For legacy exports, keep the producer's `request.json` beside `policy.pt`.
Keep `training_command.json` at the producer root or beside the copied policy.
The loader checks the policy hash, parent checkpoint hash, and training history.

## HumanTracker

Prepare the [pinned HumanTracker checkout and sim2real environment](https://github.com/GalaxyGeneralRobotics/HumanTracker/blob/492f128dc903d1c859d2ff535c549c149f9adda8/src/humantracker/eval/README.md).
The runner verifies the released test manifest, all 2,500 motion file hashes
and the HumanScore weights. It consumes the published GMR robot motion
directly. The official scene is `unitree_g1_5010/scene_mjx_track_papergray.xml`.
The sim2real lock selects MuJoCo 3.10.0. HumanTracker initializes from the
reference with zero velocity, holds a policy command for four 5 ms physics
steps, applies PD and feedforward with sim2real effort limits, and computes
whole-body termination, joint-angle MPJPE and HumanScore.

```bash
python -m holomotion.scripts.evaluation.eval_reference_policy official humantracker \
  --source "$HUMANTRACKER_REPO" --data "$HUMANTRACKER_MOTIONS" \
  --reward "$HUMANSCORE_PT" --checkpoint "$POLICY_PT" --output "$RESULTS/ht" \
  --workers 16
```

To score the released HoloMotion policy, omit `--checkpoint` and supply
`--motion-view` on a filesystem that supports hard links to the motions.

## MotionChallenge SEED

Prepare the released HoloMotion model repository at
`f323b5440c8697b2ec1dd9e13313298f520dd04f` with its pinned Core submodule and
the Linux Python 3.12 lock. The official SEED archive supplies the SOMA-retargeted
G1 robot poses. Core selects 129,561 motions and controls the G1 model,
actuator limits, MJWarp dynamics, reference interpolation, failure labels,
14-keypoint metrics, trace writing and independent CPU verification.
The policy observes joint position/velocity, orientation/angular velocity,
reference poses and its own history. Its reference offsets in seconds are
0, 0.02, 0.12, 0.22 and 0.32. Each environment resets its own recurrent state.

```bash
bucket="$HOLOMOTION_BENCHMARK_ROOT/motionchallenge/seed"
archive=52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a
prepared=289a3c3bb3890f12acfbe8f2fe018c9bd1c1772623418e010e7c1336d7cc635f
python -m holomotion.scripts.evaluation.eval_reference_policy official motionchallenge-seed \
  --source "$MOTIONCHALLENGE_MODEL_REPO" --data "$bucket/original/$archive/g1.tar.gz" \
  --prepared-source "$bucket/prepared/$prepared" --cache "$WORKER_SCRATCH/motionchallenge" \
  --checkpoint "$POLICY_PT" --device cuda:0 --output "$RESULTS/seed"
```

The worker stages the verified pose array and index into writable local storage.
The cache can be reused by later checkpoints. The source archive is required
for the official identity check. Omitting `--prepared-source` rebuilds the
cache from the original archive. Allocate GPU memory for the complete motion
bank, scoring targets and physics worlds. A verified local result is separate
from public leaderboard admission. See the [official model contract](https://github.com/MotionChallenge-Project/MotionChallenge-Core/blob/e4b5c723dcc96be7ede18eb1277ef6ec447e2df0/docs/ADAPTERS.md).

## Integration validation

The AMASS compact H8 seed 3 checkpoint at 100K had SHA-256
`89e6e7cb7a059c285bb782c175c315e619a9769144e727ae940afa4836c0ecbc`.
In a HumanTracker sim2real 3.10.0 MuJoCo run, one clip from each test
category produced identical exported numeric trajectories, termination step,
joint-angle MPJPE and HumanScore with the prior native actor and the
registered policy backend (2,353 control frames in total).

The SEED integration check used two archive motions (1,180 and 598 scoring
samples), the version-locked MJWarp engine and its recorded traces. Independent
CPU recomputation agreed on success and produced a maximum absolute difference
of 1.72e-9 across the six full-motion and prefix metrics. Batched inference
with 4,096 slots and partial resets differed from individual-slot inference by
at most 6.26e-7 in the sampled joint commands. Repeated GPU physics with
identical recorded commands showed small floating-point differences beginning
at the first physics step. Compare independent scores with the upstream
verifier tolerances. These integration checks cover selected clips. The full
suite runs all 129,561 motions before the official verifier accepts a result.

## MotionChallenge LAFAN1

The G1 MJWarp no-linear-velocity track reads all 40 G1 CSVs pinned in
the upstream LAFAN1 manifest. The 1.5 specialist stage includes the published
G1 references for LAFAN1 and BONES-SEED. Evaluation on these tracks measures
tracking accuracy on known references. HumanTracker measures held-out
transfer.

```bash
bucket="$HOLOMOTION_BENCHMARK_ROOT/motionchallenge/lafan"
revision=ce1572906efe6157840e8474d5a0d7aa87481e74
python -m holomotion.scripts.evaluation.eval_reference_policy official motionchallenge-lafan \
  --source "$MOTIONCHALLENGE_MODEL_REPO" --data "$bucket/original/$revision" \
  --cache "$WORKER_SCRATCH/motionchallenge" --checkpoint "$POLICY_PT" \
  --device cuda:0 --output "$RESULTS/lafan"
```

Native LAFAN1 evaluation covers all 40 motions. In repeat mode it runs them twice. Each rollout is independently
rescored on the CPU. Inspect `reproduction.json` for changed success labels and
metric deltas. The upstream pipeline identity check can pass with numerical
differences between MJWarp runs. These protocols and local checkpoint admission
records are for development. Public listing depends on upstream admission.

Private checkpoint evaluation defaults to ordered physics and CUDA Graph policy/scoring on both MotionChallenge suites. Use `--official-physics` to run upstream execution, or omit the checkpoint to evaluate the upstream model. Keep `--slots` fixed when comparing runs.
This profile changes the GPU order of floating-point reductions in pinned
MJWarp 3.11.0 and Warp 1.18.0. It uses the suite's robot, PD controller,
physics timestep, reference motions and scorer. The runtime manifest binds
the local runner and scheduling sources by SHA-256. Scores obtained with this execution
order belong to a separate comparison from upstream-default scores.

LAFAN1 with `--repeat-rollout` requires equal trajectory file hashes, sample counts
and per-motion metrics after both CPU verifications. A difference exits with
an error and preserves the comparison in `reproduction.json`. Ordered BONES-SEED supports the same optional two-rollout check.

For AMASS H8 seed 3 at 100K, two RTX 4090s reproduced the same 441,120
LAFAN1 samples across all 40 motions, with 26 successes and identical
per-motion metrics. Both runs passed the upstream CPU verifier. A separate
64-world sample of 64 BONES-SEED motions reproduced all 25,956 samples and
per-motion metrics. The largest absolute difference against independent CPU
rescoring in that sample was 7.65e-9.

For that checkpoint, two ordered runs on the same RTX 5090 also matched all
441,120 samples and every clip record after separate CPU verification. Both
scored 27/40 and 53.305 mm full-motion XY-aligned MPKPE. Rollout times were
759.4 and 751.9 seconds. The upstream schedule on this card gave 28/40 and
26/40. The ordered score differs from the RTX 4090 result above; keep GPU
architecture fixed when comparing policies.

On the same RTX 5090, the accelerated internal LAFAN1 profile reproduced the 27/40 result and all 441,120 trace samples twice in 57.35 and 57.38 seconds (rollout only).

Internal SEED runs use 256 simulation slots by default. They interpolate the
active slots at each official sample time and evaluate target kinematics in
float32. This avoids allocating the entire 13.8 GiB scoring table on the GPU.
The verifier independently recomputes the reference and scores from the
recorded traces. Use the same slot count for repeated comparisons.

## Combined internal benchmark bundles

The combined launcher uses prebuilt runtime and dataset bundles. Set
`HOLOMOTION_BENCHMARK_ROOT` to the root that holds `humantracker/` and
`motionchallenge/`. Set `HOLOMOTION_HUMANTRACKER_INPUTS` to the directory
holding the prepared `dataset-*/motions` and `humanscore/` trees. Run the
individual official entry points above when using your own upstream installs.
