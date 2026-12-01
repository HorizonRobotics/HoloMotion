---
name: train-motion-policy
description: Train, fine-tune, resume, evaluate, and export a HoloMotion motion policy. Use for dataset selection, configuration preflight, checkpoint lineage, distributed training, evaluation coverage, export parity, and preparation for simulation or deployment.
---

# Train Motion Policy

Treat training as one contract-preserving pipeline:

```text
validated data -> training or fine-tuning -> evaluation -> export -> simulation -> deployment gates
```

Discover the current documentation, environment bootstrap, configuration
composition, entry points, evaluator, and exporter from the checked-out source.
For HoloMotion-1.5, use the [three-stage reproduction guide](../../../docs/holomotion_1_5_training.md).
Use `holomotion-train-interpreter` to run the selected environment.

## Choose training or fine-tuning

- Prefer fine-tuning when a compatible released or validated checkpoint exists.
- Use training from scratch only when requested or when the pretrained policy contract is incompatible.
- Verify checkpoint completeness and optimizer/model-state compatibility before fine-tuning or resume.

For replay-backed recovery, distinguish restored learning state from simulator continuity.
When physics restarts, preserve recorded rewards and termination labels.
Mask replay windows at the restart boundary through separate metadata.
For physics protection, preserve valid terminal targets and exclude invalid current or next states explicitly.
A zero mask does not neutralize NaN arithmetic; sanitize rejected computational inputs while retaining raw evidence.
Audit restored replay, actor histories, every normalizer, and recipe attribution before accepting a protected continuation.
See [the versioned physics/sample guard](../../../docs/physics_sample_guard.md) for its specific contract.
Validate the saved recipe, data, optimizer clock, and source closure before restoring state.
Fingerprint implementation sources as well as launchers.
For microbatch updates, preserve stochastic samples and population statistics across chunks.
Accumulate weighted gradients before global clipping and the optimizer step.
Match numerical parity checks to the actual precision contract.
AMP with FP32 parameters differs from casting all parameters and accumulated gradients to BF16.
Keep the FP32 reference and inspect absolute and relative errors before changing tolerances.
Check executable GPU compilation as well as eager inference in a fresh environment.
For mixed-precision backend ports, verify internal precision and saved-output rounding in both directions.
Match boundary dtypes through bootstrap targets and recurrent scans.
Separate same-gradient optimizer arithmetic from near-zero gradient sensitivity.
Measure backend compilation separately when comparing active training budgets.
Keep checkpoint RNG serialization portable across supported NumPy major versions.
For differentiable dynamics changes, time both fitting and frozen-model input gradients through the intended rollout horizon.
Parameter counts and actor inference optimizations do not establish world-model training throughput.
For critic architecture changes, preserve value-input normalization, target construction and scalar output shape.
Verify gradients to state inputs while critic parameters are frozen for actor updates.
For differentiable clipping, qualify gradients at the boundary and on both sides.
Backend minimum operators can choose different subgradients at equality.
Keep component timings separate from whole-training throughput.
For every baseline promotion, compare active training time, update counts, steady
collection/learner throughput and peak memory alongside task quality. Investigate
regressions before promotion; do not label them expected without a measured cause.
Separate setup, compilation, evaluation and persistence from training. Compare
on the same device and runtime when possible; cross-cluster times alone cannot
attribute overhead to a feature. Record the last fast revision and timing evidence
so successive changes cannot silently accumulate slowdowns.
When pairing a compiled learner with native optimizers, verify gradient handoff, parameter partitions, frozen weights and optimizer-state resume in each training stage.
Keep borrowed producer memory read-only during in-place clipping and optimizer updates.
Device events can protect ownership without host barriers, but retain producers until copies complete.
Retain temporary input trees through asynchronous compiler execution as well.
A stream fence orders access but does not extend allocator ownership.
Qualify non-default streams and producer/model teardown before relying on asynchronous exchange.
Give graph compilers separate capture boundaries and record the active optimizer and capture scope.
Update exponential moving averages only after a successful logical optimizer step.
Composite optimizers must invoke the averaging hook once after all child steps succeed.
When a stage replaces the optimizer or parameter structure, rebind the shadow state and hook to the new optimizer.
Persist raw and averaged weights together, and compare them at the identical checkpoint, evaluation protocol and clip population.
Separate immutable evaluation protocol identity from trajectory-dependent execution counters.
Retain those observations per run while preserving model, implementation, timing and population checks.
When binding a specification from a smoke run, regenerate budget metadata
from the actual dispatched recipe and exercise the complete startup contract.
For frozen statistics, record the calibration population and freeze boundary.
Keep physical randomization fixed when comparing context representations.
Derive expanded context dimensions from the actual simulator model.
For actuator changes, update torque from measured state every physics substep.
Preserve clipping and friction order and use the same model for evaluation.
Keep stochastic force injection and latency separate from motor physics.
Qualify a changed physical model under its own model pin.
Own simulator startup, SDK logs, and shutdown explicitly.
Record completion or failure before shutdown can exit or crash the process.
Use independent simulator applications for training and final evaluation when scene replacement cannot complete reliably.
Validate completion messages and artifacts before accepting a supervised child process.
Distinguish bounded shutdown cleanup from successful normal SDK closure.

Qualify deterministic training at matching iterations with isolated evaluation random streams.
For active-time budgets, exclude measured setup, compilation, evaluation and persistence overhead; final iteration counts may differ, so compare common step checkpoints.
Compare model, optimizer, replay, RNG, live simulator and recurrent state after actual policy updates and resets.
Include extra intermediate evaluations in one repeat to check that observation does not change learning.
Keep runtime, device, batch shape and compiler conditions fixed; wall-time budgets cannot guarantee identical stopping iterations.
Qualify fresh compiler caches separately from reuse of a previously populated cache.
Preserve a failed cold-cache repeat even when another repeat matches the reference exactly.
Pin timing-selected matrix padding during deterministic compilation; padded reduction dimensions can change BF16 gradients even when deterministic algorithms are enabled.
Ordered physics establishes a separate numerical baseline and does not guarantee historical native scores.
When a CUDA graph mixes Torch allocations and Warp kernels, let Torch own the graph memory pool and register Warp's external capture.
Retain the original Torch stream object for replay ordering; constructing an external stream from a zero handle may select another stream.
Stress graph lifetime after learner allocations and cache release, comparing immediate outputs against eager execution.
A retained full-capacity scratch bank can prevent memory loans between physics and learning, even when physics parity passes.
Measure allocation peaks through both policy stages before treating workspace reuse as a memory optimization.
For grid-stride collision scratch, distinguish concurrent lane storage from total contact capacity; preserve counters and validate derived addressing independently.


Inspect the fully composed training config rather than relying on remembered defaults. Confirm:

- every configured dataset exists, is immutable for the run, and has intentional sampling;
- robot, DOF order, observations, actions, history/future reference, and network module agree;
- experiment name and output directory are distinct;
- resume and fine-tune semantics match the user's intent;
- requested environment count fits available memory.

For resident reference datasets, separate the fixed sampling population from transfer buffers.
Check actual container RAM and GPU reserves before selection, and record source, loaded and visited coverage separately.
Compact references must preserve clip boundaries and velocity conventions when reconstructed on demand.
Validate GPU and host-resident gathers, compiled execution, and any local frame-index remapping against the original reference states.

## Preflight

Resolve the current launcher from documentation and source. Prefer its
non-submitting dry-run or command-print mode; otherwise inspect it and run the
smallest local configuration that validates composition and startup. Review
the resolved command, checkpoint, config, data overrides, topology, and output
location before starting a long run.

Do not edit shared base configs merely to launch one experiment. Prefer a
dedicated config or explicit overrides supported by the current configuration
composer.

## Evaluate and export

When both first-failure and full-trajectory metrics are needed, run each policy/actuator pair once through the reference end.
Record the first failure, score the prefix separately, and retain per-frame errors for both views.
Compare candidates on matching reference frames through the earlier failure.
Keep evaluation coverage separate from motion completion and success; a failure on the last frame remains a failure.

For boxing, resolve the participant training documentation separately from
motion-tracker training. Keep reference-only representation learning,
standing-opponent warmup, and self-play as distinct stages. Discover which
stages are implemented before offering a launcher. For a training handoff,
record rule/resource alignment, completed end-to-end execution, and externally
scored behavior as separate conclusions. A working legacy trainer does not
establish effectiveness after rules or robot assets change. Migrate those
contracts before carrying its success claims into the current evaluator.
A frozen decoder's good
reconstruction or encoded-trajectory tracking does not establish that arbitrary
latent samples or transitions are safe. Store pre-normalization samples and
their probabilities when optimizing a Gaussian projected onto a sphere.
Version dataset selection profiles and split original motion groups before
online augmentation. Verify batch-generated mirrors against independently
reflected source poses, and check normalization against the equivalent
balanced population without retaining duplicate training clips.
For sample training, start with representative small data and a compact model.
Keep the actor configuration consistent across supervised and reinforcement stages.
Measure runtime and held-out behavior before accepting a capacity reduction.
Choose architecture and early stopping with validation data.
Evaluate held-out test groups only after fixing the selected checkpoint.
Keep test clips and their mirrors outside pretraining and fitted statistics.

Keep a research opponent's native controller contract separate from the
candidate's submission contract. Use a dedicated training evaluator when those
interfaces differ. Preserve the robot, physics and referee rules. Freeze and
hash the opponent, then verify its observation, normalization and action mapping
against the original implementation. Qualify the candidate separately in the
unmodified competition runtime.
For reproduction, use the fixed competition reset on both candidate sides.
Keep temporary perturbation studies and repeated-match statistics in experiment records rather than the participant training workflow.
A source archive can omit generated observation graphs and select another backend.
Preserve the published runtime's verified compiled bundle for qualification.
Install the shared contact sampler before constructing a native-match scene.
Bind the referee to its measured physics substeps; frame aggregates omit impulse evidence.

A passive standing opponent should hold world targets if stationary behavior
is intended. Repeating a latent does not anchor the resulting physical pose.
Validate target invariance, physical drift, tilt, and contact response separately;
do not infer stability from frozen parameters alone.
Exclude inactive opponents from PPO updates and motion-discriminator negatives.
Freeze an opponent's observation statistics together with its policy weights.
Save historical snapshots, selection randomness and refresh progress for resume.
Change frozen opponents at update boundaries and reset physical episodes and histories.
Compute the simulated time between forced opponent resets from rollout length,
control period and refresh interval. Ensure this window exposes the intended
encounter duration; frequent snapshot refresh can truncate every fight.

For distributed training, distinguish environments per rank from the global
population and from inference batch size. Preserve each environment's recurrent
state when bounding expert-gather memory with inference batches. Synchronize
population statistics and gradients, then verify independent-row inference and
small-versus-batched physics before relying on large-scale learning results.
Use behavioral evaluation gates for curriculum changes rather than reward or
process completion alone; keep the frozen action contract across promotion.
Preserve invalid simulator states for diagnosis. If a training environment
terminates and resets such trials, count them separately, prevent terminal
bootstrapping and discriminator contamination, and exclude them from behavioral
acceptance. Do not turn invalid samples into successful hits or zero-cost steps.

Changes to reset curricula alter collected reward populations.
Compare complete-clip evaluation under identical initial states.
Distinguish critic values from a sampler's bin-return estimates.
Save visit memory, cumulative sampling effort, current weights, partial return windows and reset boundaries.
Test concurrent visits to one bin and timeout/termination precedence.
Verify that checkpoint restoration preserves the next reset draw under the restored RNG.

Do not judge a policy from training reward alone.
Independent reward replay must preserve reference precision, original batch shape and exact scored state.
Record native reward components and failure margins when reconstruction can change floating-point labels.
Keep full-clip survival and dense reward distinct; a failure on the final planned frame still rejects that clip.

1. Resolve the evaluator and export contract associated with the selected
   training config rather than assuming a script or flag name.
2. Require complete intended checkpoint, dataset, and clip coverage.
3. Inspect per-clip failures and balanced aggregates, not only a global mean.
4. Use machine-readable reports for exact values and human-readable summaries
   for review; discover their current schemas from the evaluator.
5. Confirm exported inputs, outputs, state, preprocessing, and numerical
   behavior against the training implementation.
6. Run the currently supported simulation evaluation before real-robot use.

Keep training, evaluation, and deployment observation/action contracts aligned. If exported behavior differs from PyTorch evaluation, localize the first divergent stage before tuning the policy.
Check cached previous-state fields when defining a current-frame observation.
Preserve the selected information contract through imitation, RL initialization and export.
When cleaning experimental entrypoints, retain the selected weights and fitted statistics.
Compare exported outputs before rerunning complete fixed-reset matches.
For mixed position/rotation outputs, report export errors in meters and radians.
Inspect pre-projection errors before attributing amplified FP32 rounding to changed weights.
Keep explicit physical tolerances, invalid-output checks and frozen-tensor identity checks.

## Completion

Report the resolved config, datasets, checkpoint lineage, command, topology,
outputs, evaluation coverage, exported artifact, and unperformed gates. Never
claim real-robot success from training or simulation evidence.

For differentiable geometry, test identity and near-zero Jacobians and perfect-prediction losses.
An inactive branch can leak undefined derivatives through a zero loss or mask.
