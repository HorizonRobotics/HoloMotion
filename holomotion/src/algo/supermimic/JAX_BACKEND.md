# Native-task JAX learner

`HOLOMOTION_XMIMIC_JAX=1` selects the optional XLA learner.
`HOLOMOTION_XMIMIC_DEFERRED=1` additionally defers recurrent world-model Linear
weight gradients, following the pinned XMimic release.
The source and rotation dependency are pinned in `xmimic_upstream.json`.
The optional environment requires JAX/JAXlib0.7.2 and the pinned XMimic source
on `PYTHONPATH`; the rotation source hash is checked before training.

The adapter preserves the native HEFT observation,512D one-layer GQA/SwiGLU
actor, dense transformer critic, unstructured world model and mixed actuators.
The native runner owns collection, replay, random draws, normalizers,
curriculum, stage transitions and complete-clip evaluation.
Whole learned-model losses and their parameter gradients run in XLA.
Native Torch Adam and checkpoint tensor names remain the correctness control.
This is an adaptation of XMimic's execution ideas to the fixed native task.
Its scope differs from the official MLP task and multi-GPU scheduler.

BF16 GEMMs use FP32 parameters, state integration and optimizer moments.
Pointwise casts follow Torch CUDA, including SiLU's internal FP32 arithmetic
and sigmoid's rounded saved output during backward.
The critic returns FP32 bootstrap values.
Recurrent Linear gradients can use one stacked GEMM per layer.
XLA compilation runs before the corresponding real update and is recorded
separately in the training clock.
`jax_compile.json` and the accompanying HLO files preserve compiler evidence.

The optional CPU test suite checks shared/routed values and gradients,
independent episode resets, cache wraparound, supplied-gradient Adam,
masked deferred world loss, dtype boundaries and portable NumPy RNG state.
Native BF16 calibration, physics execution and full-budget matched evaluation
remain separate qualification gates.
Small-batch runtime checks establish executability, not tracking quality or speed.

The rotation logarithm preserves the released values and small-angle decision.
Its inactive branch stays finite at identity, matching the native Torch Jacobian.
Boundary checks cover identity, near-zero angles and perfect world predictions.

Actor reverse-mode uses activation checkpointing by default. It recomputes
per-step rollout and vectorized FK/reward intermediates instead of retaining
their full tapes. The logical batch, horizon, samples, objective and optimizer
step stay unchanged. `HOLOMOTION_XMIMIC_REMAT=0` retains the original path for
supplied-input parity and compiler-memory comparisons. Measure recomputation
cost and full-shape peak memory separately from small-batch correctness.


## HoloMotion-1.5 learner

The HoloMotion-1.5 recipe uses the native-task XLA learner,
deferred world gradients, actor activation checkpointing, Actor+WM Muon and
captured collection by default. The unchanged native optimizer partition
assigns only interior world-model matrices to Muon; input/output matrices,
biases and normalization parameters use Adam. The actor feed-forward matrices also use Muon in the default public scope;
attention, embeddings, router, action head and critic use Adam.
The recipe uses the `public` Muon scope. Export, checkpoint tensor names and evaluator interfaces remain
native Torch interfaces.

`--training-cuda-graph` captures deterministic transition labels in the XLA
backend. XLA computes world-loss gradients; the Torch world-loss CUDA graph
is enabled only for the Torch learner. These paths complement each other
without nested Torch/JAX graph capture. Metadata records the active scope.
Set `HOLOMOTION_XMIMIC_JAX=0` for the Torch learner and its world-loss graph.
The JAX dependencies and pinned upstream source remain optional runtime
requirements documented above.

This integration selects an executable recipe. Combined throughput and
tracking quality require a new matched experiment; single-feature speedups
are not additive and do not establish the combination's quality.

## Optimizer boundary ownership

Parameter snapshots are copied into aligned, packed Torch allocations.
DLPack exports retain that immutable storage and share a GPU stream fence
for each copy group. Model parameters may then change without changing
the JAX snapshot. No host-side completion barrier is required.

Gradients are copied into independent, reusable Torch buffers before clipping
and native optimization. The cache is invalidated by parameter identity,
shape, dtype, device, trainability or stream changes. An event-backed lease
retains each JAX producer and borrowed view until its copy has completed,
even if the caller releases its model. Never replace that lease with an
allocator stream annotation on memory owned by another framework.

Temporary executable inputs also need a completion lease. Import every output
into its Torch consumer stream, including otherwise unused auxiliary outputs,
and record an event on each device after those dependencies. Release the input
and borrowed-output trees only after all events complete. This avoids retaining
many finished executions while repeatedly polling each JAX array. Register the
lease before exporting outputs so partial handoff failures keep the inputs alive.
Do not replace it with an unqualified first-output or single-device assumption.

Ownership checks include non-default streams and producer/model teardown.
Qualify actual optimizers, frozen parameters and post-step averaging in each
stage. Measure component and whole-training throughput separately.

This is an execution boundary repair. Losses, clipping thresholds, update
counts and optimizer rules stay unchanged. Full training and final evaluation
remain separate qualification gates.


## C7 learning-rate phases

The mixed launcher selects `--optimization-schedule blink_lr`. This applies
the budget-aligned piecewise cosine curve to WM, actor and critic rates.
It preserves actor scaling, critic epochs, replay ratios, warmup and stage
boundaries. The curve includes the validated upward phase switch near
3000/6500 of the total vector-step budget. Its final rate is 30% of base.
A trailing `--optimization-schedule baseline` restores the C6 rate rule.
The generic trainer keeps that legacy rule unless a schedule is selected.
The efficient owned bridge remains active. Component qualification and
single-feature outcomes do not establish combined full-training quality.


## Critic minibatch indexing

Torch still draws each epoch permutation and splits the same minibatches.
Pass the full feature/target arrays and those original indices into the
compiled critic-gradient function. Gather inside that function to avoid
separate gather dispatches and intermediate minibatch arrays. The logical
batch, loss reduction, gradient clipping and native optimizer remain unchanged.
All executable inputs keep the same completion-lease protection.

### Cached return-target scan

The lambda-return recursion is compiled once per shape through the learner
executable cache. Repeated policy updates reuse that executable rather than
rebuilding a scan body. Reward, termination, discount, lambda, precision and
critic minibatch order remain unchanged. The target call uses the same owned
execution leases as other learner calls. Its initial compilation is recorded
as `lambda_targets` under the existing explicit-AOT timing policy.
