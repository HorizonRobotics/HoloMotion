# HoloMotion-1.5 Stage 1

Run the shared Transformer from scratch on one RTX 5090. The mixed plant
configuration pairs the HumanTracker and MotionChallenge robot and actuator
models across 4,096 environments. The recipe uses eight history frames, seed
3, the `whole_body_tracking` objective, and 24-step Actor imagination. The
objective rewards link and pelvis tracking, emphasizes the head and
extremities, and penalizes action changes and soft joint-limit violations.
Tracking failure uses the torso up-vector's vertical component. Clip ends and
episode time limits are separate timeouts. The actor tracks four future
reference poses using joint positions and velocities, root angular velocity,
projected gravity, and its previous action. Actor,
Critic and world-model updates use the native SuperMimic trainer.

Supply the six-library asynchronous HDF5 manifest with `reset_weight: 2` for
LAFAN1 and `reset_weight: 1` for each other library. The loader normalizes the
weights to a LAFAN1 reset probability of 2/7 and 1/7 for each other library.

```bash
python -m holomotion.scripts.training.train_holomotion_1_5 generalist \
  --manifest /path/to/six-library/manifest.json \
  --robot-urdf /path/to/g1_29dof_rev_1_0.urdf \
  --benchmark-plants /path/to/plants/c5.json \
  --output /path/to/training \
  --print-config
```

Use the same command without `--print-config` to train. The default budget is
16 hours of effective training time. Blink LR follows that clock. A smaller
`--training-hours` sets both the duration and learning-rate schedule of a short
verification. The trainer saves at 10,000-step intervals
and writes a final checkpoint. Run the three benchmark datasets separately.

Pin the launched Git revision, runtime, input catalog and both plant assets.
The reference job uses the default JAX allocator with 35% preallocation.
Compare training at matching simulation steps and evaluate the selected
checkpoint on HumanTracker, LAFAN1 and BONES-SEED.
For Stage 2, take the shared policy export from the accepted Stage 1 checkpoint
and retain its corresponding full training checkpoint for Stage 3. The shared
policy carries the fitted observation normalization. Use the same parent for
all Stage 2 groups.


## Two-GPU comparison

On one node, launch the same module with
`torchrun --standalone --nnodes=1 --nproc-per-node=2 -m`. Keep the same
manifest and plants, use a fresh output directory, and pass
`--training-hours 8 --stage1-data-parallel large-batch`.

Each GPU collects 4,096 environments and keeps the single-GPU batch size per
rank. The eight-hour Blink LR curve scales by the square root of two. This
retains the original
steady-state number of imagined and fitted samples per real transition.

The ranks keep independent simulation and replay state, average gradients
before clipping, and share fitted normalization statistics. Compare checkpoints
by the total real environment steps across both ranks. Use the rank-0 policy
export for evaluation. Rank-specific replay is retained for diagnostics.
