"""C8 baseline with validated indexed Critic and cached lambda targets."""

# Iterations are vector environment steps.
SHARED_STAGE_STEPS = 15000
ROUTED_STAGE_STEPS = 5000

# Keep the raw policy as the training/evaluation target. The official return
# sampler and normalized-max survival stay active. Value bounds remain opt-in
# after the combined C6 evaluation did not establish a quality benefit.
# C8 retains the C7 learning-rate schedule and SiLU world model.
# Raw weights are the default; paired EMA evaluation remains opt-in.
# Runtime: completion-event leases, indexed Critic gathers, cached lambda targets.
BASELINE_RECIPE_ARGS = (
    "--physics-backend", "mujoco_warp",
    "--actor", "shared_transformer",
    "--world-model", "mlp",
    "--actuator-model", "mixed",
    "--critic-model", "dense_transformer",
    "--actor-input", "heft_style",
    "--actor-head-scale", "1.0",
    "--normalization-timing", "after_collection",
    "--wm-activation", "silu",
    "--no-policy-eval-ema",
    "--no-policy-eval-ema-paired",
    "--eval-continue-after-failure",
    "--kv-reuse",
    "--actor-fine-experts", "0",
    "--actor-top-k", "0",
    "--device", "cuda:0",
    "--profile", "paper",
    "--num-envs", "4096",
    "--buffer-steps", "1000",
    "--training-cuda-graph",
    "--wm-normalization", "online",
    "--wm-loss-reduction", "mean",
    "--wm-window-sampling", "prefix",
    "--wm-prediction", "velocity_integrator",
    "--wm-context", "compact",
    "--pi-batch", "4096",
    "--pi-microbatch", "4096",
    "--horizon", "24",
    "--hist", "8",
    "--goal-frames", "4",
    "--goal-stride", "5",
    "--wm-batch", "2048",
    "--wm-batches", "10",
    "--wm-window", "8",
    "--utd", "0.4",
    "--lr", "0.0004",
    "--gamma", "0.99",
    "--return-sampler", "official",
    "--soft-termination-mode", "normalized_max",
    "--lam", "0.95",
    "--critic-epochs", "5",
    "--critic-minibatches", "4",
    "--action-noise", "0.1",
    "--warmup-steps", "64",
    "--world-only-updates", "500",
    "--lr-decay-updates", "250000",
    "--optimization-schedule", "blink_lr",
    "--max-hours", "24",
    "--max-updates", "320000",
    "--policy-snapshot-minutes", "0",
    "--policy-snapshot-active-minutes", "15",
    "--checkpoint-minutes", "60",
    "--evaluate-minutes", "180",
    "--log-steps", "10",
    "--seed", "3",
    "--amp", "bf16",
    "--compile",
    "--capture-graph",
    "--release-phase-cache",
    "--terminate-height",
    "--terminate-tilt",
    "--deterministic",
    "--budget-mode", "steps",
    "--checkpoint-steps", "5000",
    "--evaluate-steps", "0",
    "--muon-scope", "public",
)

BASELINE_ARGS = (
    *BASELINE_RECIPE_ARGS,
    "--shared-stage-steps", str(SHARED_STAGE_STEPS),
    "--routed-stage-steps", str(ROUTED_STAGE_STEPS),
    "--max-vector-steps", str(SHARED_STAGE_STEPS + ROUTED_STAGE_STEPS),
)
