# Explicit learning-state fine-tuning

Use the native `--optimization-schedule constant --lr <positive rate>` when a
fine-tuning phase must not restart a budget-scaled learning-rate curve. The same
native setter applies the rate to world model, actor and critic optimizers,
including the configured actor multiplier.

Changing learning rate or schedule during resume requires the explicit
`--resume-finetune-manifest PATH` contract. The submitted JSON declares:

- `format: supermimic_finetune_resume_v1`;
- `parent_checkpoint`: full checkpoint SHA-256 and the three native update clocks;
- `target`: total vector-step endpoint, `optimization_schedule: constant`, and LR;
- `parent_optimizer_learning_rates`: every native or nested Adam/Muon group;
- `source_transition`: complete previous/current source fingerprints and an exact
  `reviewed_changes` map with before/after hashes and review reasons.

The production checkpoint identity belongs to this submitted input, rather than
a hash hardcoded in the generic trainer. Only the reviewed parser, configuration,
LR selection and checkpoint-validation files can change. Other recipe fields,
input/model/physics identities, complete asynchronous replay/sampling closure
and runtime checks retain their ordinary strict validation.

The accepted transition and manifest digest are recorded in the child
checkpoint specification. A subsequent ordinary resume of that FT child may
omit the historical manifest argument, or retain the same historical path,
without reopening or reapplying the original parent transition. Its source,
learning rate and remaining recipe still match strictly. A different explicit
manifest requests a new reviewed transition.

This is learning-state recovery, not bitwise simulator continuation. The
existing native resume resets physical episodes, records replay/history
boundaries and preserves pending-return restart semantics.
