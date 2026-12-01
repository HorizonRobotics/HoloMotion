# Training physics and sample protection

`--physics-sanity-v1` enables `physics_sample_guard_v1` for deterministic G1 training.
It establishes a different training recipe.

The CLI flag, Python config and existing C8 launchers default to protection off.
Append `--physics-sanity-v1` to opt into protected training.
The C8 baseline is not silently promoted to a protected recipe.
Critic indexed gathers, cached lambda targets and executable input leases remain unchanged.
This integration does not add resident datasets, storage-layout migration, reset correction or physics refinement.

A protected resume accepts the pinned development-source transition listed in `physical_sanity_resume_v1.json`.
It requires identical inputs, model, update schedule, physics and runtime.
It does not accept an experiment-branch checkpoint through a blanket source override.
Protected resume is a fresh simulator episode with retained learning state.

Complete-clip evaluation retains its original dynamics and scoring contract.
Protected continuations must be reported separately from unchanged training runs.

The guard checks each world before actuation, after actuation, and after every physics substep.
It preserves the existing integrator, time step, collision geometry, actuator parameters, and control period.
Healthy worlds follow their original dynamics.
A rejected world receives a finite parking state until its episode resets.
That parking state is explicitly invalid for training.
It does not represent a repaired physical trajectory.

The anomaly criteria use the pinned G1 model and actuator table:

- Every physical state and control must be finite.
- Joint speeds must remain below sixteen times the corresponding actuator `X2` speed.
- Root translation components must remain below 100 meters per second.
- Root angular speed must remain below sixteen times the largest actuator `X2` speed.
- Joint positions must remain within model limits plus one revolution on either side.
- Quaternion squared norm must remain between 0.5 and 1.5.
- Nonfinite acceleration, warmstart, or generalized force rejects the world after a substep.
- Contact or constraint capacity overflow rejects the affected world.

These are generous numerical-anomaly admission rules.
They are not universal mechanical speed limits or a solution to an underlying solver defect.
Actuator control values can exceed applied force limits.
The recorder therefore preserves both control and actual generalized force.

Each rejected control produces persistent evidence under `physics_quarantine`.
Evidence includes the first observed boundary, world identity, reference frame, episode step, reset state, control, context, and physical arrays.
The before and after arrays come from the physics producer stream.
A packet is not a complete solver checkpoint.
Failure counters remain separate from normal episode termination counts.

Replay stores an explicit validity mask beside original values.
Both current and next states require valid admission.
Invalid actions, previous actions, contexts, or rewards also reject the transition.
Invalid targets receive zero fitting weight, including terminal targets.
Finite placeholders prevent masked NaNs from entering loss arithmetic.
Physically valid terminal transitions remain eligible.

Imagination starts and observation histories exclude rejected rows.
Frame, episode-step, termination, and restart boundaries prevent histories from joining separate episodes.
World-model, policy, and critic normalizers exclude rejected inputs.
All normalizers also reject nonfinite input rows in this protected mode.
Policy normalization performed before action selection is rolled back after rejection.
It is then recomputed from the admitted observations.
The all-healthy path retains its original arithmetic and random draws.

A protected resume audits every populated replay row.
Original tensor values remain available; rejected rows receive a versioned exclusion mask.
Finite learned statistics, weights, optimizers, and clocks are preserved.
Their ranges and counts are recorded in `protected_resume_audit.json`.
Historical normalization contamination cannot be reconstructed from bounded replay alone.
This version does not silently refit or reset statistics.
Nonfinite or invalid saved statistics block restoration.

Source compatibility accepts only the explicitly pinned protection transition.
It rejects unrelated recipe, actuator, dataset, model, and runtime changes.
A protected checkpoint cannot return to unprotected sampling.

Validation must distinguish unit checks, native graph checks, workload execution, and policy quality.
Require healthy transition equivalence, isolated invalid-world rejection, stored-failure coverage, restored sampler checks, actual updates, and persisted outputs.
Local GPU evidence does not qualify another GPU model.
