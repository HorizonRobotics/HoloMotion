# Fixed-domain compact reference experiments

The opt-in compact loader retains71 FP32 values per frame: root position,
wxyz quaternion, world linear/angular velocity, and joint position/velocity.
It preserves the native Dataset's normalization, quaternion round trip,
per-clip finite differences, complete clip boundaries and reset bins.
It does not claim to reproduce a different retarget pipeline's source values.

Tracked-body states are reconstructed only for requested frames on the GPU.
The forward-kinematics implementation is adapted from
HybridRobotics/mjlab_research, revision
dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd,
under Apache-2.0. A matrix adapter retains the host task's body-state contract.

The capacity planner tries the complete population on GPU, then complete
mapped pinned host RAM. Only if neither fits does it choose an immutable
random subset. It measures actual device free memory and container RAM limits,
reserving training/evaluation workspace and index-construction temporaries.
The sampling population never changes after training starts. Transfers and
on-demand reconstruction do not evict or replace source clips.

JAX actor updates gather just the original sampled starts' reference horizons
into a small device-local lattice. They remap only the internal frame index;
native replay indices, sampling draws, random streams and reference boundaries
remain global. The gathered lattice includes every rollout/future target frame.

Reports distinguish loaded-source coverage, excluded clip/frame fractions and
actual unique physical training frames visited. A resident frame is not proof
that training visited it.

Source identity uses the frozen selected manifest and producer inventory.
Large shard byte hashes are explicitly deferred, rather than rereading the
entire source population at every startup. The job's owning input manifest
must pin the producer version and its source manifest fingerprint.

Evaluation uses an independently frozen window manifest shared by all models.
Each policy/actuator runs once to the window end and reports first-failure and
full-trajectory metrics. Window success is distinct from historical full-clip
success. Reference storage stays FP32 by default; reduced precision needs a
separate numerical and behavioral comparison.

## Step 2 integration status (2026-11-18)

Review branch: `feature/supermimic-step2-shared-interfaces-20261117`, based on
`905006f1`. The original development branch and the formal guard regression
remain on that base. Compact storage is opt-in and FP32. This port includes
fixed-population planning, group sampling, independent evaluation manifests,
read-only checkpoint observation and strict allocation-only resume checks.
It does not add asynchronous producers or rotating reference populations.

The selected source changes come from cbd1ca2b, a077febb, 355e4cf5,
18af0811, 30966f9c and 4f1dde9d; reward body-target reuse comes from
mdp.py in d87429b0. The upstream FK license is included alongside the module.
The CPU HDF5 path additionally avoids calling CUDA synchronization.

Local qualification: 65 scoped tests passed, with two JAX-dependent tests
skipped because this test interpreter has no JAX. Actual v2 HDF5 input with
G1 kinematics matched dense references for indices, states, goals and actor
reference horizons in both GPU and mapped pinned-host residency. Native FK
was exact; adapted official FK differed by at most 1.79e-7 in the tested body
fields, with zero reward difference and identical termination decisions.
The GPU reward check was repeated with the training TF32 flags enabled.

The guard kernels, deterministic GPU implementation and baseline configuration
retain the base bytes. JAX learner changes are limited to initialization and
actor reference gathering/remapping in policy_update; cached targets and
indexed critic implementation are retained.

Remaining gates: compiled official FK under the production loader, actual
JAX actor/optimizer updates, end-to-end resume and full training regression.
This branch is not yet qualified for merging into the training baseline.
Historical allocation-layout exceptions retain exact reviewed source hashes;
this port does not grant arbitrary old checkpoints permission to resume.
The planner helpers alone do not establish automatic worker integration.

## Boundary validation correction

The first port (980b3982) clamped every imagined reference frame to the clip
where the rollout began. Its original local-reference tests used the same
incorrect clamp oracle. Those checks did not establish dense C8 learner
parity and must not be cited as such. The submitted r1 comparison was stopped
and invalidated before using its quality results.

The dense JAX scan advances f sequentially across clip boundaries. The revised
compact gather preserves this progression, globally clamps out-of-range final
indices as the dense JAX gather does, and remaps each local current frame to
its own original clip end for future-goal lookup. A real HDF5 boundary test
checks current and all future goals over all 25 rollout positions, including
a clip crossing and the final dataset boundary. Compiled FK/reward and GPU /
mapped-host HDF5 comparisons have been rerun with this corrected oracle.
Actual JAX optimizer execution remains a required cluster gate.

## Final evaluation compatibility repair

The corrected 20K compact run saved checkpoint_final.pt, but its final evaluator
used root_R[frames, 2, 2]. The lazy derived-field proxy treated that tuple as
quaternion indexing. Frame-first component indexing is now applied AFTER
reconstructing the requested frames; scalar, tensor, multidimensional tensor,
slice and static component selections are tested against the dense library.
No saved actor weights or optimizer states are changed. Recover the existing
20K checkpoint with evaluation-only execution using the same dense native
reference evaluator as the first and third runs, and record its original hash.
Do not retrain or treat failed finalization as a zero-quality result.
