# hd-retarget: HoloRetarget in Rust

English | [简体中文](hd_retarget.zh-CN.md)

`rust/crates/hd-retarget` ports the HoloRetarget online path used by the Python sidecar. The library converts PICO `body_poses[24,7]` in Unity coordinates (`px py pz qx qy qz qw`) to `qpos[36]`: root xyz, root quaternion wxyz, and 29 G1 joints in `G1_29DOF_NAMES` order. It is a pure library: no I/O or GPU, f64 internal computation, and no per-call allocation.

```rust
let mut r = hd_retarget::Retargeter::new(&hd_retarget::RetargetConfig::default())?;
let qpos: [f32; 36] = r.retarget(&body_poses);
r.reset();
```

Call `reset()` for a new sequence, including regained tracking. It restores `q0` (pelvis height 0.793 m), clears the ground window and discards output history.

## Configuration and sidecar

`RetargetConfig` corresponds to the `holoretarget:` block in `configs/retarget/holoretarget.yaml`, using the Python `HoloRetargetConfig` keys/defaults. `use_cuda_graph` and `profile_timing` are accepted and ignored. Unsupported paths are rejected: the implementation supports `target_table: ik_match_table2`, `robot_asset: holoretarget_mjcf`, `root_seed_mode: pelvis|off` and `ground_calibration_mode: sliding_min`.

The `holodeploy-retarget-rs` binary in `hd-retarget-sidecar` is an alternative to the Python sidecar. It accepts the same YAML, with Python-only `holoretarget_root`, `warp_cache_dir` and `warp_device` accepted and ignored. It preserves the `reference_qpos` wire protocol, 50 Hz `frame_index` grid, stale/tracking/coordinate/reset rules, output checks, CLI flags and exit codes (0 normal, 3 fatal initialization, 1 crash). Status values are `warming`, `ready`, `streaming`, `stale`, `error` and `stopped`, with `backend: rust`.

```bash
cd rust
cargo build --release -p hd-retarget-sidecar
./target/release/holodeploy-retarget-rs --config ../configs/retarget/holoretarget.yaml
./target/release/holodeploy-retarget-rs --warmup-only
```

The warmup self-check makes 100 calls on a synthetic standing skeleton. The orchestrated runtime still defaults to `HOLODEPLOY_RETARGET_IMPL=python`; select Rust explicitly with `HOLODEPLOY_RETARGET_IMPL=rust`. `HOLODEPLOY_RETARGET_BIN` overrides `$HOLODEPLOY_BIN_DIR/holodeploy-retarget-rs`. Build, payload and `ensure` steps must include the selected binary. Do not change the default based only on a workstation test; check the target-device path first.

The library embeds byte-identical `g1_mocap_29dof.xml` and `smplx_to_g1.json` from `assets/retarget/holoretarget/`; see its `SOURCE.md` for hashes. `asset_root` loads the same directory layout from disk instead. Robot assets remain subject to the original source terms.

## Algorithm: one call

The Python production target path is `holoretarget/_gpu_targets.py`, and the IK reference is Newton 1.0 `newton/_src/sim/ik/`. CPU target helpers in `_engine_impl.py` use a different joint-frame convention and are not this implementation's reference.

1. **Targets (`targets.rs`).** Each joint uses `q = normalize(Rx(+90) * normalize(q_pico) * Ry(180))` and `p = (x, -z, y)`. Sixteen nonzero-weight targets from `ik_match_table2` use `p_t = (p_h - p_pelvis) * scale_h + p_pelvis * scale_pelvis + rotate(u_t, offset_t)` and `u_t = normalize(q_h * rot_offset_t)`. Scales are 0.9 for pelvis/torso/legs, 0.8 for arms, and 1.0 when absent (hands).
2. **Ground and seed.** A ring buffer keeps the last 50 per-frame minimum target heights (`ground_target_scope: all`). `offset = ground_height - min(window)` is added to position targets and the root seed. It may be negative (`ground_lift_only: false`). With root seed `pelvis`, every call sets the free base to the pelvis target while the 29 hinges keep the previous projected output as a warm start.
3. **IK (`ik.rs`).** The MJCF model has 38 bodies (one free, 29 hinge, eight fixed), 36 coordinates and 35 DOFs. Newton `IKOptimizerLM` uses an analytic Jacobian. The 125 residuals comprise 16×3 `w_p (target - p_link)`, 14×3 sign-canonicalized `w_r axis_angle(q_link * q_target^-1)` and 35 joint-limit rows `w_l (max(0, q-hi) + max(0, lo-q))`, with `w_l = joint_limit_weight = 8`.
4. **Jacobian and solve.** World-frame motion subspaces give position rows `-w_p (v + w x p)`, rotation rows `w_r w`, and limit rows `+-w_l` when `q >= hi` / `q <= lo`; only ancestor DOFs are nonzero. The single LM step resets `lambda = 0.1` each call, solves `(J^T J + lambda I) d = -J^T r` by Cholesky and integrates `q' = integrate(q, 0.75 d)`. For the free joint, `p += 0.75 (v + w x p)` and `r = normalize(r + 0.75 * 0.5 (w,0) r)`. Accept only when `(cost - cost') / (0.5 d.(lambda d - J^T r) + 1e-8) >= 1e-3`, with `cost = sum r^2`; otherwise retain the seed.
5. **Pack (`pack.rs`).** Choose each hinge's 2π branch within limits nearest the previous output (limit midpoint on the first frame), clamp, enforce `max_joint_step = 0.5` rad per call, and clamp again. Write the result back as the warm start. Normalize root quaternion, preserve its sign continuity and output wxyz.

## Validation and numerical limits

Library parity tests are `cargo test -p hd-retarget`; sidecar state, golden wire and ZMQ tests are `cargo test -p hd-retarget-sidecar`. Runtime orchestration tests include `python/tests/test_runtime_orchestration.py -k rust`. Golden-generation and replay checks require their explicitly supplied source assets/fixtures; they are not robot tests.

The preserved design record retains exact 2026-10-15 measurement tables and the original experiment plan. On its normal stand/wave/squat input, recorded free-running joint error was at most `9.6e-5` rad against a `5e-4` tolerance. These historical measurements are tied to their source revisions, inputs and hardware; they are not new acceptance results.

Projection puts joints exactly at limits. The limit Jacobian then adds `w_l² = 64` damping at a limit, while a state `1e-6` inside receives none. Warm starts and `max_joint_step` can amplify small differences on adversarial noisy input. The preserved stress scenario drifted by approximately 0.29 rad even when the GPU implementation was compared against itself with `1e-6` input noise. Stage-wise checks and free-running checks answer different questions; do not silently change this behavior to pass parity.

## Comparing Python and Rust

`scripts/retarget_ab.py` writes `--out/report.json` and exits 0 for PASS, 1 for FAIL, 2 for setup errors. `scripts/retarget_ab_ns.sh` provides the workstation harness.

- **Replay** passes recorded skeleton frames through both implementations with the same call order, resetting at the start and after tracking loss or gaps over `stale_timeout_s`. Joint acceptance: p99 ≤ `1e-3` rad and max ≤ `1e-2` rad (or ≤2× Python with `1e-6` input noise on chaotic stretches), root ≤1 mm, all outputs finite.
- **Live shadow** records a primary on PUB 6002 and a passive shadow on SUB 6003/PUB 6102, comparing by skeleton frame. Independent 50 Hz phases produce different warm-start histories, including for two copies of the same implementation. Hard checks require both streams, no NaN, matching `frame_index` run structure within ±1, and Rust IK p99 <1 ms. Joint p99/mean must be ≤3× a same-implementation baseline (`--baseline`, floors 0.05/`1e-3` rad); without a baseline, p99 must be ≤0.15 rad.

Switching the actuating reference path is a separate robot operation requiring the repository's immediate on-site confirmation and safety checks. The Python sidecar remains installed; roll back with `HOLODEPLOY_RETARGET_IMPL=python` or unset the override. A passive shadow and an actuating switch must be reported as separate validation stages.
