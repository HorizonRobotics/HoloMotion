English | [简体中文](holoretarget_sidecar.zh-CN.md)

# HoloRetarget reference sidecar

The sidecar converts raw PICO skeletons into 50 Hz G1 `reference_qpos`. Current HoloMotion body deployment supports the Rust CPU solver `holodeploy-retarget-rs` and the retained Python GPU implementation `python -m holodeploy.retarget`. Select the deployed implementation explicitly; solver availability alone does not establish target or robot acceptance.

```text
Operator XR worker PUB :6003 body_poses
  -> sidecar SUB connect -> IK / sequence state at 50 Hz
  -> sidecar PUB :6002 reference_qpos
  -> operator/zmq_reference consumer -> HoloMotion controller
```

Rust implementation: `rust/crates/hd-retarget` and `hd-retarget-sidecar`; architecture: [Rust retargeting](../../claw/architecture/hd_retarget.md). Python implementation: `python/holodeploy/retarget/` (`wire.py`, `sidecar.py`, `backend.py`, `synth.py`, `cli.py`). Shared configuration: `configs/retarget/holoretarget.yaml`. Tools include `scripts/replay_skeleton.py`, `make_skeleton_fixture.py`, `retarget_bench.py` and `retarget_ab.py`.

## Input contract

Both streams use topic bytes + a 1280-byte NUL-padded JSON header + little-endian arrays in field order. The header declares version 1, endian `le`, count and field name/dtype/shape; supported scalar encodings include `f32`, `f64`, `i32`, `i64`, `u8`, `bool`.

Skeleton SUB connects to `tcp://127.0.0.1:6003`, topic `body_poses`, CONFLATE (latest wins).

| Field | Type/shape | Meaning |
| --- | --- | --- |
| `body_poses` | f32 `[24,7]` | PICO/SMPL order, xyz metres + **xyzw**; raw right-handed y-up SDK pose |
| `frame_seq` | i64 `[1]` or scalar | Required sender sample sequence; a changed sequence identifies a new sample |
| `sample_t_ns` | i64 `[1]` | Sample time, telemetry |
| `mono_ns` | i64 `[1]` | Same-host CLOCK_MONOTONIC receipt/sample time used for age; zero falls back to local receipt |
| `coordinate_space` | u8 `[1]` | 0 godot_world, 1 openxr_stage, 2 xr_origin; accepted set is configurable; changes reset the sequence |
| `tracking_valid` | u8 `[1]` or bool | Zero immediately stops output |
| `grip_left`, `grip_right` | f32 `[1]` | Optional; ignored by IK |

The PICO adapter maps position `(x,y,z) -> (x,-z,y)` and orientation `Rx(+90°)*q` into z-up. It does not expect an upstream conversion. Wrong topic/header/sizes, trailing bytes, missing poses/sequence, wrong shapes, NaN/Inf, absolute position over 100 m, zero quaternion and unknown coordinate space are rejected and counted `bad`. Pose validity is not checked for a tracking-invalid heartbeat.

## Output contract

Reference PUB binds `tcp://127.0.0.1:6002`, topic `reference_qpos`. The packet matches the decoder in `hd-app/src/zmq_reference.rs` and the independent golden fixture `python/tests/fixtures/retarget/reference_qpos_golden.bin`.

| Field | Type/shape | Meaning |
| --- | --- | --- |
| `reference_qpos` | f32 `[36]` | Root xyz metres, normalized hemisphere-continuous **wxyz**, 29 joint angles in G1 robot/URDF order (`UNITREE_G1_29DOF_NAMES`) |
| `frame_index` | i64 `[1]` | 50 Hz slot, advances even when no packet is published |
| `timestamp_realtime` | f64 `[1]` | Publication `time.time()` |
| `timestamp_monotonic` | f64 `[1]` | Publication monotonic time |
| `retarget_ms` | f64 `[1]` | IK call duration |
| `source_frame_seq` | i64 `[1]` | Input skeleton sequence used |
| `source_age_ms` | f64 `[1]` | Skeleton age at this tick |

## Timing and sequence rules

- Tick k targets `t0+k/50 s`, with `frame_index=k`. Overrun beyond one period skips to the current slot (`skipped_slots`), preserving the wall-clock grid.
- Newest-wins retargeting uses the newest valid skeleton at each tick. It decimates faster input rather than inventing extra hardware samples.
- Rust `interp_delay_ms>0` (configured default 30 ms) instead interpolates bracketing skeletons at now minus that delay on a fitted `frame_seq` clock. The fit uses the lower arrival envelope over two seconds. It uses newest-wins before 16 samples or when a bracket is late. The 72 Hz index assumption must match actual source cadence; receive rate does not establish sample rate. Count: `interpolated`.
- With `rerun_on_repeat: true`, rerun IK when no new skeleton arrives. The retained HoloRetarget defaults use one Newton iteration and a 0.5 rad joint-step limit; repeated solves continue convergence. Ground calibration uses a sliding minimum over 50 calls. False repeats the last qpos without a new solve.
- Age is now minus same-host `mono_ns` when it yields a plausible 0…60 s value; otherwise use time since the latest new sequence. Age above `stale_timeout_s` (0.2 s), invalid tracking or an unaccepted coordinate space stops publication. Slots keep advancing. A sufficient recovery gap causes the consumer to rebuild its 13-frame window; source staleness separately freezes HoloMotion.
- Startup and the first usable skeleton after a stop call `reset_sequence()` before solving. Ground calibration, step limiting and root-quaternion continuity restart from live data.
- Never publish non-finite/malformed qpos. Count `nonfinite`, reset sequence, and drop root quaternion norm errors above 0.05. IK errors increment `retarget_errors` with rate-limited logs. Root height outside `[0.3,1.3]` m or joint limits outside configured tolerance increments `root_z_out` / `limit_out`; those diagnostic checks do not change runtime guard limits.
- Every five seconds, log state, published/ticks, rx/new/bad, errors, resets, IK p50/max and CPU. `--stats-json` writes counters, latency, CPU and startup timing on exit.

## Running without robot actuation

After building the Rust runtime, from `holodeploy`:

```bash
rust/target/release/holodeploy-retarget-rs --warmup-only
rust/target/release/holodeploy-retarget-rs --config configs/retarget/holoretarget.yaml
```

`--fake-backend` is an IK-free software fixture. Shared endpoint/rate options are `--skeleton-endpoint`, `--reference-endpoint`, `--rate-hz`, `--stale-timeout-s`, `--duration`, `--status-file` and `--stats-json`. Rust accepts and ignores Python-only `--holoretarget-root` / `--warp-cache-dir`.

Deterministic offline Rust replay opens no sockets:

```bash
rust/target/release/holodeploy-retarget-rs --replay /path/to/skeleton.npz --replay-out /path/to/reference.npz
```

Input is `body_poses` `[N,24,7]`, with optional reset `[N]`; output contains `qpos` `[N,36]`, `retarget_us` and `accepted`. Keep recordings and replay outputs outside Git.

The Python implementation requires its separate `.venv-retarget`, compatible NumPy/Warp/Newton dependencies and HoloRetarget package/assets. `HOLORETARGET_ROOT` names the directory **containing** `holoretarget/`; `holoretarget.asset_root` may override assets. It defaults to its package's `assets`. Runtime dependencies include numpy, pyzmq, PyYAML, warp-lang, newton, newton-actuators, trimesh and scipy. Select versions for the target platform using the [Orin installation guide](../controller/holomotion_v2_deploy_from_scratch.en.md); historical workstation wheels do not establish JP5 compatibility.

```bash
HOLORETARGET_ROOT=/path/to/parent .venv-retarget/bin/python -m holodeploy.retarget --warmup-only
HOLORETARGET_ROOT=/path/to/parent .venv-retarget/bin/python -m holodeploy.retarget --config configs/retarget/holoretarget.yaml
```

HoloRetarget source is an external dependency with Apache-2.0 LICENSE/NOTICE; G1 MJCF/meshes retain their Unitree BSD-3-Clause notices. Preserve those notices when preparing local installation assets. No SMPL body model is needed for PICO input. Kernel compilation happens before socket readiness; prewarm on the target after dependency/source changes. Keep dependencies and large asset bundles outside this repository.

## Status and process management

Status JSON is atomically replaced on state changes and every second. `--status-file` overrides its path; the runtime uses `<HOLODEPLOY_STATE_DIR>/retarget.status.json`. Standalone default is `$XDG_RUNTIME_DIR/holodeploy/retarget.status.json`, falling back to `/tmp/holodeploy-<uid>/retarget.status.json`.

| State | Meaning |
| --- | --- |
| `warming` | Config/solver/kernel load and warmup; detail reports the step |
| `ready` | Warmup complete and sockets bound; no usable skeleton required yet |
| `streaming` | Publishing references |
| `stale` | Publication stopped; detail identifies stale/invalid tracking/space |
| `error` | Fatal initialization error; exit 3 |
| `stopped` | Clean exit |

Fields include pid, state/detail, updated realtime/monotonic, start time, frame index, last IK latency, recent p50/max (250 solves), counters, endpoints and startup duration. Exit codes: 0 clean SIGTERM/SIGINT/duration, 3 initialization error, 1 unexpected crash. SIGTERM stops at the next tick and closes sockets, including safe interruption of warmup.

The body runtime starts a sidecar for explicit enabled retarget configuration or an Operator HoloMotion source. `HOLODEPLOY_RETARGET=on|off` overrides selection; `HOLODEPLOY_RETARGET_IMPL=python|rust` chooses implementation (shell default `python`; deployed session/environment may select Rust). `HOLODEPLOY_RETARGET_BIN` overrides the Rust executable. Python uses `HOLODEPLOY_RETARGET_PY` and `HOLORETARGET_ROOT`.

Startup order is applicable preflight, sidecar readiness, guard, then policy. `HOLODEPLOY_RETARGET_READY_TIMEOUT_S` defaults to 150 s; timeout/initialization failure stops startup before guard/policy launch. Crash restarts use 1,2,4… s backoff capped at `HOLODEPLOY_RETARGET_BACKOFF_MAX_S` (30), at most `HOLODEPLOY_RETARGET_MAX_RESTARTS` (5) within `HOLODEPLOY_RETARGET_RESTART_WINDOW_S` (60 s). Exhaustion reports `retarget=failed` and a failing runtime exit status. Reference loss remains subject to the chosen controller/source freeze/KEEP/HOLD behavior; restarting IK never bypasses those gates.

Stopping cleans up policy, guard and sidecar in order after the operator makes the physical robot safe. `stop-owned` verifies PID identity. Logs are in the session's `retarget.log`. Do not start a standalone user service alongside the orchestrated sidecar: both would bind :6002. See [Orin body runtime](../controller/holomotion_orchestration.md) for authorization and control-release ordering.

## Fixtures and verification

`python/tests/fixtures/retarget/stand_wave_squat_72hz.npz` is synthetic: 540 frames, 7.5 s at 72 Hz, about 116 kB. It covers A-pose stand, arm wave, shallow squat and torso turn with generic adult bone lengths; it contains no licensed motion dataset. Its joint-frame conversion was checked against HoloSMPL using the same skeleton (maximum difference 2.4e-7). Synthetic fixture timing does not certify a real headset's sampling cadence. Source datasets and model assets must follow their own licensing and distribution rules.

```bash
make test
HOLORETARGET_ROOT=/path/to/parent .venv-retarget/bin/python -m pytest -q python/tests/test_retarget_sidecar.py
```

Python tests check golden bytes/independent decoding, packing equality, round trips/rejections, config, freshness, sequence reset/repeated solves, stale stop/recovery, sender-clock age, invalid tracking/space, non-finite output, IK exceptions and loopback replay. GPU tests skip when HoloRetarget/Warp CUDA is unavailable. Rust solver/replay checks use the retained crate tests and `scripts/retarget_ab.py` for same-input comparisons. Software, GPU-loopback, target timing and user-confirmed robot results must be reported separately; historical timings from another platform are not current-device acceptance.
