English | [简体中文](quickstart.md)

# Workstation simulation and HoloMotion-2 deployment entrypoints

This page describes the HoloMotion-2 body deployment migrated into `holodeploy`. The default robot is the no-backpack, 29-DoF G1. Use a workstation for configuration checks and MuJoCo simulation; Orin JP5 has a separate build, synchronization and session workflow.

## 1. Prepare the workstation

Run these commands from `holodeploy` in the HoloMotion repository. A working Rust/Cargo installation, C/C++ build tools, `uv` and Python 3.10 are required. The default native build also depends on Unitree SDK2 and the repository's Operator XR source; see [Rust runtime](rust.md). Build binaries and Python extensions on the intended platform.

```bash
cd <HoloMotion>/holodeploy
cp ops/makefiles/Makefile.workspace Makefile
make setup
make rust-build
make rust-py
export HOLODEPLOY_RS_BIN="$PWD/rust/target/release/holodeploy-rs"
```

`Makefile` is a local entrypoint; review any existing customization before replacing it. `make setup` creates the deployment development `.venv`; training has its own environment setup. `make rust-build` builds the retained native programs; `make rust-py` builds the Rust extension required by MuJoCo. Rebuild that extension after Rust source changes so validation exercises the current code. Setting `HOLODEPLOY_RS_BIN` explicitly prevents check commands from selecting an older installed native executable.

## 2. Models and offline references

Model weights stay outside Git. Prepare the HoloMotion-2 ONNX matching the SHA256 pinned by the current configuration, then link it into the deployment directory:

```bash
HOLOMOTION_V2_MODEL=/absolute/path/model_10500.onnx make models
```

`make models` prints `skip` for a missing source; successful command completion does not establish model availability. Continue with the model check. The script uses fixed pins; renaming a different re-exported model does not satisfy them. See [models/README.md](../models/README.md) for paths.

The simulation profile uses 50 Hz motion NPZ and defaults to `~/holodeploy_data/holomotion_clips/arm_wave.npz`. Generate software-check references with the existing tool:

```bash
.venv/bin/python scripts/holomotion_make_clip.py
```

These synthetic standing/waving references do not establish motion safety for an arbitrary model or real robot. Select custom motion with `HOLOMOTION_CLIP`; check joint order, coordinates, FPS, amplitude and continuity first.

## 3. No-action checks

```bash
.venv/bin/holodeploy validate configs/profiles/sim_holomotion_v2.yaml
.venv/bin/holodeploy model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2.yaml
```

HoloMotion-2 checks forward to the native Rust CLI; they do not use the frozen Python controller registry. `validate` checks configuration composition; `model-check` checks the model and inference; `preflight` checks the selected profile's prerequisites and clip. Each establishes a different property, and none establishes real-robot acceptance.

## 4. MuJoCo simulation

```bash
make sim-smoke
HOLODEPLOY_VIEWER=true HOLODEPLOY_REALTIME=true make sim
```

Both commands default to `sim_holomotion_v2.yaml`. This profile automatically performs standup and activation inside simulation; preserve its simulation HAL. `make sim-smoke` is an 11-second headless check. Use an explicit duration and relevant scenario to observe longer runs and stopping transitions. A fault-free log does not establish that the robot remained upright.

The HoloMotion-1 (release 1.4.1) no-payload reference profile is retained; see its [controller guide](controller/holomotion_v141.md). Its model, observations and experimental results do not establish HoloMotion-2 acceptance.

## 5. Orin JP5 robot deployment

- [Deployment from scratch](controller/holomotion_v2_deploy_from_scratch.en.md): device preparation, builds, synchronization and installation.
- [HoloMotion-2 body deployment](controller/holomotion_v2_deploy.en.md): preflight, model/FK, state transitions and acceptance boundaries.
- [Orin body runtime](controller/holomotion_orchestration.md): sessions, processes and stopping order.

The workstation's `Makefile.workspace` and robot deployment directory's `Makefile.operator-holomotion-g1` provide different entrypoints. `make prepare` performs no-action preparation; `make run` / `make record` are real-robot entrypoints requiring on-site confirmation and START. `record` adds runtime state episodes; `start` aliases `run`.

Releasing control can remove the factory controller's active support. Start only after on-site confirmation of the gantry/support, emergency stop, control ownership, matching model and reference, and successful applicable checks. This documentation update runs no simulation or robot motion and adds no acceptance claim.
