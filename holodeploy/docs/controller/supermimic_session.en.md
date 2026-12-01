# SuperMimic multi-model offline session

English | [简体中文](supermimic_session.md)

The separate `run_supermimic_session.sh` entry leaves the old single-model and teleoperation programs available. A normally completed clip returns to shared joystick walking automatically. Walking uses an independent Transformer; it does not hand control to Unitree's built-in motion controller.

The default reference is the simulation-tested `arm_wave.npz`. The original dance completed model switching, but exceeded the 25° tracking-tilt acceptance bound and became unstable in final HOLD. It has not passed ground deployment acceptance. Successful switching does not establish safety for arbitrary dances or exit poses; the old launcher retains its default motion.

## Installation and startup

Deploy a Rust payload containing `supermimic_session` before installing the new entry. Copying only a shell script is insufficient.

```bash
cd ~/ws/holodeploy
install -m755 current/ops/runtime/run_supermimic_session.sh ./run_supermimic_session.sh
./run_supermimic_session.sh check transformer mlp
```

`check` runs complete read-only preflight and model checks for every initially loaded model. It does not release built-in control or start Guard/LowCmd. Existing control must be stopped safely by the onsite operator. Foreign LowCmd traffic makes complete preflight fail. Initial TensorRT builds may cost more time and memory than one model.

After verifying gantry support, the safety operator, emergency stop, and preflight:

```bash
./run_supermimic_session.sh run transformer mlp
```

An interactive terminal and `START` are required; runtime gates still apply. First hardware tests require gantry support.

## Continuous operation

1. Remote `start` stands up; `R1` enters joystick mode. Release the sticks and wait for transition completion.
2. `A` starts the selected model's clip. The first startup argument is initially selected.
3. Normal clip completion returns to joystick mode automatically. Transition forces zero velocity; release the sticks once afterward to enable walking.
4. Walk back to the center under human control.
5. Once stopped with neutral sticks, open the menu in another SSH terminal:

   ```bash
   cd ~/ws/holodeploy
   ./run_supermimic_session.sh menu
   ```

6. Enter a preloaded model such as `mlp`; Enter refreshes. `queued` only acknowledges the request queue, not successful selection. If refused, stop and retry.
7. Press remote `A` separately to restart that model's clip from frame zero. No process restart is needed.

R1 can interrupt playback into walking. Model selection requires joystick mode, neutral sticks, settled transition, and walking-policy readiness. The menu cannot start motion. Simultaneous selection and activation are refused; press A again. B uses bounded stand preparation before true HOLD; L1 damps; select / L2+R2 emergency-stops. Fault, emergency stop, and HOLD do not trigger automatic walking or playback.

Menu q / Ctrl-C exits only the menu, not the robot runtime. Follow the existing onsite stop procedure before ending the main program. `./run_supermimic_session.sh status` is read-only.

## Models and references

- Default: `transformer mlp`. Up to six distinct models can be preloaded and verified before control begins.
- Supported names: `transformer`, `mlp`, `dr_mlp`, `dr_trans`, `amp_mlp`, `amp_trans`.
- Example: `./run_supermimic_session.sh run transformer mlp dr_mlp dr_trans amp_mlp amp_trans`. Validate the same complete list on target: six primary models plus one walker need more memory.
- Selection uses only preloaded instances, with no model loading or engine building while walking.
- Each model uses its own `arm_wave.npz`. Set `SUPERMIMIC_SESSION_CLIP=<motion.npz>` before startup for another validated reference; use the same setting for check and run.
- The generated version-1 catalog is under `state/supermimic-session/catalog.*.json`. Manifest model pins and computed clip pins remain subject to full runtime validation. Do not modify catalog, models, or clips during execution.
- Startup does not kill old processes or delete old sockets. Remove a stale `state/supermimic-session.sock` manually only after confirming the previous session has ended.

## Validation scope

Implementation: [RFC 0009](../../claw/rfc/0009-supermimic-session.md). Local tests, MuJoCo, and cross-compilation do not replace target TensorRT/memory checks or physical motion acceptance. For rollback, stop the new session safely, then use `run_supermimic.sh`; never run both controllers together.
