# holodeploy agent instructions

`AGENTS.md` is canonical; `CLAUDE.md` is a symlink to it.

Project knowledge and reusable workflows: [claw/CLAW.md](claw/CLAW.md).
Read it for architecture, RFC decisions, Agent SOPs, lessons and tasks.

## Safety rules (non-negotiable)

- Never run a command that can actuate a real robot (`holodeploy run` /
  `holodeploy-rs run` / `holodeploy-guard run` on a non-sim, non-shadow profile,
  `make real*`, `make remote-start`) without explicit user confirmation
  immediately before. `preflight`, `model-check`, shadow profiles and DDS on `lo`
  are safe.
- Never weaken the guard (`rust/crates/hd-guard`), the HAL writer watchdog /
  remote e-stop (`hd-hal-unitree/src/watchdog.rs`) or their timeouts to make
  something work.
- Never weaken `runtime/safety.py`, the FSM activation gate, `--confirm-real`,
  `ops/scripts/authorize.sh` or `require_pinned_sha256` to make something work.
- Distinguish static checks, simulation results and real-robot results when reporting.
- Never commit, push or tag without explicit user confirmation.

## Conventions

- Joint vectors in robot order (`RobotSpec.joint_names`); quaternions wxyz.
- Controllers never talk to transports; HALs never make control decisions.
- Unknown observation terms / layout mismatches must raise, never silently pad.
- Contract changes (`contracts/`) require a version bump and codec/test updates.
- Real-robot model weights are not committed; pin their sha256 in configs.

## Checks

```bash
.venv/bin/python -m pytest -q python/tests # model/sim tests skip without weights
.venv/bin/ruff check python
holodeploy model-check configs/controllers/<ctrl>.yaml
```
