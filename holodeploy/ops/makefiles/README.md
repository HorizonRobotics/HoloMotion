# Deployment Makefiles

English | [简体中文](README.zh-CN.md)

This deployment supports HoloMotion v2 body control and VR. Historical documents may
describe combinations outside the current HoloMotion scope.
Current instructions: [v2 deployment](../../docs/controller/holomotion_v2_deploy.md).

| Location | Template | Entry points |
| --- | --- | --- |
| Workstation checkout | `Makefile.workspace` | `rust-build`, `rust-py`, `sim`, `preflight`, `orin-jp5-cross`, `orin-sync` |
| Orin base beside `current` | `Makefile.operator-holomotion-g1` | `prepare`, `policy-check`, `retarget-check`, `run`, `record`, `status`, `stop` |

```bash
cp ops/makefiles/Makefile.workspace Makefile
# On the Orin deployment host:
cd ~/ws/holodeploy
cp current/ops/makefiles/Makefile.operator-holomotion-g1 Makefile
```

Update previously copied Makefiles: changing a template does not change an existing user-owned copy.
`common.mk` resolves the immutable active payload; `orin-jp5.mk` exposes supported body actions.
`run`/`record` require interactive START and the normal guard/preflight/ownership gates.
`record` means runtime state episodes, not the removed external camera collector.
`start` aliases `run`; preparation defaults to `MODE=run`.
Legacy `Makefile.replay-holomotion-g1` refuses explicitly; use an offline v2 clip profile instead.
