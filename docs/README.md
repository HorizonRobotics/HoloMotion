# HoloMotion documentation

English | [简体中文](README.zh-CN.md)

Start from the [project README](../README.md). The tables below link the current user guides; each page provides an `English | 简体中文` language switch at the top.

| Workflow | Guide |
| --- | --- |
| Workstation dependencies | [Environment setup](environment_setup.md) |
| Motion preparation | [HoloSMPL](../holosmpl/README.md), [HoloRetarget](../holoretarget/README.md), [retargeting workflow](motion_retargeting.md), [file formats](./holomotion_motion_file_spec.md) |
| HoloMotion-1.5 | [Three-stage training](holomotion_1_5_training.md), [benchmark evaluation](../holomotion/scripts/evaluation/official_benchmarks.md), [deployment](../holodeploy/docs/controller/supermimic_heft.md#holomotion-15-final-policy) |
| HoloMotion-2 command following | [Training](train_motion_tracking.md), [simulation and evaluation](evaluate_motion_tracking.md), [deployment](../holodeploy/docs/controller/holomotion_v2_deploy.en.md) |
| Deployment | [HoloDeploy](../holodeploy/README.md), [deployment overview](realworld_deployment.md), [runtime user guides](../holodeploy/docs/README.en.md) |
| Boxing | [HoloBoxing](../holoboxing/README.md) |

## Language conventions and preserved originals

English pages show `English | 简体中文`; Chinese pages show `English | 简体中文`. Language links target the corresponding complete guide. Commands, identifiers, wire fields, hashes and recorded numerical results keep the same technical meaning in both versions. Follow the validation boundary stated in each guide; a translation adds no simulation or robot acceptance result.

The current user guides, component READMEs, deployment contracts and release overview have paired English and Simplified Chinese pages. The following sources retain their original language and wording:

- `AGENTS.md`, its `CLAUDE.md` symlinks and `.agents/skills/**`: canonical machine/agent workflow instructions; translating these into competing instruction files could change tool behavior.
- Third-party `SOURCE.md`, `THIRD_PARTY_NOTICES.md`, licenses and `holodeploy/rust/third_party/**`: provenance and legal originals. An unofficial translation must not replace authoritative wording.
- Protocol schemas, configuration files and source code: executable machine contracts, not prose translations. Their user-facing contract documentation is paired separately.

Developer knowledge and decisions are indexed in [HoloDeploy claw](../holodeploy/claw/CLAW.en.md). Preserved upstream history can describe components outside this HoloMotion extraction; use the current [HoloDeploy user documentation](../holodeploy/docs/README.en.md) for supported operations.

Models and motion datasets are external artifacts. Use the Hugging Face sources linked by the relevant guide and respect each source's access and redistribution terms. Do not add models, open-source motion datasets or files of 1 MB or larger to this Git repository.
