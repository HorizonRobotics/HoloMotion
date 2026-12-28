# HoloMotion Documentation

English | [简体中文](README.zh-CN.md)

Start from the [project README](../README.md). Run commands from the HoloMotion repository root unless a guide states otherwise.
HoloMotion-1.5, HoloMotion-2 v2.0 (PPO / IsaacLab), and HoloMotion-2 v2.1 (Prior6 + Flow / MJLab) use distinct environments,
checkpoint formats, and ONNX interfaces; follow the section for your target version.

## Workflows & Guides

| Workflow | Guide |
| --- | --- |
| Source & config architecture | [Source layout](source_layout.md), [configuration layout](../holomotion/config/README.md) |
| Motion preparation | [HoloSMPL](../holosmpl/README.md), [HoloRetarget](../holoretarget/README.md), [retargeting workflow](motion_retargeting.md), [file formats](holomotion_motion_file_spec.md) |
| HoloMotion-2 v2.1 (Prior6 + Flow, MJLab) | [Pretrained models](v2.1/models.md), [Environment](v2.1/environment.md), [data](v2.1/data.md), [BC / DAgger / RL training](v2.1/training.md), [HumanTracker & Flow5 ONNX](v2.1/evaluation.md), [deployment](v2.1/deployment.md) |
| HoloMotion-2 v2.0 (PPO, IsaacLab) | [Environment setup](environment_setup.md), [training](train_motion_tracking.md), [simulation & evaluation](evaluate_motion_tracking.md), [sim2sim](mujoco_sim2sim.md), [HoloDeploy guide](../holodeploy/docs/controller/holomotion_v2_deploy.en.md) |
| HoloMotion-1.5 | [Three-stage training](holomotion_1_5_training.md), [benchmark evaluation](../holomotion/scripts/evaluation/official_benchmarks.md), [deployment](../holodeploy/docs/controller/holomotion_1_5_deployment.md) |
| Deployment runtime | [HoloDeploy](../holodeploy/README.md), [deployment overview](realworld_deployment.md), [runtime user guides](../holodeploy/docs/README.en.md) |
| Boxing | [HoloBoxing](../holoboxing/README.md) |
| Maintainers | [Public-release checks](open_source_release_check.md) |

## Language conventions and preserved originals

English pages show `English | 简体中文`; Chinese pages show `English | 简体中文` where paired translations exist (the dedicated `docs/v2.1/` guides are currently in English). Commands, identifiers, wire fields, hashes and recorded numerical results keep the same technical meaning across languages. Follow the validation boundary stated in each guide; a translation adds no simulation or robot acceptance result.

- `AGENTS.md`, its `CLAUDE.md` symlinks and `.agents/skills/**`: canonical machine/agent workflow instructions; translating these into competing instruction files could change tool behavior.
- Third-party `SOURCE.md`, `THIRD_PARTY_NOTICES.md`, licenses and `holodeploy/rust/third_party/**`: provenance and legal originals. An unofficial translation must not replace authoritative wording.
- Protocol schemas, configuration files and source code: executable machine contracts, not prose translations. Their user-facing contract documentation is paired separately.

For supported deployment workflows and contracts, see the [HoloDeploy user documentation](../holodeploy/docs/README.en.md) and [contracts](../holodeploy/contracts/README.md).

Models and motion datasets are external artifacts. Use the Hugging Face sources linked by the relevant guide and respect each source's access and redistribution terms. Do not add models, open-source motion datasets or files of 1 MB or larger to this Git repository.
