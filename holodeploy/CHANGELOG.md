# Changelog

English | [简体中文](CHANGELOG.zh-CN.md)

This file describes the HoloMotion-only extraction in this repository. The preserved upstream changelog records earlier upstream releases; those releases do not define this extraction's feature set or robot acceptance.

## [0.2.0] — Unreleased HoloMotion extraction

### Runtime and models

- The deployment implementation lives at repository-root `holodeploy/`, with the G1 29-DoF body runtime, independent guard, Unitree HAL and workstation MuJoCo path.
- HoloMotion v2.0 uses the link-policy deployment path. The retained v1.4.1 controller is separately documented for reference and simulation.
- The SuperMimic HEFT adapter has a source-hash-checked export path, model/reference checks and a matching training recipe. See the [controller guide](docs/controller/holomotion_1_5_deployment.md) for the exact reference artifacts and validation scope.
- Offline clips and the Operator XR → HoloRetarget → reference-window path are documented for the current runtime. Runtime state recording is distinct from historical collection/replay services.

### Documentation and artifacts

- Current user documentation provides English and Simplified Chinese pages with the `English | 简体中文` switch.
- Model weights, checkpoints and motion datasets remain outside Git. Dataset sources are linked through Hugging Face; model identity is pinned by hashes in the applicable manifest/configuration.
- Historical evidence and third-party notices keep their original wording and scope. See the [documentation index](../docs/README.md) for translation coverage and preserved originals.

### Safety and validation

Guard, watchdog, activation and emergency-stop requirements remain part of the runtime contract. Static checks, CPU inference, MuJoCo, target-device checks and physical robot acceptance are separate stages. Use the current [deployment guide](docs/controller/holomotion_v2_deploy.en.md) and per-model documentation; this changelog adds no new acceptance claim.
