# HoloDeploy: HoloMotion Models

English | [简体中文](realworld_deployment.zh-CN.md)

The deployment implementation is in the repository-root [holodeploy/](../holodeploy/README.md).
It provides the G1 29-DoF runtime, reference sources, controller checks, guard,
workstation simulation and Orin deployment workflows.

- **HoloMotion-1.5:** use the [1,024-expert model export and check guide](../holodeploy/docs/controller/holomotion_1_5_deployment.md).
- **HoloMotion-2 (v2.0 PPO):** start with the [workstation quickstart](../holodeploy/docs/quickstart.en.md),
  then the [English HoloMotion-2 guide](../holodeploy/docs/controller/holomotion_v2_deploy.en.md)
  or [中文部署指南](../holodeploy/docs/controller/holomotion_v2_deploy.md).
- **HoloMotion-2 (v2.1 Prior6 + Flow):** see [v2.1 Real-World Deployment](v2.1/deployment.md) for the Flow5 ONNX interface boundary and deployment status.
- **Live teleoperation:** follow the [Orin process and reference guide](../holodeploy/docs/controller/holomotion_orchestration.md).

Keep models, checkpoints and motion datasets outside Git. Use the hashes
from the matching manifest. Complete the documented no-action checks and
simulation before target-device validation.
