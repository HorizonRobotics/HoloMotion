English | [简体中文](README.zh-CN.md)

<div align="center">

<img src="assets/media/holomotion_logo_text.jpg" alt="HoloMotion Logo" width="600"/>

[![HoloMotion-1 Homepage](https://img.shields.io/badge/HoloMotion--1-Homepage-006CFF?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik04IDEgMSA3aDJ2N2g0VjloMnY1aDRWN2gyeiIvPjwvc3ZnPg%3D%3D)](https://horizonrobotics.github.io/robot_lab/holomotion/)
[![HuggingFace](https://img.shields.io/badge/-HuggingFace-3B4252?style=flat&logo=huggingface&logoColor=)](https://huggingface.co/collections/HorizonRobotics/holomotion)
[![Docker Hub](https://img.shields.io/badge/Docker_Hub-2496ED?style=flat&logo=docker&logoColor=white)](https://hub.docker.com/r/horizonrobotics/holomotion/tags)
[![Bilibili](https://img.shields.io/badge/Bilibili-FB7299?logo=bilibili&logoColor=white)](https://space.bilibili.com/650643249)

[![HoloMotion-1 arXiv](https://img.shields.io/badge/HoloMotion--1-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.15336)
[![HoloMotion-1.5 arXiv](https://img.shields.io/badge/HoloMotion--1.5-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.39976)
[![HoloMotion-2 technical report (PDF)](https://img.shields.io/badge/HoloMotion--2-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf)
[![HoloBoxing arXiv](https://img.shields.io/badge/HoloBoxing-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.32909)

</div>

# Latest News

- [2026.12.1] The updated [**HoloMotion-2** technical report](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf) presents a single policy for single-point, multi-point, and full-body control, with a SuperMimic-based training implementation coming soon.

- [2026.11.30] **[HoloMotion-1.5](https://arxiv.org/abs/2611.39976)** pairs SuperMimic-inspired updates with a new three-stage recipe to train a 0.4B sparse MoE Transformer for humanoid motion tracking on **10,000+ hours of motion data** in **under 100 GPU-hours**.

- [2026.10.22] The [H-bot Competition](https://hbot-competition.horizon.auto/) is open! [**HoloBoxing**](https://arxiv.org/abs/2610.32909) learns boxing with about **7 minutes of additional single-GPU training** above frozen HoloMotion; see the [Track 2 tutorial](holoboxing/README.md).


# Why HoloMotion?

## Scales Toward 4-Any Humanoid Control

**HoloMotion-1.5** builds on the HoloMotion-1 whole-body motion tracker to train on a larger motion catalog with less compute. **HoloMotion-2** targets sparse-to-whole-body command following and teleoperation. Each section below links to the model and workflow for that use case.

<p align="center">
  <img src="assets/media/holomotion_roadmap.jpg" alt="HoloMotion 4-Any roadmap" width="100%">
</p>

| Version | Target Capability | Status | Focus |
| --- | --- | --- | --- |
| **HoloMotion-1** | Any Pose | ✅ Released | Scale motion tracking with large pretrained models, fast inference, and generalization to unseen motions and real robots. |
| **HoloMotion-2** | Any Command | 🚀 Preview | Unify sparse-to-whole-body commands in one policy, with an SMPL interface for cross-modal extensions. |
| **v3** | Any Embodiment | 🧭 Planned | Generalize motion and command following across humanoids with different morphologies and actuation. |
| **v4** | Any Terrain | 🧭 Planned | Adapt whole-body control to uneven and dynamic terrain, maintaining balance and coordinated motion in complex environments. |

### HoloMotion-1: Larger, Faster and Stronger as a Motion Tracker

HoloMotion-1 uses a reference-conditioned MoE Transformer to track diverse human motions on humanoid robots.

- **Larger:** Up to 0.4B parameters trained on 2,000+ hours of motion, combining video-derived data with motion capture.
- <a name="holomotion-15"></a>**Faster:** Sequence-level training and KV-cache inference support efficient learning and real-time control. A three-stage recipe trains a shared generalist, learns residual specialists in parallel, and fits a global router and residual gate. At inference, each step runs the shared expert and two selected specialists.
- **Stronger:** The tracker generalizes to unseen motions and transfers to real robots without task-specific fine-tuning, as documented in the [HoloMotion-1 Technical Report](https://arxiv.org/abs/2605.15336). The three-stage policy reaches **90.36% success** on held-out HumanTracker, with full-motion XY-aligned errors of **25.88 mm** on LAFAN1 and **17.66 mm** on BONES-SEED.

[Training](docs/holomotion_1_5_training.md) · [Evaluation](holomotion/scripts/evaluation/official_benchmarks.md) · [HoloDeploy](holodeploy/docs/controller/supermimic_heft.md#holomotion-15-final-policy)

<p align="center">
  <img src="assets/media/holomotion-1.5-overview.png" alt="HoloMotion-1.5 stagewise training and sparse Transformer inference" width="100%">
</p>

### HoloMotion-2

- **One policy, multiple command modes:** Pelvis-1 and Keypoint-5 (pelvis, wrists, and ankles) use the same model with selectable control-point masks.
- **Cross-modal extensibility through SMPL:** The shared SMPL interface is designed to simplify integration of external text-to-motion and music-to-motion models; these adapters are not yet included.
- **Live teleoperation:** Initial 1-point and 5-point PICO VR trials have been completed on G1.
- **HoloBoxing:** A high-level boxing policy sends five-point targets to a frozen HoloMotion-2 controller for whole-body execution. [Competition and local evaluation guide](holoboxing/README.md)

HoloMotion-2 is in release preparation; real-robot gait and tracking quality are still being refined, especially for pelvis-only control. Validation coverage varies across modes.

[Technical report (PDF)](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf) · [Pretrained checkpoint](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.0.0) · [Training and fine-tuning](docs/train_motion_tracking.md) · [Simulation and evaluation](docs/evaluate_motion_tracking.md) · [HoloMotion-2 deployment](holodeploy/docs/controller/holomotion_v2_deploy.en.md)

<p align="center">
  <img src="assets/media/holomotion-2-framework.png" alt="HoloMotion-2 framework with dense-to-sparse flow distillation and differentiable world-model policy optimization" width="100%">
</p>

## One End-to-End Framework: From Motion Data to Robot Control

<p align="center">
  <img src="assets/media/holomotion-workflow.png" alt="HoloMotion workflow showing preparation of robot references, asynchronous data streaming during training, and separate benchmark evaluation and HoloDeploy paths" width="100%">
</p>

Motion conversion and retargeting provide a common robot-reference format for the workflows above.

### Unifies Diverse Motion Sources

[HoloSMPL](holosmpl/README.md) standardizes VR, inertial, optical, and vision capture into a shared representation. [HoloRetarget](docs/motion_retargeting.md) converts these motions into robot references for data generation and live teleoperation.

<p align="center">
  <img src="assets/media/holomotion-1.5-motion-sources.png" alt="HoloMotion-1.5 motion catalog, with hours and capture examples for all seven libraries" width="100%">
</p>

Catalog breakdown and source image credits in the [HoloMotion-1.5 technical report](https://arxiv.org/abs/2611.39976).

See the [documentation index](docs/README.md) for all guides and language coverage.

For workstation workflows, begin with [environment setup](docs/environment_setup.md). Each guide specifies the required artifacts and commands.

# Projects Using HoloMotion

Research teams use HoloMotion to execute generated motions, add skills such as parkour and terrain traversal, and control G1 in real-world mobile manipulation. The projects below show where HoloMotion fits in each system.

| Team or authors | Project | Use of HoloMotion | Links |
| --- | --- | --- | --- |
| **Tsinghua University · MARS Lab** | **OMG** | Uses HoloMotion to execute generated motions on G1. | [Paper](https://arxiv.org/abs/2606.10340) / [Project](https://tsinghua-mars-lab.github.io/OMG/) / [Code](https://github.com/Tsinghua-MARS-Lab/OMG) |
| **Peking University · School of Computer Science** | **HumanoidTTT** | Uses a frozen HoloMotion tracker to replay validated motions. | [Paper](https://arxiv.org/abs/2610.00198) / [Project](https://aigeeksgroup.github.io/HumanoidTTT/) / [Code](https://github.com/AIGeeksGroup/HumanoidTTT) |
| **Shangchao Hu et al.** | **PERA** | Adds plug-in parkour experts to a frozen HoloMotion tracker. | [Paper](https://arxiv.org/html/2611.16188v1#S4.SS3) |
| **Xiaomi Robotics Lab · HKUST (Guangzhou)** | **GRAFT** | Adds terrain-aware leg corrections to a frozen HoloMotion tracker. | [Paper](https://arxiv.org/abs/2610.36507) / [Project](https://graft-humanoid.github.io/) |
| **Mohamed bin Zayed University of Artificial Intelligence** | **Body Schema Policy (BSP)** | Uses HoloMotion as the low-level G1 controller for real-world mobile manipulation. | [Paper](https://arxiv.org/html/2611.22713#S4.SS1) / [Project](https://www.lechen-zhang.com/BSP/) |
| **Peking University · BIGAI** | **ViT-H** | Uses HoloMotion to execute G1 motions generated from video. | [Paper](https://arxiv.org/html/2610.32966v1#S4.SS3) / [Project](https://awfuact.github.io/vit-h/) |

# Citation

### HoloMotion-2

Cite the [HoloMotion-2 technical report](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf) when using its unified command-following policy or training method.

```bibtex
@misc{liu2026holomotion2,
  title = {{HoloMotion-2} Technical Report},
  author = {Liu Liu and Xihan Ma and Lulu Cao and Xuyuan Miao and Bo Zhang and Zhengchen Wu and Min Du and Kaihui Wang and Yucheng Wang and Zhizhong Su},
  year = {2026},
  url = {https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf}
}
```

### HoloMotion-1.5

Cite the [HoloMotion-1.5 technical report](https://arxiv.org/abs/2611.39976) when using its models or its three-stage training recipe for sparse MoE motion tracking.

```bibtex
@misc{wang2026holomotion15,
  title = {{HoloMotion-1.5}: Training a 0.4B MoE Transformer for Humanoid Motion Tracking on 10,000+ Hours of Data within 100 GPU-Hours},
  author = {Yucheng Wang and Min Du and Liu Liu and Zhizhong Su},
  year = {2026},
  eprint = {2611.39976},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.39976}
}
```

### HoloMotion-1

Cite the [HoloMotion-1 technical report](https://arxiv.org/abs/2605.15336) when using the original whole-body control framework, architecture, or first-generation models.

```bibtex
@misc{chen2026holomotion1,
  title = {{HoloMotion-1} Technical Report},
  author = {Maiyue Chen and Kaihui Wang and Bo Zhang and Xihan Ma and Zhiyuan Yang and Yi Ren and Qijun Huang and Zihao Zhu and Yucheng Wang and Zhizhong Su},
  year = {2026},
  eprint = {2605.15336},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2605.15336}
}
```

### HoloBoxing

Cite the [HoloBoxing paper](https://arxiv.org/abs/2610.32909) when using the boxing policy, its training method, or the boxing evaluation. Cite both papers when your work also uses the underlying HoloMotion method.

```bibtex
@misc{ma2026holoboxing,
  title = {{HoloBoxing}: A Simple Recipe for Humanoid Boxing with 7 Minutes of Single-GPU Training},
  author = {Xihan Ma and Bo Zhang and Boxiong Li and Yuhan Bao and Ziyue Liu and Yucheng Wang},
  year = {2026},
  eprint = {2610.32909},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2610.32909}
}
```

# Acknowledgements

Thanks to the researchers, software maintainers, and data providers whose work informed HoloMotion. Each project and dataset has its own licensing and access terms.

- **Training methods** · [SuperMimic](https://github.com/HybridRobotics/supermimic) ([paper](https://arxiv.org/abs/2610.28480), community reproductions [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) and [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)), [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack), [XMimic](https://github.com/nico-bohlinger/xmimic), [BlinkMimic](https://github.com/fuyichen0725/blinkmimic), [BlinkMimic 2](https://github.com/jyl681/blinkmimic2), [∇Mimic](https://github.com/sailab-ai/NablaMimic)
- **Humanoid control and tracking** · [ASAP](https://github.com/LeCAR-Lab/ASAP), [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking), [HEFT](https://github.com/Axellwppr/motion_tracking), [Humanoidverse](https://github.com/LeCAR-Lab/HumanoidVerse), [PBHC](https://github.com/TeleHuman/PBHC), [PHC](https://github.com/ZhengyiLuo/PHC), [ProtoMotion](https://github.com/NVlabs/ProtoMotions/tree/main/protomotions), [RoboStriker](https://github.com/yinkangning0124/RoboStriker-Preview), [ScaleBFM](https://github.com/zengweishuai/ScaleBFM), [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)
- **Motion processing and retargeting** · [GMR](https://github.com/YanjieZe/GMR), [GVHMR](https://github.com/zju3dv/GVHMR), [Mink](https://github.com/kevinzakka/mink), [SMPL-X](https://github.com/vchoutas/smplx), [lafan_to_smplx](https://github.com/jaraujo98/lafan_to_smplx)
- **GPU simulation and numerical computing** · [Newton](https://github.com/newton-physics/newton), [NVIDIA Warp](https://github.com/NVIDIA/warp) (Apache-2.0, used for HoloRetarget’s GPU inverse kinematics)
- **External training datasets** · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), [AMASS](https://amass.is.tue.mpg.de/), [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), [ChingMu MotionDecode](https://chingmudata.github.io/MotionDecode/), [MotionMillion](https://github.com/VankouF/MotionMillion-Codes), [OmniHuMo](https://huggingface.co/datasets/human-motion-capture/OmniHuMo)
