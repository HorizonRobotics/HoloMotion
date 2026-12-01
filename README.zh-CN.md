[English](README.md) | 简体中文

<div align="center">

<img src="assets/media/holomotion_logo_text.jpg" alt="HoloMotion Logo" width="600"/>

[![HoloMotion-1 主页](https://img.shields.io/badge/HoloMotion--1-%E4%B8%BB%E9%A1%B5-006CFF?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik04IDEgMSA3aDJ2N2g0VjloMnY1aDRWN2gyeiIvPjwvc3ZnPg%3D%3D)](https://horizonrobotics.github.io/robot_lab/holomotion/)
[![HuggingFace](https://img.shields.io/badge/-HuggingFace-3B4252?style=flat&logo=huggingface&logoColor=)](https://huggingface.co/collections/HorizonRobotics/holomotion)
[![Docker Hub](https://img.shields.io/badge/Docker_Hub-2496ED?style=flat&logo=docker&logoColor=white)](https://hub.docker.com/r/horizonrobotics/holomotion/tags)
[![Bilibili](https://img.shields.io/badge/Bilibili-FB7299?logo=bilibili&logoColor=white)](https://space.bilibili.com/650643249)

[![HoloMotion-1 arXiv](https://img.shields.io/badge/HoloMotion--1-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.15336)
[![HoloMotion-1.5 arXiv](https://img.shields.io/badge/HoloMotion--1.5-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.39976)
[![HoloMotion-2 技术报告（PDF）](https://img.shields.io/badge/HoloMotion--2-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf)
[![HoloBoxing arXiv](https://img.shields.io/badge/HoloBoxing-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.32909)

</div>

# 最新动态

- [2026.12.1] 新版 [**HoloMotion-2** 技术报告](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf) 展示了如何用同一策略统一单点、多点和全身控制，基于 SuperMimic 的训练实现即将发布。

- [2026.11.30] **[HoloMotion-1.5](https://arxiv.org/abs/2611.39976)** 借鉴 SuperMimic 的训练技术，以新的三阶段方法，用 **不到 100 GPU 小时**在 **10,000+ 小时动作数据**上训练 **4 亿参数**的稀疏 MoE Transformer 人形动作跟踪器。

- [2026.10.22] [H-bot 赛事](https://hbot-competition.horizon.auto/)已开放！[**HoloBoxing**](https://arxiv.org/abs/2610.32909) 在冻结的 HoloMotion 基础上，约需 **7 分钟额外单 GPU 训练**；参见 [Track 2 拳击教程](holoboxing/README.zh-CN.md)。


# 为什么选择 HoloMotion？

## 迈向人形机器人 4-Any 控制

**HoloMotion-1.5** 延续 HoloMotion-1 的全身动作跟踪，重点是用更少算力训练更大规模的动作库。**HoloMotion-2** 面向稀疏到全身的指令跟随和遥操。下面按用途提供各自的模型和使用指南。

<p align="center">
  <img src="assets/media/holomotion_roadmap.jpg" alt="HoloMotion 4-Any roadmap" width="100%">
</p>

| 版本 | 目标能力 | 状态 | 重点 |
| --- | --- | --- | --- |
| **HoloMotion-1** | Any Pose | ✅ 已发布 | 用大规模预训练模型、高速推理和泛化能力，将动作跟踪扩展到未见动作与真机。 |
| **HoloMotion-2** | Any Command | 🚀 预览 | 在同一策略中统一稀疏到全身指令，并通过 SMPL 接口支持跨模态扩展。 |
| **v3** | Any Embodiment | 🧭 规划中 | 将动作与指令跟随推广到不同形态和驱动方式的人形机器人。 |
| **v4** | Any Terrain | 🧭 规划中 | 适应不平坦及动态地形，在复杂环境中保持平衡和协调全身动作。 |

### HoloMotion-1：更大、更快、更强的动作跟踪器

HoloMotion-1 使用以参考动作为条件的 MoE Transformer，在人形机器人上跟踪多样的人体动作。

- **更大：**最高 0.4B 参数，融合视频提取动作与动捕数据，训练数据超过 2,000 小时。
- <a name="holomotion-15"></a>**更快：**序列级训练与 KV-cache 推理支持高效学习和实时控制。三阶段训练先学习共享通才，再并行训练残差专家，最后拟合全局路由和残差门控。每步推理只运行共享专家和两个选中的残差专家。
- **更强：**跟踪器无需针对任务微调即可泛化到未见动作并迁移到真机，详见 [HoloMotion-1 技术报告](https://arxiv.org/abs/2605.15336)。三阶段训练得到的策略在未见的 HumanTracker 动作上达到 **90.36% 成功率**，在 LAFAN1 和 BONES-SEED 上的全程 XY 对齐误差分别为 **25.88 mm** 和 **17.66 mm**。

[训练](docs/holomotion_1_5_training.zh-CN.md) · [评测](holomotion/scripts/evaluation/official_benchmarks.md) · [部署](holodeploy/docs/controller/supermimic_heft.zh-CN.md#holomotion-15-最终策略)

<p align="center">
  <img src="assets/media/holomotion-1.5-overview.png" alt="HoloMotion-1.5 的三阶段训练与稀疏 Transformer 推理" width="100%">
</p>

### HoloMotion-2

- **一个策略，多种指令模式：**Pelvis-1 与 Keypoint-5（骨盆、双腕、双踝）共用模型，通过控制点掩码选择模式。
- **通过 SMPL 扩展跨模态能力：**共享 SMPL 接口面向外部文本生成动作、音乐生成动作模型集成；仓库目前尚未包含这些适配器。
- **实时遥操：**已在 G1 上完成初步单点与五点 PICO VR 试验。
- **HoloBoxing：**高层拳击策略向冻结的 HoloMotion-2 控制器发送五点指令，由底层完成全身动作。[赛事与本地评测指南](holoboxing/README.zh-CN.md)

HoloMotion-2 正在准备发布；真机步态与跟踪质量仍在改进，尤其是仅骨盆控制。不同模式的验证覆盖范围不同。

[技术报告（PDF）](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf) · [预训练权重](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.0.0) · [训练与微调](docs/train_motion_tracking.zh-CN.md) · [仿真与评测](docs/evaluate_motion_tracking.zh-CN.md) · [HoloMotion-2 部署](holodeploy/docs/controller/holomotion_v2_deploy.md)

<p align="center">
  <img src="assets/media/holomotion-2-framework.png" alt="HoloMotion-2 框架，包含从稠密到稀疏的流蒸馏与可微世界模型策略优化" width="100%">
</p>

## 从动作数据到机器人控制的端到端框架

<p align="center">
  <img src="assets/media/holomotion-workflow.png" alt="HoloMotion 工作流，包括机器人参考动作准备、训练期间的异步数据加载，以及独立的评测和部署路径" width="100%">
</p>

动作转换和重定向为上述流程提供统一的机器人参考动作。

### 统一多种动作来源

[HoloSMPL](holosmpl/README.zh-CN.md) 将 VR、惯性、光学和视觉捕捉统一为共享表示。[HoloRetarget](docs/motion_retargeting.zh-CN.md) 将这些动作转换为机器人参考，用于数据生成与实时遥操。

<p align="center">
  <img src="assets/media/holomotion-1.5-motion-sources.png" alt="HoloMotion-1.5 的七库动作数据，包含各库时长和采集示例" width="100%">
</p>

数据构成与示例图片出处见 [HoloMotion-1.5 技术报告](https://arxiv.org/abs/2611.39976)。

全部指南和语言覆盖范围见[文档索引](docs/README.zh-CN.md)。

工作站流程从[环境安装](docs/environment_setup.zh-CN.md)开始，各指南列出所需产物和命令。

# 使用 HoloMotion 的项目

多个研究团队用 HoloMotion 执行生成动作、扩展跑酷和复杂地形技能，以及在 G1 真机上做移动操作。下表列出 HoloMotion 在各项目中承担的角色。

| 团队或作者 | 项目 | HoloMotion 用途 | 链接 |
| --- | --- | --- | --- |
| **清华大学 · MARS Lab** | **OMG** | 使用 HoloMotion 在 G1 上跟踪并执行生成动作。 | [论文](https://arxiv.org/abs/2606.10340) / [项目](https://tsinghua-mars-lab.github.io/OMG/) / [代码](https://github.com/Tsinghua-MARS-Lab/OMG) |
| **北京大学 · 计算机学院** | **HumanoidTTT** | 使用冻结的 HoloMotion 跟踪器回放验证过的动作。 | [论文](https://arxiv.org/abs/2610.00198) / [项目](https://aigeeksgroup.github.io/HumanoidTTT/) / [代码](https://github.com/AIGeeksGroup/HumanoidTTT) |
| **Shangchao Hu 等** | **PERA** | 为冻结的 HoloMotion 跟踪器加入可插拔的跑酷专家。 | [论文](https://arxiv.org/html/2611.16188v1#S4.SS3) |
| **小米机器人实验室 · 香港科技大学（广州）** | **GRAFT** | 为冻结的 HoloMotion 跟踪器加入地形感知的腿部残差。 | [论文](https://arxiv.org/abs/2610.36507) / [项目](https://graft-humanoid.github.io/) |
| **穆罕默德·本·扎耶德人工智能大学** | **Body Schema Policy (BSP)** | 在真机移动操作中使用 HoloMotion 作为 G1 底层控制器。 | [论文](https://arxiv.org/html/2611.22713#S4.SS1) / [项目](https://www.lechen-zhang.com/BSP/) |
| **北京大学 · 北京通用人工智能研究院** | **ViT-H** | 使用 HoloMotion 执行从视频生成的 G1 动作。 | [论文](https://arxiv.org/html/2610.32966v1#S4.SS3) / [项目](https://awfuact.github.io/vit-h/) |

# 引用

### HoloMotion-2

使用 HoloMotion-2 的统一指令跟随策略或训练方法时，请引用 [HoloMotion-2 技术报告](https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf)。

```bibtex
@misc{liu2026holomotion2,
  title = {{HoloMotion-2} Technical Report},
  author = {Liu Liu and Xihan Ma and Lulu Cao and Xuyuan Miao and Bo Zhang and Zhengchen Wu and Min Du and Kaihui Wang and Yucheng Wang and Zhizhong Su},
  year = {2026},
  url = {https://horizonrobotics.github.io/robot_lab/holomotion_2/assets/technical-report.pdf}
}
```

### HoloMotion-1.5

使用 HoloMotion-1.5 模型或稀疏 MoE 动作跟踪的三阶段训练方法时，请引用 [HoloMotion-1.5 技术报告](https://arxiv.org/abs/2611.39976)。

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

使用原版全身控制框架、模型架构或第一代模型时，请引用 [HoloMotion-1 技术报告](https://arxiv.org/abs/2605.15336)。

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

使用拳击策略、训练方法或拳击评测时，请引用 [HoloBoxing 论文](https://arxiv.org/abs/2610.32909)。如果同时使用底层 HoloMotion 方法，请一并引用对应报告。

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

# 致谢

感谢为 HoloMotion 提供研究参考、软件和数据的团队。各项目和数据集的许可证及访问条件以其官方说明为准。

- **训练方法** · [SuperMimic](https://github.com/HybridRobotics/supermimic) ([论文](https://arxiv.org/abs/2610.28480)，社区复现 [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) 和 [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)), [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack), [XMimic](https://github.com/nico-bohlinger/xmimic), [BlinkMimic](https://github.com/fuyichen0725/blinkmimic), [BlinkMimic 2](https://github.com/jyl681/blinkmimic2), [∇Mimic](https://github.com/sailab-ai/NablaMimic)
- **人形控制与动作跟踪** · [ASAP](https://github.com/LeCAR-Lab/ASAP), [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking), [HEFT](https://github.com/Axellwppr/motion_tracking), [Humanoidverse](https://github.com/LeCAR-Lab/HumanoidVerse), [PBHC](https://github.com/TeleHuman/PBHC), [PHC](https://github.com/ZhengyiLuo/PHC), [ProtoMotion](https://github.com/NVlabs/ProtoMotions/tree/main/protomotions), [RoboStriker](https://github.com/yinkangning0124/RoboStriker-Preview), [ScaleBFM](https://github.com/zengweishuai/ScaleBFM), [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)
- **动作处理与重定向** · [GMR](https://github.com/YanjieZe/GMR), [GVHMR](https://github.com/zju3dv/GVHMR), [Mink](https://github.com/kevinzakka/mink), [SMPL-X](https://github.com/vchoutas/smplx), [lafan_to_smplx](https://github.com/jaraujo98/lafan_to_smplx)
- **GPU 仿真与数值计算** · [Newton](https://github.com/newton-physics/newton), [NVIDIA Warp](https://github.com/NVIDIA/warp)（Apache-2.0，用于 HoloRetarget 的 GPU 逆运动学）
- **外部训练数据集** · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), [AMASS](https://amass.is.tue.mpg.de/), [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), [ChingMu MotionDecode](https://chingmudata.github.io/MotionDecode/), [MotionMillion](https://github.com/VankouF/MotionMillion-Codes), [OmniHuMo](https://huggingface.co/datasets/human-motion-capture/OmniHuMo)
