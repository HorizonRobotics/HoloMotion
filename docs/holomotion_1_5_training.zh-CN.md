# HoloMotion-1.5 训练数据

[English](holomotion_1_5_training.md) | 简体中文

每个训练任务读取一份数据清单。清单描述数据组、采样权重、动作索引和
G1 参考轨迹分片的位置。使用 `--manifest` 指定本地清单，把其中的分片
和索引路径填成自己可读取的位置。

| 阶段 | 数据与采样 | 起点 |
| --- | --- | --- |
| Stage 1 通才 | LAFAN1、遥操作、AMASS、BONES-SEED、ChingMu MotionDecode 和 MotionMillion。LAFAN1 权重为 2，其余为 1。 | 按 [Stage 1 配方](holomotion_1_5_stage1.md) 从头训练，保留完整 checkpoint 和策略导出。 |
| Stage 2 专家 | 加入 OmniHuMo，LAFAN1 和 BONES-SEED 使用公开 G1 参考轨迹。按下述方式划分 32 组。 | 各组用同一个冻结的 Stage 1 策略和归一化统计，训练 32 个残差专家，有效训练两小时。 |
| Stage 3 全局路由 | 七库按库等概率采样。 | 顺序一致地组装专家和本地 Router，蒸馏后训练全局 Router，有效训练一小时。 |
| Stage 3 残差门控 | Stage 1 的六个库。报告所用模型中，LAFAN1 的采样概率为 1/3，其余各为 2/15。 | 从全局 Router checkpoint 开始，冻结 Router 和专家，只训练 gate，有效训练两小时。 |

Stage 2 的专家库顺序为 LAFAN1、遥操作、AMASS 合为一组，然后依次是
BONES-SEED 两组、ChingMu 五组、MotionMillion 八组、OmniHuMo 十六组。
同库分组按源动作划分，互不重叠。HumanTracker 的评测动作不进入训练清单。
LAFAN1 和 BONES-SEED 使用公开参考轨迹参与 Stage 2，结果和 HumanTracker
上的未见动作泛化分开汇报。

短测沿用同一模型、优化器和更新逻辑。训练器按指定的有效训练时长计算过渡。
`--max-vector-steps` 用于限制仿真步数。HoloMotion-2 的独立入口见[动作跟踪训练](train_motion_tracking.zh-CN.md)。

## 启动训练

在仓库根目录按[环境与命令](holomotion_1_5_training.md#launch-the-recipe)安装独立的
Python 3.11 环境和 CUDA 依赖。用仓库自带的 G1 网格准备 URDF，
再准备两套评测本体的 XML 和网格资产。
训练入口为 `holomotion.scripts.training.train_holomotion_1_5`，依序运行
`generalist`、32 个 `specialist`、`router` 和 `gate`。各自使用独立输出目录。
加上 `--print-config` 可先查看配置。用 `--training-hours` 指定短测的有效时长。

通才保留同一步数的策略导出和完整 checkpoint。论文选用 150,000 仿真步的节点。
将专家策略导出命名为 `<group>.policy.pt`，用
`holomotion.scripts.training.assemble_holomotion_1_5_bank` 拼接。
组名依次为 `smallmix-01`、`bones-01`–`02`、`chingmu-01`–`05`、
`million-01`–`08` 和 `omni-01`–`16`。

校准数据使用原生 HDF5 动作清单，包含全部 32 组且每条动作至少 45 帧。
在相邻的 `*.teachers.json` 文件中，将动作名映射到专家组编号 0–31。
Router 从通才完整 checkpoint 开始，Gate 从 Router 的完整 checkpoint 开始。
最终模型为 Gate 的 `checkpoint_final.policy.pt`，可按
[HoloDeploy 导出说明](../holodeploy/docs/controller/holomotion_1_5_deployment.md)准备部署。

## 评测最终模型

用 Gate 的策略导出评测 HumanTracker、LAFAN1 和 BONES-SEED。HumanTracker
汇报未见动作成功率，MotionChallenge 两项汇报全程 XY 对齐误差。
数据准备、三套一起跑和单套评测命令见[评测指南](../holomotion/scripts/evaluation/official_benchmarks.md)。
