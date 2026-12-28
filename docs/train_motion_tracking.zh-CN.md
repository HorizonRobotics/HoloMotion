# 训练动作跟踪模型

[English](train_motion_tracking.md) | 简体中文

完成[环境安装](environment_setup.zh-CN.md)与[动作重定向](motion_retargeting.zh-CN.md)后，在仓库根目录运行下列命令。如果使用兼容的预训练策略，无需训练；直接参考[评测](evaluate_motion_tracking.zh-CN.md)或[机器人部署](realworld_deployment.zh-CN.md)。

**整体流程：**

```mermaid
flowchart LR
A[Motion Retargeting] --> B[HDF5 Database]
B --> C[Training Config]
C --> D[Training Entry]
D --> E[Distributed PPO Training]

classDef dashed stroke-dasharray: 5 5, rx:10, ry:10, fill:#c9d9f5
classDef normal fill:#c9d9f5, rx:10, ry:10
class A dashed
class B,C,D,E normal
```

## 1. 从零训练 HoloMotion-2

使用唯一的 HoloMotion-2 配方：`holomotion/config/training/motion_tracking/ppo/isaaclab.yaml`。它组合共享的 PPO、机器人、观测、奖励、地形和网络配置组；这些可复用配置组不是独立实验配方。

该配方使用粗糙地形、8,192 个环境、8,192 条 clip 的动作缓存、五帧未来参考、六种命名稀疏控制模式、世界坐标跟踪奖励、自适应来源采样（S1）和同动作失败重放（S2）。每个数据来源都可用于每种命名模式。分布式进程数由 Accelerate 决定，YAML 不固定某种 GPU 拓扑。

六种参考掩码在训练全程各以固定概率 1/6 采样。S1 调整数据来源概率及来源内部动作窗口权重，不调整控制模式权重。S2 默认在重放动作时保留失败模式，因此实际观测到的模式频率不一定严格均匀。

已发布遥操流程开放 Pelvis-1 与 Keypoint-5，其他训练掩码仍属实验功能。

### 1.1 配置训练数据

将 `train_hdf5_roots` 替换为自己的机器人 root/DOF HDF5 数据集。若有留出的训练验证数据，请单独设置 `val_hdf5_roots`；默认使用训练数据根。训练验证与独立模型评测是不同流程。参见 [HDF5 格式及来源 metadata](holomotion_motion_file_spec.zh-CN.md#紧凑-rootdof-hdf5)。

默认自适应采样器要求每条可用 clip 含 `metadata.source_id`，并提供完整的 `robot.motion.source_sampling.probabilities` 映射。示例 HDF5 路径不是完整训练数据集，也不保证包含来源标签。概率字段有意标为必填（`???`）：启动前必须按实际数据中的 source ID 填写。公开配方不包含内部数据、存储地址或实验名称。

例如，数据标记为 `source_a` 与 `source_b` 时可配置：

```yaml
train_hdf5_roots:
  - root: data/my_training_dataset
    ratio: 1.0
robot:
  motion:
    source_sampling:
      probabilities:
        source_a: 0.6
        source_b: 0.4
```

映射键必须精确覆盖可用数据源。S1 在配置边界内调整初始训练窗口采样概率；这些概率不是数据集大小、clip 数量比例或固定环境分配。S2 重试同一动作的失败片段，也会影响观测计数。有限次随机采样和配置的数据源比例都不能保证每条 clip 已经出现在 batch 中。

### 1.2 开始训练

配置数据后，在仓库根目录运行：

```shell
bash holomotion/scripts/training/train_ppo_isaaclab.sh
```

脚本默认使用 `training/motion_tracking/ppo/isaaclab`。除非显式设置 `NUM_ENVS`，否则保留配方中的环境数。CUDA 设备决定本地 Accelerate 拓扑；多节点训练使用自己的分布式启动器。仍可传入环境变量与 Hydra 覆盖参数：

```shell
CUDA_VISIBLE_DEVICES=0,1 NUM_ENVS=4096 \
  bash holomotion/scripts/training/train_ppo_isaaclab.sh \
  experiment_name=my_training_run base_dir=logs

# Print the command without starting training.
HOLOMOTION_TRAIN_DRY_RUN=1 \
  bash holomotion/scripts/training/train_ppo_isaaclab.sh
```

配方每 500 次迭代保存一次。迭代从零编号，因此 `num_learning_iterations: 18001` 包括保存 `model_18000`。默认关闭体积较大的诊断 motion-key 和完整窗口分数转储；来源/重放指标与采样 checkpoint 状态仍启用。

历史训练配方请检出对应 release tag；本文使用当前的 HoloMotion-2 训练配方。

Isaac Lab 可能从 NVIDIA 云存储下载资源。如果场景创建停滞，应先检查资源下载连接，再修改训练配方。

## 2. 恢复或微调兼容 checkpoint

将保存的训练配置与完整 checkpoint 放在一起：

```text
run/
├── config.yaml
├── model_500.pt
├── model_500/actor/
├── model_500/critic/
└── exported/model_500.onnx
```

`.pt` 保存优化器、迭代和采样状态；actor 与 critic 权重位于相邻目录。单独 ONNX 导出不能用于恢复或微调。权重严格加载，因此 actor/critic 架构和观测 schema 必须匹配。

恢复相同训练设置：

```bash
bash holomotion/scripts/training/train_ppo_isaaclab.sh \
  checkpoint=/path/to/run/model_500.pt \
  ++algo.config.checkpoint_load_mode=resume
```

恢复会还原迭代和兼容的优化器状态，并要求匹配的数据源自适应采样状态。适配新数据集时，先配置数据根和来源概率，再选择微调：

```bash
bash holomotion/scripts/training/train_ppo_isaaclab.sh \
  checkpoint=/path/to/run/model_500.pt \
  ++algo.config.checkpoint_load_mode=finetune \
  experiment_name=my_finetune
```

微调加载 actor/critic 权重，重建优化器与采样状态，默认从迭代零开始。`checkpoint_load_mode` 决定这一行为；旧 `load_optimizer` 字段不是当前加载器使用的开关。结果导出后按[评测指南](evaluate_motion_tracking.zh-CN.md)评测。

## 训练建议

### 如何减少显存占用？

训练需要较大显存。显存不足时降低 `NUM_ENVS`，可同时减少 rollout 和 PPO 的内存消耗，但也可能降低策略优化稳定性。

### 如何同时启动多个训练任务？

为各任务设置 `CUDA_VISIBLE_DEVICES`。同时运行多个分布式任务时，选择不同的非零 Accelerate 端口。shell 包装器将末尾参数传给 Hydra，因此如需传启动器参数，请直接调用 Accelerate：

```bash
source train.env
CUDA_VISIBLE_DEVICES=0,1 "$Train_CONDA_PREFIX/bin/accelerate" launch \
  --multi_gpu --main_process_port=29501 \
  holomotion/src/training/train_ppo_isaaclab.py \
  --config-name=training/motion_tracking/training/motion_tracking/ppo/isaaclab \
  headless=true experiment_name=my_training_run
```

### 如何设置保存和日志间隔？

添加以下配置即可调整日志与模型保存频率：

- `algo.config.save_interval=X`：每 `X` 次学习迭代保存 checkpoint。
- `algo.config.log_interval=Y`：每 `Y` 次学习迭代输出日志。

### checkpoint 保存在哪里？

默认目录为 `logs/<project_name>/<timestamp>-<experiment_name>/`。可通过 `base_dir`、`project_name` 或 `experiment_name` 自定义。
