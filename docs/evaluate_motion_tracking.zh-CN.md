# 评测动作跟踪

[English](evaluate_motion_tracking.md) | 简体中文

HoloMotion-1.5 的三阶段训练及评测、部署入口见[复现指南](holomotion_1_5_training.zh-CN.md)。

HoloMotion-2 支持使用用户提供的动作数据进行 MuJoCo 仿真和定量评测。当前发布不包含用于我们基准结果的固定评测数据集，HoloMotion-2 评测数据集可能在未来发布。评测器不绑定特定数据集、clip 数量或评测分组。

完成[训练环境安装](environment_setup.zh-CN.md)后，在 HoloMotion 仓库根目录运行下列命令。输入格式见[动作文件规范](holomotion_motion_file_spec.zh-CN.md)。

## 1. 准备模型与动作数据

下载完整 [HoloMotion-2 动作跟踪模型包](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.0.0)，保存到 `checkpoints/HoloMotion_motion_tracking_model_v2.0.0/`，保留目录布局：`config.yaml`、`link_command_modes.json` 和 `exported/model_10500.onnx`。下方仿真示例使用此路径。

公开模型包目前仅含推理产物，不包含 HDF5 checkpoint 对比步骤所需的 actor 权重，也不含微调所需的完整训练 checkpoint。定量评测时，需按下方布局另外提供匹配的 actor 权重。

- 使用导出的 ONNX 策略和运行目录中匹配的训练配置 `config.yaml`。不要混用不同训练的模型权重、DOF 顺序或观测 schema。
- 安装 G1 机器人资源，使用模型保存的 FK 资源与 DOF 顺序。
- 交互仿真需提供重定向动作 NPZ。
- 定量评测需提供 root/DOF HDF5 shard、manifest 和显式 clip 列表。配套 actor checkpoint 应与 ONNX 保持关联，用于一次性的 checkpoint 对比。

定量流程支持集成的 HoloMotion-2 link-observation actor；遇到不支持的保存架构会报错，而不是近似构造观测。单个 ONNX 文件不是完整定量评测模型包。

按评测器使用的布局保存模型包：

```text
run/
├── config.yaml
├── exported/model_500.onnx
└── model_500/actor/model.safetensors
```

actor 文件也可以是 `pytorch_model.bin`。定量评测会在 `run/<不含扩展名的 ONNX 文件名>/actor/` 中查找，因此移动导出模型时必须保留匹配命名。交互 NPZ 仿真需要 ONNX 与配置；HDF5 评测还需要 actor 权重进行 checkpoint 对比。单独训练状态 `.pt` 文件不包含这些 actor 权重。

## 2. Sim2sim：检查参考动作

为现有仿真脚本设置自己的路径：

```bash
ONNX_PATH=checkpoints/HoloMotion_motion_tracking_model_v2.0.0/exported/model_10500.onnx \
MOTION_NPZ_PATH=/path/to/retargeted_motion.npz \
  bash holomotion/scripts/evaluation/eval_mujoco_sim2sim.sh
```

脚本支持末尾 Hydra 覆盖参数。例如，为 HoloMotion-2 策略选择仅骨盆控制：

```bash
ONNX_PATH=checkpoints/HoloMotion_motion_tracking_model_v2.0.0/exported/model_10500.onnx \
MOTION_NPZ_PATH=/path/to/retargeted_motion.npz \
  bash holomotion/scripts/evaluation/eval_mujoco_sim2sim.sh \
  link_eval.mask_mode=custom 'link_eval.active_link_names=[pelvis]'
```

`HEADLESS=true` 关闭查看器，并默认录制视频。`RECORD_VIDEO=false` 关闭录制；`ROBOT_XML_PATH` 覆盖场景；`USE_GPU=false` 选择 CPU 推理。仿真可用于查看动作质量，但观看单条 clip 不能得到完整数据集分数。参见 [sim2sim 验证](mujoco_sim2sim.zh-CN.md)。

NPZ 必须包含[文件规范](holomotion_motion_file_spec.zh-CN.md#npz--键和值)定义的重定向**机器人**参考数据，包括关节位置/速度和刚体位姿。人体侧 HoloSMPL NPZ，以及训练 HDF5 shard 中的紧凑 root/DOF 数组，不能直接作为 `MOTION_NPZ_PATH`。此工作站仿真入口与机器人部署镜像中的离线重放不同。

## 3. 在自己的 HDF5 数据集上定量评测

使用相同 MuJoCo 入口及紧凑 root/DOF 后端：

```bash
source train.env
"$Train_CONDA_PREFIX/bin/python" -m holomotion.src.evaluation.eval_mujoco_sim2sim \
  --config-name=evaluation/eval_mujoco_sim2sim \
  ckpt_onnx_path=/path/to/run/exported/model_500.onnx \
  robot_xml_path=assets/robots/unitree/G1/29dof/scene_29dof.xml \
  evaluation_data.backend=hdf5_v2 \
  evaluation_data.manifest_path=/path/to/my_dataset/manifest.json \
  evaluation_data.selection_path=/path/to/my_dataset/selection.json \
  evaluation_run.output_dir=/path/to/new-evaluation \
  evaluation_run.workers=1 evaluation_run.gpus=1 headless=true
```

`hdf5_v2` 是训练使用的已有紧凑 root/DOF 格式，并不要求使用某个特定基准数据集。此适配器不支持旧的完整状态 `hdf5` 格式。每条选定 clip 作为一个完整窗口加载；FK 与归一化在内存中完成，不为每条 clip 创建 NPZ 输入副本。

`evaluation_data.selection_path` 和 `evaluation_data.clip_names='[my_clip_a,my_clip_b]'` 二选一，不能同时设置。评测器要求显式、非空的 clip 列表，不会扫描目录，也不会应用训练时的来源采样或随机掩码。使用独立于训练的数据；比较模型时保持 clip 和控制点一致，不要为各模型重新采样。

`selection.json` 使用加载器现有字段 `val_handpicked_motion_names`。此处它表示评测片段，不一定是训练验证集：

```json
{
  "val_handpicked_motion_names": ["my_clip_a", "my_clip_b"]
}
```

名称必须唯一且存在于 manifest 中。可选 `manifest_sha256` 将选择列表绑定到 manifest 原始文件字节的 SHA256；设置 `require_manifest_fingerprint=true` 后此字段必填。若同时提供 `train_handpicked_motion_names`，不得与评测列表重叠。训练本身不要求此选择文件。`expected_clips` 可断言预期数量；评测器没有固定数量假设。运行前检查 shard 可用性、clip 帧范围、FPS 与 DOF 顺序。每条 clip 长度必须大于模型未来参考 horizon。

`evaluation_data.reference_horizon` 必须等于模型保存的最大未来帧偏移。FK 默认使用保存的机器人资源；仅在明确需要且保证兼容时覆盖 `fk_robot_file_path`。并行评测设置 `evaluation_run.workers` 和 `evaluation_run.gpus`（目前支持 1–4 张 GPU）。GPU 评测不允许静默回退 CPU。CPU 验证使用 `use_gpu=false` 与 `evaluation_run.gpus=1`。

此流程一次评测一个显式 ONNX checkpoint，使用 `metric_calculation=per_clip` 和 `max_policy_steps=0`。不录视频、不重放动作、不增加动作延迟、不转储 ONNX I/O，也不生成 HTML 报告。仅适用于 NPZ 的 `dof_mode`、`ray_*`、`dump_npzs`、`calc_per_clip_metrics` 和 `metrics_threadpool_max_workers` 在此流程中被忽略，启动时会给出警告。可视化请使用仿真流程。

## 4. 选择控制点

仿真与 HDF5 评测均支持 `link_eval`。默认 `mask_mode: all14` 控制保存 schema 中的全部十四个 link。选择子集时，使用 schema 中明确且不重复的名称：

```yaml
link_eval:
  mask_mode: custom
  active_link_names: [pelvis, left_wrist_yaw_link, right_wrist_yaw_link]
```

单点输入为 `[pelvis]`；五点控制在上述三点示例中加入左右 ankle-roll link。观测掩码与定量指标点选择共用训练掩码解析器。SR 始终衡量根高度，即使 pelvis 不在控制点中。

如需在相同 clip 上评测多个子集，将 `evaluation_run.groups` 设为 `{name: ..., link_eval: ...}` 映射列表。否则，单组使用 `evaluation_run.phase` 和顶层 `link_eval`。分组名称和数量由用户决定。

## 5. 指标、聚合与输出

- SR：一条 clip 的同帧根高度误差最大值不超过 `failure_pos_err_thresh_m`（默认 0.25 m）即为成功。SR = 成功 clip 数 / 评测 clip 数。
- Global MKPE：有效控制点和计分帧上的世界坐标位置误差，各 clip 等权平均。
- Local MKPE：分别减去每个位姿自身的骨盆平移，保留朝向误差。仅骨盆控制的 local error 结构上为零。它不同于 NPZ 指标中的根旋转对齐 `mpjpe_l`。
- MKPE 单位为米。完整执行但 SR 失败的 clip 仍参与位置误差统计；不完整或无效 rollout 不会产生通过验证的数据集汇总。

runner 首先在隔离 FP32 session 中，将 ONNX 与匹配 checkpoint 比较八步。每次运行只检查一次，并非每次推理检查。随后 rollout worker 不再重复 checkpoint 对比；GPU rollout 使用可配置 TF32，默认开启。

每条 clip 从参考位姿和速度开始，清空观测、上一动作与递归状态。对直到 `clip_length - reference_horizon - 1` 的所有可用帧，在施加控制前采集指标。SR 失败不会终止 rollout。

`aggregate_evaluation_results.py` 是通用结果聚合器，不是基准网页生成器。即使只有一个 worker，runner 也会自动调用 `aggregate_shards(...)`，检查 clip/帧/控制点覆盖率，合并 worker 结果并计算数据集指标。用户无需单独执行聚合命令。缺失、重复、截断、非有限数或控制点不匹配的结果均会导致验证失败。

输出目录包含：

```text
<output>/
├── resolved_config.yaml
├── identity.json
├── checkpoint_parity.json
├── summary.json
├── done.json
└── <group>/
    ├── results/worker*/per_clip.json
    └── aggregate/{coverage,summary,per_clip}.json
```

`summary.json` 包含所有请求分组的汇总。各组的 `root_height_SR` 保存成功统计，`equal_clip_common_metrics_completed_only` 保存位置误差聚合。所有组通过后才写 `done.json`。错误写入 `failed.json`；部分输出不是完整成绩。使用新的输出目录，避免与输入数据或 checkpoint 目录重叠。

## 6. 已有离线评测工具

IsaacLab 离线评测器与 NPZ 后处理工具仍可用于兼容 checkpoint 和用户提供的动作：

```bash
CKPT_PATH=/path/to/run/model_500.pt \
EVAL_H5_DATASET_PATH="['/path/to/my_dataset']" \
  bash holomotion/scripts/evaluation/eval_motion_tracking.sh
```

对已有 NPZ rollout 结果目录：

```bash
source train.env
"$Train_CONDA_PREFIX/bin/python" -m holomotion.src.evaluation.metrics \
  --npz_dir=/path/to/npz_results \
  --dataset_suffix=my_dataset \
  --failure_pos_err_thresh_m=0.25 --metric_calculation=per_clip --dof_mode=29
```

NPZ 全身指标与 HDF5 有效点指标采用不同的点集和局部坐标定义，数值不能互换。有效点定量评测请使用上方 HDF5 流程。

数据集发布、平台提交和多模型基准报告与这些公开运行时接口相互独立。CPU 回归测试不能证明生产 GPU 性能或真机行为。
