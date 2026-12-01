# 动作重定向

[English](motion_retargeting.md) | 简体中文

完成[环境安装](environment_setup.zh-CN.md)，包括受许可约束的人体模型，然后在仓库根目录运行：

```bash
source train.env
```

本仓库的动作跟踪训练采用两阶段数据流程：

```text
raw human datasets -> HoloSMPL H5 -> HoloRetarget robot H5
```

HoloSMPL 存储规范化人体动作。训练数据生产流程调用 HoloRetarget，将最小机器人位姿参考写入 HDF5。

## HoloSMPL 数据结构

每条 HoloSMPL clip 包含：

- `human_pose_aa [T,72]`：根朝向及 SMPL 23 个人体关节的轴角。
- `human_root_trans [T,3]`：规范化 z 向上坐标系中的根平移，单位米。
- `human_shape_beta [B]`：clip 级形状 beta，不按帧广播。
- `human_root_height [T,1]`：由根平移计算。
- `human_gravity_projection [T,3]`：由根朝向计算。
- `metadata`：JSON 来源与数据集字段。

打包的 HoloSMPL H5 将帧优先数组放在 shard 根下，`human_shape_beta` 存在 `clips/human_shape_beta [num_clips,B]`。

## 生成 HoloSMPL

将原始数据集转换为规范化 HoloSMPL NPZ：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl convert-canonical \
  --dataset <dataset_name> \
  --input-root <raw_dataset_root> \
  --output-root <canonical_root> \
  --target-fps 50 \
  --overwrite
```

将规范化片段转换为 HoloSMPL NPZ：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl convert-formal-npz \
  --canonical-root <canonical_root> \
  --output-root <holosmpl_npz_root> \
  --overwrite
```

将 HoloSMPL NPZ 打包为 HoloSMPL H5：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl pack-formal-h5 \
  --formal-npz-root <holosmpl_npz_root> \
  --output-root <holosmpl_h5_root> \
  --compression lzf \
  --overwrite
```

## 生成机器人训练 H5

对 HoloSMPL H5 执行 HoloRetarget，写入已有机器人 HDF5 v2 格式：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl retarget-holoretarget-h5 \
  --holosmpl-h5-root <holosmpl_h5_root> \
  --output-root <robot_h5_root> \
  --compression lzf \
  --overwrite
```

输出 H5 仅保存不可推导的机器人参考：

- `ref_root_pos [T,3]`
- `ref_root_rot [T,4]`，顺序为 `xyzw`
- `ref_dof_pos [T,29]`

训练与部署通过共享动作跟踪观测模块推导关节速度、根速度、重力投影和局部坐标系速度。

输出目录包含索引这些机器人 HDF5 shard 的 `manifest.json`。HoloMotion-2 训练还要求每条可用 clip 具有 `metadata.source_id`，并配置匹配的数据源采样概率；重定向会保留输入 metadata，但不会自动分配这些来源标签。见[训练数据配置](train_motion_tracking.zh-CN.md#11-配置训练数据)。

人体侧 HoloSMPL NPZ、紧凑机器人 HDF5，以及交互 sim2sim 使用的完整机器人参考 NPZ 是不同格式。请按[评测指南](evaluate_motion_tracking.zh-CN.md)选择输入。

## 冒烟验证

可从现有规范化数据根目录快速检查 schema：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl convert-formal-npz \
  --canonical-root <canonical_root> \
  --output-root /tmp/holosmpl_lafan1_formal_npz \
  --overwrite \
  --progress-interval 20

"$Train_CONDA_PREFIX/bin/python" -m holosmpl pack-formal-h5 \
  --formal-npz-root /tmp/holosmpl_lafan1_formal_npz \
  --output-root /tmp/holosmpl_lafan1_h5 \
  --compression lzf \
  --shard-target-clips 10 \
  --overwrite \
  --progress-interval 20
```

HoloRetarget 生成机器人 H5 时，运行环境中的 Newton/Warp 必须能够访问 CUDA 设备，与在线部署运行时一致。
