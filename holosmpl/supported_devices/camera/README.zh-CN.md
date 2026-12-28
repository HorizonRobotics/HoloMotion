# 相机／视频重建

[English](README.md) | 简体中文

- 来源类型：相机／视频重建
- 支持的方法：`gvhmr`
- HoloSMPL 预期输入：GVHMR 生成的 SMPL `.npz` 文件（`poses`、`trans`、`betas`、`gender`、`mocap_frame_rate`）

完整生产流程为视频 -> GVHMR SMPL NPZ -> HoloSMPL。
GVHMR 推理步骤在上游独立环境中运行；HoloSMPL 读取生成的 SMPL `.npz` 文件，
写出项目标准的 50Hz 人体侧表示。

```text
RGB video -> GVHMR SMPL NPZ -> HoloSMPL -> HoloRetarget robot HDF5
```

AMASS、MotionMillion 及其他支持的动作来源不需要 GVHMR。

## 1. 运行上游 GVHMR

按照 [GVHMR 安装与推理指南](https://github.com/zju3dv/GVHMR)
从 30 FPS 输入视频重建 SMPL `.npz` 序列，并整理至统一目录（例如 `data/gvhmr_converted/collected_smpl`）。

## 2. 使用 HoloSMPL 转换

将收集好的 SMPL `.npz` 文件输入 HoloSMPL：

```bash
python -m holosmpl convert \
  --source gvhmr \
  --input-root data/gvhmr_converted/collected_smpl \
  --output-root /path/to/holosmpl_output \
  --overwrite
```

可通过 `python -m holosmpl visualize-canonical` 检查转换后的序列，随后使用
[HoloRetarget](../../../docs/motion_retargeting.zh-CN.md) 生成机器人 HDF5 训练数据。
