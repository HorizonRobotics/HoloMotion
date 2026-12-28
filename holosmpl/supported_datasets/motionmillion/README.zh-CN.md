# MotionMillion

[English](README.md) | 简体中文

- 来源类型：需申请访问的公开数据集
- 下载：https://huggingface.co/datasets/InternRobotics/MotionMillion/tree/main/motion_272rpr
- 项目参考：https://github.com/VankouF/MotionMillion-Codes
- 预期输入：从下载的 272 维 `.npy` 动作导出的标准 Z 轴向上 SMPL 系列 `.npz` 文件
- HoloSMPL 来源键：`motionmillion`

先使用上游 MotionMillion 工具将下载的 272 维 `.npy` 动作转换为标准 Z 轴向上 SMPL 系列 `.npz` 文件，然后运行 HoloSMPL：

```bash
python -m holosmpl convert \
  --source motionmillion \
  --input-root /path/to/MotionMillion/smplx \
  --output-root /path/to/out
```
