# MotionMillion

[English](README.md) | 简体中文

- 来源类型：需申请访问的公开数据集
- 下载：https://huggingface.co/datasets/InternRobotics/MotionMillion/tree/main/motion_272rpr
- 项目参考：https://github.com/VankouF/MotionMillion-Codes
- 预期输入：从下载的 272 维 `.npy` 动作生成的 SMPL 系列 `.npz` 文件
- HoloSMPL 来源键：`motionmillion`

先转换下载的动作：

```bash
python holomotion/src/data_curation/smplify/smplify_motionmillion.py \
  --src_folder /path/to/motion_272rpr \
  --tgt_folder /path/to/MotionMillion/smplx
```

然后运行 HoloSMPL：

```bash
python -m holosmpl convert \
  --source motionmillion \
  --input-root /path/to/MotionMillion/smplx \
  --output-root /path/to/out
```

准备脚本重建根节点运动，将 6D 旋转转换为轴角，并将 Y 轴向上的动作转换为
标准的 Z 轴向上坐标系。
