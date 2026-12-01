# BonesSeedSMPL

[English](README.md) | 简体中文

- 来源类型：公开 SMPL 动作发布集
- 下载：https://huggingface.co/nvidia/GEAR-SONIC/tree/main/bones_seed_smpl
- 预期输入：解压后的 `data/smpl_filtered/**/*.pkl` 文件，包含
  `pose_aa`、`transl`、`smpl_joints` 和 `fps`
- HoloSMPL 来源键：`bones_seed_smpl`

可使用 [GR00T-WholeBodyControl 下载器](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/download_from_hf.py)
下载并解压分卷压缩包：

```bash
python download_from_hf.py --training --output-dir /path/to/GEAR-SONIC
```

示例：

```bash
python -m holosmpl convert \
  --source bones_seed_smpl \
  --input-root /path/to/GEAR-SONIC/data/smpl_filtered \
  --output-root /path/to/out
```

转换器使用 `transl` 作为根节点平移，并将来源姿态／平移从 Y 轴向上坐标系转换为
标准的 Z 轴向上坐标系。`smpl_joints` 仅用于坐标轴检查。
