# LaFAN1

[English](README.md) | 简体中文

- 来源类型：公开数据集
- 下载：https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/lafan1/lafan1.zip
- 预期输入：解压后的 LaFAN1 `.bvh` 文件
- HoloSMPL 来源键：`lafan1`

示例：

```bash
python -m holosmpl convert \
  --source lafan1 \
  --input-root /path/to/LaFAN1 \
  --output-root /path/to/out
```

转换器使用近似的 BVH 到 SMPL-X 风格关节映射，参考了
[lafan_to_smplx](https://github.com/jaraujo98/lafan_to_smplx)。
