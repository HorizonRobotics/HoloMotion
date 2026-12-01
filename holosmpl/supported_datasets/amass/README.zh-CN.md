# AMASS

[English](README.md) | 简体中文

- 来源类型：公开数据集
- 下载：https://amass.is.tue.mpg.de/download.php — 选择 `SMPL-X G`；跳过
  未发布 `SMPL-X G` 版本的 `BMLhandball`
- 预期输入：解压后的 AMASS 动作 `.npz` 目录树
- HoloSMPL 来源键：`amass`

示例：

```bash
python -m holosmpl convert \
  --source amass \
  --input-root /path/to/AMASS/raw \
  --output-root /path/to/out
```

转换器读取 SMPL 系列的根节点／身体姿态、平移、体型和 FPS 字段。
不使用手部和面部字段。
