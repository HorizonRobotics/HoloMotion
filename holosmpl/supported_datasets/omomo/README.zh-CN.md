# OMOMO

[English](README.md) | 简体中文

- 来源类型：公开数据集
- 下载：https://drive.google.com/file/d/1tZVqLB7II0whI-Qjz-z-AU3ponSEyAmm/view?usp=sharing
- 项目参考：https://github.com/lijiaman/omomo_release
- 预期输入：从 OMOMO 发布版导出的 SMPL 系列 `.npz` 文件
- HoloSMPL 来源键：`omomo`

示例：

```bash
python -m holosmpl convert \
  --source omomo \
  --input-root /path/to/OMOMO_npz \
  --output-root /path/to/out
```

转换器读取 `poses`、`trans`、`betas`、`gender` 和 FPS 字段。
每个姿态向量仅使用根节点和身体部分；HoloSMPL 身体输出不包含手部和面部姿态维度。
