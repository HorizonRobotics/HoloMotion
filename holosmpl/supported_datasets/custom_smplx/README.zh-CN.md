# CustomSMPLX

[English](README.md) | 简体中文

- 来源类型：用户自定义 SMPL-X 动作
- 下载：私有数据
- 预期输入：打包的 `.pkl` 序列，包含：
  - `poses [T,66]`：根节点朝向及 21 个身体关节的轴角姿态
  - `trans [T,3]`：根节点平移
  - `joints [T,22,3]`：身体关节位置
  - `betas [B]`：体型系数
- HoloSMPL 来源键：`custom_smplx`

示例：

```bash
python -m holosmpl convert \
  --source custom_smplx \
  --input-root /path/to/custom_smplx \
  --output-root /path/to/out
```

私有 SMPL-X 数据可通过以下任一方式接入：

- **实现来源转换器：**参考上述预期输入约定和
  [custom_smplx 转换器](../../converters/smpl_family/custom_smplx.py)，
  为自己的打包布局、帧率和坐标系实现转换器，再使用 HoloSMPL 生成标准输出。
- **直接构造 HoloSMPL：**如果预处理已提供全部必需的 HoloSMPL 字段，
  可按照 [HoloSMPL 数据结构](../../README.zh-CN.md#数据格式)直接写入 NPZ/H5 数据。
