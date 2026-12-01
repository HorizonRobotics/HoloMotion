# Pico 4 Ultra Enterprise / XRoboToolkit

[English](README.md) | 简体中文

- 来源类型：设备动捕
- 预期输入：Pico 4 Ultra Enterprise/XRoboToolkit CSV 文件
- HoloSMPL 来源键：`pico4_ultra_enterprise`，别名 `pico`

Pico 原始数据包含追踪器的全局刚体位姿，而非拟合后的 SMPL 网格参数。
转换器假定采用 SMPL 风格的 24 关节顺序，使用 SMPL 24 关节父节点树将
全局旋转转换为局部旋转，并为每个片段写入中性体型 beta 参数。
