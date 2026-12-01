# HoloSMPL 核心代码

[English](README.md) | 简体中文

`core/` 包含所有数据集和设备共享、与来源无关的逻辑：

- `schema/`：规范化和正式 HoloSMPL 数据结构定义。
- `processing/`：坐标变换、重采样、姿态布局转换及质量门槛。
- `validation/`：规范化／正式 NPZ/H5 校验。
- `writers/`：规范化／正式 NPZ/H5 写入器。
- `config.py`、`paths.py`、`metadata.py`、`hashing.py`、`io.py`：小型共享工具。

数据集或设备专用转换代码应放在 `holosmpl/converters/` 下。
面向用户的来源说明应放在 `holosmpl/supported_datasets/` 或
`holosmpl/supported_devices/` 下。
