# HoloSMPL

[English](README.md) | 简体中文

HoloSMPL 将人体动作来源转换为项目标准的人体侧表示，供后续 HoloRetarget
生成机器人数据。

请在[环境配置](../docs/environment_setup.zh-CN.md)所述环境中，从仓库根目录运行：

```bash
source train.env
```

常规生产流程为：

```text
raw dataset or device export -> HoloSMPL NPZ/H5 -> HoloRetarget robot H5
```

支持的设备来源覆盖 VR、惯性动捕、光学动捕及基于 GVHMR 的视觉动捕。

<p align="center">
  <img src="../assets/media/holosmpl_capture_sources.jpg" alt="HoloSMPL 的 VR、惯性、光学和视觉动捕输入" width="100%">
</p>

大多数用户只需查看来源列表并运行一条转换命令：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl list-sources

"$Train_CONDA_PREFIX/bin/python" -m holosmpl convert \
  --source pico4_ultra_enterprise \
  --input-root /path/to/raw_pico_csv_root \
  --output-root /path/to/holosmpl_output \
  --overwrite
```

`convert` 入口始终写出项目标准的 50Hz 格式。

## 输出布局

输出根目录包含：

```text
canonical/    # canonical SMPL/SMPL-like NPZ clips
formal_npz/   # formal HoloSMPL NPZ clips
formal_h5/    # packed HoloSMPL H5 shards, unless --skip-h5 is set
reports/      # validation reports
run_configs/  # exact run configs for reproducibility
```

其中 `canonical/` 存放规范化 SMPL／SMPL 风格 NPZ 片段；`formal_npz/`
存放正式 HoloSMPL NPZ 片段；未设置 `--skip-h5` 时，`formal_h5/` 存放
打包的 HoloSMPL H5 分片；`reports/` 存放校验报告；`run_configs/`
保留可复现运行所需的准确配置。

## 可视化检查

转换后，可从生成的动作文件快速生成可视化检查结果：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl visualize-canonical \
  --canonical-root /path/to/holosmpl_output/canonical \
  --output-root /path/to/visual_check \
  --smpl-models-root /path/to/holomotion/assets

"$Train_CONDA_PREFIX/bin/python" -m holosmpl render-canonical-video \
  --canonical-root /path/to/holosmpl_output/canonical \
  --output-root /path/to/canonical_video_check \
  --smpl-models-root /path/to/holomotion/assets

"$Train_CONDA_PREFIX/bin/python" -m holosmpl render-formal-video \
  --formal-root /path/to/holosmpl_output/formal_npz \
  --output-root /path/to/formal_video_check \
  --smpl-models-root /path/to/holomotion/assets
```

`visualize-canonical` 写出抽样联系图和几何摘要。
`render-canonical-video` 和 `render-formal-video` 写出 MP4 预览及 JSON、
Markdown 渲染报告。这些命令是校验工具，生产转换不依赖它们。

## 数据格式

HoloSMPL 使用两个人体侧处理阶段。

规范化片段保留经过来源归一化的 SMPL 或 SMPL 风格数组：

```text
root_orient: [T, 3]
pose_body:   [T, 63] or [T, 69]
trans:       [T, 3]
betas:       [B]
metadata:    JSON string
```

`pose_body` 布局记录在元数据中。世界坐标采用标准的 Z 轴向上、米为单位的坐标系。

正式片段是训练数据生产的稳定接口：

```text
human_pose_aa:             [T, 72]
human_root_trans:          [T, 3]
human_shape_beta:          [B]
human_root_height:         [T, 1]
human_gravity_projection:  [T, 3]
metadata:                  JSON string
```

## 代码布局

- `supported_datasets/`：公开数据集或数据集形式来源的 README 与注册表。
- `supported_devices/`：动捕系统和硬件导出来源的 README 与注册表。
  相机／视频重建位于 `supported_devices/camera/`；GVHMR 是支持的方法之一。
- `sources.py`：支持的来源列表及分发逻辑。
- `converters/`：原始格式读取器及各来源专用转换逻辑。
- `core/`：共享数据结构、元数据、处理、校验、IO、写入器及来源无关工具。
- `workflows/`：端到端及分步骤数据生产流程。
- `visualization/`：可视化检查入口及渲染辅助工具。

大多数用户应从 `supported_datasets/<name>/` 或
`supported_devices/<name>/` 下的来源专用 README 开始。

单目视频输入请使用可选的
[`supported_devices/camera`](supported_devices/camera/README.zh-CN.md)
流程先运行 GVHMR，再用 HoloSMPL 转换生成的 SMPL NPZ 文件。
GVHMR 使用独立环境，常规数据集或设备导出不需要安装它。

## 添加来源

将面向用户的说明放入以下任一位置：

```text
holosmpl/supported_datasets/<source_name>/README.md
holosmpl/supported_devices/<source_name>/README.md
```

公开数据集及数据集形式发布使用 `datasets`；动捕系统、硬件流或相机／视频
重建输出使用 `devices`。

将解析与转换代码放入 `holosmpl/converters/`，然后在
`holosmpl/supported_datasets/registry.py` 或
`holosmpl/supported_devices/registry.py` 中注册来源：

```python
SOURCE_CONFIGS["my_source"] = {
    "source_name": "MySource",
    "source_glob": "*.npz",
    "classify": classify_source,
    "convert": convert_sample,
    "convertible_status": "convertible_motion_npz",
}
```

对于一个原始文件展开为多个片段的打包来源，请导出 `iter_convert` 并设置
`multi_clip_source`。最后在 `holosmpl/sources.py` 中添加来源规格，并验证：

```bash
"$Train_CONDA_PREFIX/bin/python" -m holosmpl list-sources
"$Train_CONDA_PREFIX/bin/python" -m holosmpl convert --source my_source --input-root RAW --output-root OUT --skip-h5
```
