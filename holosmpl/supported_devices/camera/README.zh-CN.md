# 相机／视频重建

[English](README.md) | 简体中文

- 来源类型：相机／视频重建
- 支持的方法：`gvhmr`
- 视频到 SMPL 阶段：`holomotion/scripts/data_curation/video_to_smpl_gvhmr.sh`
- HoloSMPL 预期输入：GVHMR 生成的 SMPL `.npz` 文件

完整生产流程为视频 -> GVHMR SMPL NPZ -> HoloSMPL。
GVHMR 推理步骤使用独立的可选环境；HoloSMPL 读取生成的 SMPL NPZ 文件，
写出项目标准的 50Hz 人体侧表示。

```text
RGB video -> GVHMR SMPL NPZ -> HoloSMPL -> HoloRetarget robot HDF5
```

AMASS、MotionMillion 及其他支持的动作来源不需要 GVHMR。
只有需要单目视频到 SMPL 重建时才安装 GVHMR。

## 配置 GVHMR

按照 [GVHMR 安装指南](https://github.com/zju3dv/GVHMR/blob/main/docs/INSTALL.md)
创建 `gvhmr` Conda 环境。若尚未安装，请安装 `hmr4d`；可选 SMPL 查看器还需要
`pywebview`：

```bash
conda activate gvhmr
python -m pip install hmr4d pywebview
```

将所需 SMPL 和 SMPL-X 模型放入 GVHMR 检查点目录树：

```text
thirdparties/GVHMR/inputs/checkpoints/
├── body_models/smpl/
│   └── SMPL_{GENDER}.pkl
└── body_models/smplx/
    └── SMPLX_{GENDER}.npz
```

必要时，将下载的 SMPL 文件从 `basicmodel_{GENDER}_lbs_*.pkl` 重命名为
`SMPL_{GENDER}.pkl`。

## 转换视频

请使用 30 FPS 输入视频以保留动作时间关系。默认将视频放在 `data/video_data`，
然后从仓库根目录运行：

```bash
bash holomotion/scripts/data_curation/video_to_smpl_gvhmr.sh
```

脚本将 GVHMR 结果写入 `data/gvhmr_converted/gvhmr_result`，
并将生成的 SMPL 文件汇总到 `data/gvhmr_converted/collected_smpl`。

无需修改脚本即可覆盖路径或 Conda 环境：

```bash
GVHMR_CONDA_PREFIX=/path/to/gvhmr \
VIDEO_FOLDER_ROOT=/path/to/videos \
NPZ_DATA_ROOT=/path/to/gvhmr_results \
SMPL_OUTPUT_ROOT=/path/to/collected_smpl \
  bash holomotion/scripts/data_curation/video_to_smpl_gvhmr.sh
```

## 检查并继续

转换前检查生成的 SMPL 序列：

```bash
bash holomotion/scripts/data_curation/visualize_smpl_npz.sh
```

查看器默认使用 `gvhmr` Conda 环境；必要时覆盖环境位置：

```bash
GVHMR_CONDA_PREFIX=/path/to/gvhmr \
  bash holomotion/scripts/data_curation/visualize_smpl_npz.sh
```

然后将 SMPL NPZ 文件输入 HoloSMPL：

```bash
python -m holosmpl convert \
  --source gvhmr \
  --input-root data/gvhmr_converted/collected_smpl \
  --output-root /path/to/holosmpl_output \
  --overwrite
```

最后使用 [HoloRetarget](../../../docs/motion_retargeting.zh-CN.md)
生成机器人 HDF5 训练数据。
