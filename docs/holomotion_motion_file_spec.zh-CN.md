# HoloMotion 动作文件格式

[English](holomotion_motion_file_spec.md) | 简体中文

本文说明重定向 NPZ，以及训练与评测共用的紧凑 root/DOF HDF5 格式。数据集配置和采样见[训练](train_motion_tracking.zh-CN.md)；clip 选择、评测命令和指标见[评测](evaluate_motion_tracking.zh-CN.md)。

## NPZ — 键和值

下文列出 HoloMotion NPZ 保存的精确键名及对应值的类型和形状。

- 前缀约定

  - ref\_\*: 参考动作（预处理产生的基准数据）
  - ft*ref*_: 滤波参考动作（后处理结果；不会覆盖 ref\__）
  - robot\_\*: 机器人状态（仅出现在离线评测导出中）
  - 旧格式（无前缀）：仅为向后兼容保留；新文件优先使用 ref\_\*

- metadata

  - 类型：JSON 字符串
  - 字段：
    - motion_key: str
    - raw_motion_key: str
    - motion_fps: float
    - num_frames: int
    - wallclock_len: float （秒，约为 (num_frames - 1) / motion_fps）
    - num_dofs: int
    - num_bodies: int
    - clip_length: int （原始片段帧数）
    - valid_prefix_len: int （从起始位置开始连续有效的帧数）

- ref_dof_pos

  - 数据类型： float32
  - 形状： [T, num_dofs] （URDF 关节顺序；参考动作）

- ref_dof_vel

  - 数据类型： float32
  - 形状： [T, num_dofs] （URDF 关节顺序；参考动作）

- ref_global_translation

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （米，世界坐标系；参考动作）

- ref_global_rotation_quat

  - 数据类型： float32
  - 形状： [T, num_bodies, 4] （四元数 XYZW，世界坐标系；参考动作）

- ref_global_velocity

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （m/s，世界坐标系；参考动作）

- ref_global_angular_velocity

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （rad/s，世界坐标系；参考动作）

- ft_ref_dof_pos

  - 数据类型： float32
  - 形状： [T, num_dofs] （滤波参考动作）

- ft_ref_dof_vel

  - 数据类型： float32
  - 形状： [T, num_dofs] （由滤波后的位置计算）

- ft_ref_global_translation

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （滤波参考动作）

- ft_ref_global_rotation_quat

  - 数据类型： float32
  - 形状： [T, num_bodies, 4] （经过滤波并归一化的 XYZW）

- ft_ref_global_velocity

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （由滤波后的位置计算）

- ft_ref_global_angular_velocity

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （由滤波后的四元数计算）

- robot_dof_pos
  - 数据类型： float32
  - 形状： [T, num_dofs] （URDF 关节顺序；机器人）

- robot_dof_vel

  - 数据类型： float32
  - 形状： [T, num_dofs] （URDF 关节顺序；机器人）

- robot_global_translation

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （米，世界坐标系；机器人）

- robot_global_rotation_quat

  - 数据类型： float32
  - 形状： [T, num_bodies, 4] （四元数 XYZW，世界坐标系；机器人）

- robot_global_velocity

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （m/s，世界坐标系；机器人）

- robot_global_angular_velocity

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （rad/s，世界坐标系；机器人）

- dof_pos （已弃用的旧格式键）

  - 数据类型： float32
  - 形状： [T, num_dofs] （URDF 关节顺序；参考或机器人）
  - 已弃用

- dof_vels （已弃用的旧格式键）

  - 数据类型： float32
  - 形状： [T, num_dofs] （URDF 关节顺序；参考或机器人）
  - 已弃用

- global_translation （已弃用的旧格式键）

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （米，世界坐标系；参考或机器人）
  - 已弃用

- global_rotation_quat （已弃用的旧格式键）

  - 数据类型： float32
  - 形状： [T, num_bodies, 4] （四元数 XYZW，世界坐标系；参考或机器人）
  - 已弃用

- global_velocity （已弃用的旧格式键）

  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （m/s，世界坐标系；参考或机器人）
  - 已弃用

- global_angular_velocity （已弃用的旧格式键）
  - 数据类型： float32
  - 形状： [T, num_bodies, 3] （rad/s，世界坐标系；参考或机器人）
  - 已弃用

说明：

- T == metadata 中的 num_frames。
- 所有数组均为 float32。

## 紧凑 root/DOF HDF5

`hdf5_v2` 后端读取 manifest 和 HDF5 shard。这是一种存储格式，不是固定基准数据集，也不是发布中自带的数据包。用户数据集可组织为：

```text
<my_dataset>/
├── manifest.json
└── shards/*.h5
```

训练和验证目录各有自己的 manifest。评测可使用相同格式，但应提供单独、显式的 clip 列表；选择文件字段见[评测指南](evaluate_motion_tracking.zh-CN.md#3-在自己的-hdf5-数据集上定量评测)。

### Manifest

`manifest.json` 索引 clip 名称及其存储帧范围：

- `hdf5_shards[].file`：shard 文件名。相对路径以 manifest 目录为基准；绝对路径可指向其他位置的 shard，无需复制到 manifest 旁。
- `clips[key].shard`：`hdf5_shards` 中的索引。
- `clips[key].start` 与 `length`：在 shard 中的起始帧和 clip 长度。
- `clips[key].metadata.motion_fps`：参考帧率；加载器也接受 `clips[key].motion_fps`。
- `dof_names`：DOF 顺序，必须匹配机器人和模型契约。
- `clips[key].metadata.source_id`：默认自适应训练采样器使用的稳定数据源标签。评测不要求来源比例。

加载的多个 manifest 中 clip 名称必须唯一。每个引用的 shard 必须存在，clip 帧范围不能越界，FPS 必须为正数。`root` 或 `source_npz` 等来源追溯字段不能代替 shard 路径。

### Shard 数组

必需数组使用 float32，第一维为帧：

| 键 | 形状 | 含义 |
| --- | --- | --- |
| `ref_root_pos` | `[T, 3]` | 根位置，米，世界坐标系 |
| `ref_root_rot` | `[T, 4]` | 根四元数，XYZW 顺序，世界坐标系 |
| `ref_dof_pos` | `[T, num_dofs]` | 按声明 DOF 顺序保存的关节位置 |

`T` 为 shard 保存的帧数；clip 使用其索引切片。可选整数 `frame_flag` 为每个存储帧提供一个值。`Hdf5RootDofDataset` 读取索引切片，通过 FK 和归一化在内存中计算刚体状态；评测不为每条 clip 生成 NPZ 输入副本。此紧凑格式不同于旧的完整状态 `hdf5` 后端。
