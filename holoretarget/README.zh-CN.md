# HoloRetarget

[English](README.md) | 简体中文

HoloRetarget 是在线遥操作与训练参考数据生产共享的重定向核心。
输出为 `reference_qpos[36]`：
`root_pos[3] + root_quat_wxyz[4] + dof_pos[29]`。
衍生策略观测、数据集 I/O 及分布式调度位于此包之外。

## 最小 API

HoloRetarget 需要支持 CUDA 的 Newton/Warp 运行时。
在线 API 直接接收 XRoboToolkit/Pico 身体位姿，无需 SMPL 模型。
输入为 `float32[24,7]`，前三个值为位置，后四个值为 Unity 坐标的
`xyzw` 四元数：

```python
import numpy as np

from holoretarget import HoloRetargeter

retargeter = HoloRetargeter()
body_poses = np.zeros((24, 7), dtype=np.float32)
body_poses[:, 6] = 1.0  # Identity quaternion in xyzw order.
reference_qpos = retargeter.retarget_qpos_from_body_poses(body_poses)
assert reference_qpos.shape == (36,)
```

开始新的独立动作序列前，请调用 `reset_sequence()`。
离线机器人 HDF5 生产请使用 `python -m holosmpl retarget-holoretarget-h5`。
实时遥操作请参阅 [HoloDeploy 遥操作](../holodeploy/README-zh.md)
及[部署指南](../docs/realworld_deployment.zh-CN.md)。

## 运行时资源布局

HoloRetarget 将运行时资源保持为小型、自包含集合：

```text
holoretarget/assets/
  target_configs/smplx_to_g1.json
  unitree_g1/g1_mocap_29dof.xml
  unitree_g1/meshes/*.STL
```

目标配置由 HoloRetarget 维护。第三方机器人描述资源列于
`holoretarget/assets/THIRD_PARTY_NOTICES.md`。

仅在将 SMPL 系列训练数据转换为 24 关节身体表示时需要获许可的 SMPL 模型。
Pico 遥操作不需要它。训练转换期望中性模型位于：

```text
thirdparties/smpl_models/SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

请从 SMPL 官方网站下载 `SMPL_python_v.1.1.0.zip`，并解压至
`thirdparties/smpl_models/`。此目录已由 Git 忽略。

请勿提交获许可的 SMPL 模型文件，或将其包含在公开发布压缩包中。
模型应保存在上述由 Git 忽略的本地资源目录中。
