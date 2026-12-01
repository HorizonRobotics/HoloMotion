# 模块化 Unitree G1 资源

[English](README.md) | 简体中文

- `g1_urdf_composer.py`：选择身体、头部和手部，组合生成一对 29 自由度 URDF/MJCF。
- `components/`：5 种身体、2 种头部及 6 种非空手部描述，包括
  BrainCo Revo2 专用腕手组件。`none` 手部选项不需要组件文件。
- `mesh_index.json`：解析共享和模块化几何资源，相同网格内容仅存储一份。
- `manifest.json`：模块选择、别名、来源提交和生成模型元数据。

机器人资源通过
[`HorizonRobotics/HoloMotion_assets`](https://huggingface.co/datasets/HorizonRobotics/HoloMotion_assets)
Git 子模块分发。组合前请初始化子模块及其 Git LFS 对象。
组合工具自动从 `thirdparties/HoloMotion_assets/assets/robots/unitree/G1/modular`
读取组件包。打包运行时可通过 `HOLOMOTION_G1_MODULAR_ASSET_ROOT` 指向等效的预置目录布局。

资源包包含可复用的组件描述及完整、准确的 STL／网格依赖集合。
无需重复保存完整来源 URDF 和 66 个生成的机器人文件：
URDF/MJCF 输出可从组件包确定性生成。

仓库测试会验证所有生成变体的确定性组合、29 自由度约定、网格依赖完整性及 MuJoCo 加载。
