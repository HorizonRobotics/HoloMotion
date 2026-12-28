# 模型文件

[English](README.md) | 简体中文

模型权重和生成的推理缓存是本地产物，不属于 Git 内容。
以下命令在 `holodeploy` 目录中通过工作区 Makefile 运行。

## v2.1 · Prior6 + Flow5

请先查看[模型下载与文件说明](../../docs/v2.1/models.md)。默认路径为 `models/holomotion_v21/flow5.onnx`。其他导出文件请按[模型配置说明](../docs/controller/holomotion_v21_deploy.md#model)设置路径和哈希。

## v2.0 · PPO

- 控制器：`configs/controllers/holomotion_v2.yaml`，`kind: holomotion_link`。
- 默认模型：`models/model_10500.onnx`。
- 运行时覆盖项：`HOLOMOTION_V2_MODEL` 和 `HOLOMOTION_V2_SHA256`。
- 模型必须符合 v2 观测、关节顺序及循环状态约定。

将与仓库配置匹配的检查点链接到位：

```bash
HOLOMOTION_V2_MODEL=/absolute/path/model_10500.onnx make models
```

未设置变量时，链接工具默认使用 `<HoloMotion>/models/model_10500.onnx`，
并固定所提供检查点的 SHA256。缺失源文件时只打印 `skip` 而不报错，因此之后务必运行：

```bash
.venv/bin/holodeploy model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
```

不能仅通过重命名就接受新导出的模型。应审查其接口约定，更新明确的模型／哈希配置，
并独立验证。运行时 SHA 环境覆盖项不会改变链接工具固定的哈希。
真实机器人部署不得关闭模型校验。

## 保留的 v1.4.1 参考

无负载控制器使用 `models/holomotion_v141/model_16200.onnx`。
同一链接工具通过 `HOLOMOTION_V141_DIR` 选择包含 `exported/model_16200.onnx` 的目录。
运行时覆盖项为 `HOLOMOTION_V141_MODEL` 和 `HOLOMOTION_V141_SHA256`。
参阅控制器约定。
历史链接分支不会改变当前的 v2 部署默认值。

真实机器人 TensorRT 引擎必须与部署模型、硬件和运行时匹配。
请勿将 v1.4.1 模型或其他平台的缓存替换进 v2。
