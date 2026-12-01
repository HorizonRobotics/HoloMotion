# 模型资源（`holodeploy.model_assets/1`）

[English](model_assets.md) | 简体中文

`controller.assets` 和 `sources.<name>.assets` 描述完整的可部署模型包，
与其动作空间相互独立。`AssetManifest` 使用：

```yaml
version: 1
location: local
backend: fixture_backend
requirements: {abi: "1", embodiment: arm3}
files:
  - id: statistics
    role: statistics
    path: model/statistics.json
    sha256: <64 hexadecimal characters>
```

每个文件都有唯一 ID、明确的角色／路径及固定 SHA-256。
组件使用权重、处理器配置、分词器、归一化统计、身体／连杆元数据或机器人描述时，
应分别列为独立条目。此清单补充已有固定模型检查，不能通过声明清单关闭已有检查。
hd-core 不引入框架、模型加载器或 GPU 依赖。

Plan／validate 只检查清单结构，不读取文件，也不检查后端安装。
当 `load_models=true` 时，应用组装会在加载控制器和构造 HAL 前，校验所有
`local` 清单文件。相对路径从应用工作目录解析。控制器资源必须为本地资源。
`load_models=false` 的纯配置测试不声称完成文件校验。
通用结构还保留 `external` 所有权；运行时不会打开远程路径。
当前身体部署不启动外部模型服务来确认此类资源就绪。
清单校验不能作为范围之外服务可运行的证据。

模型包兼容性忽略路径和所有权，按 ID／角色／哈希比较文件，
并比较后端及完全一致的需求映射。所有者在加载前使用
`AssetManifest.check_backend()` 对照实际引擎／环境元数据。
清单不是新的推理实现：自定义控制器仍通过构造器／工厂注入后端，
并负责循环状态、引擎生命周期及模型 I/O 布局校验。
ONNX 和其他框架依赖仍由实现决定，位于 runtime／guard／HAL 之外。
