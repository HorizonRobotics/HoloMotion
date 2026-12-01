# CommandFrame（`holodeploy.frame/5`）

[English](command_frame.md) | 简体中文

来源与控制器之间的命令载体。下表列出当前 HoloMotion 通道；其他兼容字段仍由代码定义。
当前身体部署使用 VR／参考输入、离线片段及遥控事件。HoloMotion 控制器使用已声明的
参考通道，不接受任意关节输出或潜变量数组。保留的通用字段描述既有结构，
不启用当前 HoloMotion 范围之外的服务。此次文档清理不改变字段布局或结构版本。

约定：机器人关节顺序（`RobotSpec.joint_names`）、四元数 `wxyz`、米／弧度，
`stamp_ns` 使用运行时时钟。

| 通道 | 形状 | 含义 | 消费者 |
| --- | --- | --- | --- |
| `velocity` | 3 | `vx, vy, yaw_rate`，航向坐标系 | 速度策略 |
| `joint_reference` | T×N | 未来关节目标，间隔 `reference_dt` | HoloMotion / hold |
| `root_reference` | T×7 | 参考世界中的未来根位姿（xyz + wxyz） | HoloMotion |

展平格式（`core/codec.frame_to_arrays`）：每个固定大小通道始终存在，
并带 `<name>_valid` 标记，使每个 tick 的记录可堆叠为稠密数组。

v2 增加可选当前行来源信息：Rust `reference_identity.{frame_index, source_frame_seq}`，
Python `reference_frame_index`／`reference_source_frame_seq`。
各值均为准确的有符号 int64；片段和旧参考中缺省。Python 数组编解码器保存 int64
及布尔 `<name>_valid`；旧数组解码为缺省。QposRing 为每个槽保留身份，并复制当前行
（索引 1，落后最新行 11 个槽）。补缺保留重复包的实际 ID；冻结保留最后使用的 ID。
混合／固定可修改姿态值，但不声称产生新旁路包。ID 描述来源，不保证与混合后的原始
qpos 相等。控制、就绪和过期规则不变。
测试：test_codec_protocol.py、hd-io holomotion_ref identity_tests、controller freeze。

v2 -> v3 在两种数组编解码器中增加布尔 `reference_gap_filled`
（Rust `reference_identity.gap_filled`）。旧数据缺失值解码为 false；
实时 RefStream 按环形缓冲槽在本地设置，不采信旁路声明。
它是审计元数据，不改变控制或过期处理。DAgger 将 ID、此标记及其 `*_valid`
保留在 `audit/*` 下，绝不作为 `action/*` 标签。NPZ 容器约定仍为 episode/2。

v4 增加可选的版本化 `action` 信封，旧帧仍可读取。
类型化生产者和控制器约定在硬件启动前比较结构／版本、机器人身份、关节名称和顺序、
坐标系、单位、必需组件、形状、采样间隔、最大年龄和模型身份。
数值大小匹配不授权语义转换；自定义结构需要明确的控制器支持或注入 `ActionAdapter`。

展平传输／NPZ 键如下：

| 键 | 类型／形状 | 含义 |
| --- | --- | --- |
| `action_valid` | bool[1] | false 或缺省表示旧帧 |
| `action_spec` | uint8[L] | UTF-8 JSON ActionSpec；对象键排序 |
| `action_spec_len` | int64[1] | 记录填充前的实际 JSON 字节长度 |
| `action_stamp_ns` | int64[1] | 运行时时钟中的生成时间戳 |
| `action_valid_until_ns` | int64[1] | 运行时时钟中的排他有效上界 |
| `action_payload` | float32[spec.shape] | 速度、关节目标、参考位置或自定义数值 |
| `action_velocities` | float32[T,N] | 当且仅当参考组件声明时存在 |
| `action_root` | float32[T,7] | 当且仅当声明时存在；xyz + 归一化 wxyz |

ActionSpec JSON 包含 `schema`、`version`、`robot`、`joint_names`、
`coordinate_frame`、`units`、`channels`、`shape`、`sample_dt_ns`、`max_age_ns`，
以及可为 null 的 `reference_dt_ns` 和 `model_sha256`。
命令周期 `sample_dt_ns` 独立于行间隔 `reference_dt_ns`；关节参考要求明确的正行间隔，
其他结构将其设为 null。已知结构版本为 1：
`humanoid.velocity` 使用 heading 坐标系、[m/s,m/s,rad/s]、velocity 组件；
`humanoid.joint_targets` 使用 robot_joint、rad、positions 组件；
`humanoid.joint_reference` 使用 world_xyz_wxyz_robot_joint、
[rad,rad/s,m,quaternion_wxyz] 单位、必需 positions 和可选 velocities/root。
自定义结构声明组件值，并要求明确的消费者支持或适配器。

不等长动作记录保留原始数值类型。payload、velocity 和 root 数组还为每个 tick
记录 `<key>_length` int64[1]，使解码器可去除填充并从 ActionSpec 恢复形状。
JSON 字节不会强转为浮点数，时间戳也不经过浮点表示。
两种受检解码器都会拒绝字段缺失、类型／形状无效、非有限值或组件不一致的已声明信封。
执行前再次按运行时时钟检查流是否过期。

HoloMotion 13 帧算法现在位于 Rust `hd_adapters::holomotion`；
原 `hd_core::motion_ref` 路径已在此次 0.1 API 迁移中删除。
公开通用类型仍位于 `hd_core`。

DAgger 导出在 `action/*` 中保留类型化数值载荷及有效性。
约定 JSON、约定字节长度、信封时间戳及不等长数组长度保留在
`audit/{command,human,policy}/*` 下，绝不作为数值训练目标。
学习器必须明确选择兼容结构与组件。

## v5：刚体目标及分块上下文

既有 v4 信封和旧帧仍可读取，既有动作结构保留自己的版本 1。
新增 `humanoid.rigid_body_trajectory` 版本 1，使用 `shape: [T,L,7]`、
`channels: [poses]`、单位 `[m, quaternion_wxyz]`。
每个位姿为 xyz 后接归一化 wxyz 四元数，所有值必须有限。
`reference_dt_ns` 为 null，由明确偏移量描述窗口。

必需的 `ActionSpec.trajectory` 包含有序 `link_names`、有序 `sample_offsets_ns`
（非负且严格递增的 int64）、每个连杆一个 `control_modes` 条目
（`pose`、`position`、`orientation`、`disabled`），以及 `anchor`：

- `world`：所配置机器人世界约定下的绝对位姿。
- `execution_root`：实时根坐标系下的位姿；控制器在执行时完成依赖状态的变换，
  缺少必需状态时失败。

`coordinate_frame` 必须等于 anchor。偏移量相对于信封 `stamp_ns`，
**不是**最近一次轮询时间。模型专用的身体填充、掩码、IK、四元数转换和关节映射
应由明确的模型处理器／控制器负责。禁用连杆仍具有有效位姿，核心不会合成位姿。
兼容性检查比较完整连杆顺序、anchor、模式和准确偏移，即使数值形状相同也如此。
新模型的模式枚举必须明确转换为此约定，或使用自己的版本化结构。

上下文网络生产者协商 policy/3。其帧还具有可选
`action_context: uint8[L]` 规范 JSON 和 `action_context_len: int64[1]`。
JSON 为 ActionContext 版本 1：

```text
{version:1, generation:int64, request_seq:int64, observation_stamp_ns:int64,
 task:null|{version:1,id:str,revision:int64,instruction:str},
 sample_index:integer, chunk_len:integer}
```

`chunk_len` 为 1..1024，`sample_index` 必须在范围内。上下文要求类型化动作。
上下文描述来源，并在逐帧适配后保留；不构成硬件确认。
缺少上下文表示旧生产者；填充记录行使用零长度表示缺省。
记录器保留准确整数和 uint8 JSON，不转换为浮点。
episode/2 NPZ 容器不变；其命令行使用 frame/5。
