# Operator 来源约定 — holodeploy.operator_xr/7

[English](operator_xr.md) | 简体中文

此约定为原生来源的 XR 到 CommandFrame 映射定义版本。
输入为 Operator SDK 1.0 `XrStateFrame.schema_version = 1`、`FrameSnapshot`
及有序 `InputEvent`；输出复用 [CommandFrame](command_frame.zh-CN.md)
与 `holodeploy.episode/2`。共享原始传输遵循
[operator_teleop/1](operator_teleop.zh-CN.md)，复用已有骨架编解码器。
当前 v2 身体会话使用 `mode: holomotion`。
兼容模式和字段仍在源码中实现，不构成额外的受支持部署入口。

* `kind: operator_xr`、`role: human`；公开 SDK `BridgeConfig` 位于 `session`。
* 请求的流必须包含 `controllers` 和 `body`。
* 使用准确配置的坐标空间和有效的 `pico_bd_24` 骨架，包含 24 个唯一的被跟踪关节。
  原始传输保留位置 xyz 和四元数 xyzw；HoloMotion 参考路径负责所需机器人表示转换。
* `controls: collection` 选择 `operator/controls.rs` 中的共享手势：右 A 发送
  `collect_toggle`（开始／停止并等待／确认成功），B 发送 `collect_failure`（确认失败），
  无需 grip 修饰键。A/B 共享一秒防抖，停止结果在一秒后允许确认。
  这些手势不影响运行时控制日志片段；当前身体会话关闭外部采集。
* 左键在释放时切模式：PASSIVE/DAMPING/ESTOP -> `standup`（适用 guard 站起检查，
  同遥控器 start 一样清除 guard 锁存）；HOLD -> `activate`（就绪检查）；
  ACTIVE -> `hold`；STANDUP -> 无操作。
* 双摇杆按键持续按住严格超过 0.3 秒，触发一次 ESTOP。双键组合立即取消待处理模式点击，
  即便不足 0.3 秒。需要新鲜且持续推进的控制器采样及完整 SDK 事件上下文。
  ESTOP 优先于模式与记录事件。控制器有效性独立检查，使急停手势可在无身体跟踪时生效。
* 有序 SDK 按下／释放边沿只执行一次。输入组需要 SDK 接收序号、完整事件索引／数量，
  以及匹配的不可变上下文／存在标记，与枚举顺序无关。不完整组最多容纳 256 个边沿，
  完整前不产生效果；重复／不一致／旧版／过期组采取拒绝策略。
  输入／会话故障及 DAMPING/ESTOP/PASSIVE 会清除按住状态。
  所有数字按钮必须先回中，新的 HOLD 激活点击才有效。
* `teleop_stream` 发布共享骨架／控制器流；HoloMotion 启动参考 SUB。
  其传输兼容字段不会启动其他服务。
* `snapshot.input_present` 必须为 `Some([true,true])`；双侧输入均需要非零时间戳，
  并明确包含 `ax_button`、`by_button`、`primary_click` 键。
  缺失／空／旧版未知输入不能使能控制。未知输入立即使本地按住／组合状态失效，
  不虚构释放事件。SDK baseline 耗尽或 overflow 诊断增加会使就绪失效；
  恢复需要重连、回中输入及明确的 HOLD 激活序列。
* 主机接收年龄来自实例／运行域匹配的公开 SDK 年龄 API。缓存时长在本地继续增长；
  不将 SDK 接收时间戳与外部时钟比较。主机挂起／恢复使就绪失效。
  非递减且持续推进的子采样时间戳用于确定就绪，默认超时为 0.2 秒。
  HoloMotion 在 ACTIVE 中遇到跟踪／输入／会话／参考故障时冻结，并在
  `freeze_timeout_s` 后请求 `hold`，不会请求 damping。
  恢复遵循 [holomotion_vr/6](holomotion_vr.zh-CN.md)，包括明确激活和混入。
* 所有激活路径均查询来源就绪状态。输入故障不会排队等待恢复后自动激活。
  同一 tick 中保护事件优先于运动事件。
* 输出 info 包含 `contract_version: holodeploy.operator_xr/7` 和 `input_status`；
  遥测名称／流模式参阅 [Operator XR](../docs/teleop/operator_xr.zh-CN.md)。

实现：`rust/crates/hd-io/src/operator`；激活集成：`hd-runtime/src/control.rs`。
原生传输测试验证映射；`hd-runtime/tests/source_activation.rs` 和
`hd-app/tests/operator_profiles.rs` 验证激活／配置行为。
骨架布局、坐标变换、手势或就绪语义改变时，必须更新约定版本及对应参考／传输测试。

版本 2 迁移至已审查候选 SDK b971ba2 的元数据和公开年龄 API；传输结构、CommandFrame
和 episode 编解码器保持不变。静态 PICO WRIST/HAND 名称、被省略的零标志关节、
采样时钟来源及实际设备支持仍需上游设备 QA 证据。

版本 3 使保护转换同时解除按住控制和校准状态。重新激活前需要完整回中采样及新的
HOLD 组合操作。SDK 传输结构、CommandFrame 和 episode 编解码器不变；
状态和公开 SDK 传输测试覆盖恢复序列。

版本 4 共享采集／停止手势及原始输入传输，不改变 SDK 传输结构及
activation／guard／watchdog 超时。共享控制测试：`operator/collection_tests.rs`。

v6 -> v7（2026-10-20）：加入保留的纯按钮兼容模式，不输出 CommandFrame 或骨架，
也无身体跟踪激活检查；当前 HoloMotion 配置仍使用 `mode: holomotion`。
传输格式及事件名不变。

v5 -> v6（2026-10-15，头显独立操作）：PASSIVE/DAMPING/ESTOP 中释放左键再次发送
`standup`，使准备、激活和模式切换均可从头显完成。STANDUP 同遥控器 start 一样
重新使能 HAL 并清除 guard 锁存；guard 站起检查（电机错误、电池、外部 lowcmd）、
传输格式及事件名不变。

v4 -> v5（2026-10-15，历史安全行为）：头显不站起机器人；PASSIVE/DAMPING/ESTOP
中释放左键只显示“stand up with the remote start”提示。
站起与 HAL 重新使能由 Unitree 遥控器 start 执行。v6 已替代此行为；
当时事件名及传输格式不变。
