# Operator XR HoloMotion 模式 — holodeploy.holomotion_vr/6

[English](holomotion_vr.md) | 简体中文

`kind: operator_xr`、`mode: holomotion`（`rust/crates/hd-io/src/operator/holo.rs`、
`state.rs::poll_holomotion`）。共享输入规则遵循
[holodeploy.operator_xr/7](operator_xr.zh-CN.md)。
详细说明和表格：[docs/teleop/holomotion_vr_teleop.md](../docs/teleop/holomotion_vr_teleop.zh-CN.md)。

* 输入：与 operator_xr/7 相同的 Operator SDK 1.0 快照／输入事件，遵守相同的会话、
  epoch、输入组、回中重新使能和新鲜度规则。
* 骨架输出：HoloMotion numpy-over-ZMQ 包，主题 `body_poses`，字段按顺序为：
  `body_poses` f32[24,7]（原始位置 xyz + 四元数 xyzw）、`frame_seq` i64[1]、
  `sample_t_ns` i64[1]（CLOCK_REALTIME 估计）、`mono_ns` i64[1]（主机 CLOCK_MONOTONIC
  接收时间）、`coordinate_space` u8[1]（0 godot_world、1 openxr_stage、2 xr_origin）、
  `tracking_valid` u8[1]、`grip_left`／`grip_right`／`trigger_left`／`trigger_right`
  f32[1]、`controller_analog` f32[2,4]。仅由工作线程发布；无效时按 `heartbeat_hz`
  发送 `tracking_valid = 0` 心跳。所有模拟量（包括有效包和心跳）只来自已连接、
  年龄小于 `timeout_s` 且存在控制器输入的帧，否则置零（v2）。
  解码器：`holo::SkeletonMsg::decode`。
* 参考输入：B2 `reference_qpos` 格式；遵循 `hd_io::holomotion_ref` 流规则。
* 输出：包含 13 帧 `joint_reference`／`root_reference` 窗口的 CommandFrame，
  `reference_dt = 1/fps`，不新鲜时 `extras.reference_stale = [1]`；摇杆生成
  `velocity` `[vx, vy, wz]`（`mapper.velocity`：左 y 前进、左 x 横移、右 x 转向；
  双摇杆同时按下时为 `[0, 0, 0]`；输入故障时缺省），只由控制器的站立子模式行走使用；
  不输出 locomotion、VR targets 或手部命令。`active` = 新鲜或 FSM ACTIVE；`engaged` = false。
* 就绪：已连接、有效控制器输入、有效且新鲜的身体跟踪、已就绪且未过期的参考窗口。
* 左摇杆按键在释放时切换模式：PASSIVE/DAMPING/ESTOP -> `standup`（适用 guard 站起检查；
  同遥控器 start 一样清除 guard 锁存）；HOLD -> `activate`（就绪检查）；
  ACTIVE -> `hold`；STANDUP -> 无操作。此动作配置不包含独立行走控制器。
  连接／故障后，所有数字控制必须先回中；已有 guard 激活和安全检查仍生效。
* 双摇杆按键持续按住**超过 0.3 秒** -> `estop`，回中重新使能前只触发一次。
  一旦同时按下，立即取消待处理的左键模式点击，即便组合按键很短。
  需要新鲜且持续推进的控制器输入；不完整输入组或过期采样不能维持计时器。
  身体跟踪丢失不会抑制有效停止。ESTOP 优先于模式／记录手势。
* 右 A 上升沿 -> `collect_toggle`（robot_stream/2 代码 7）：开始、停止并等待结果、确认成功。
  右 B -> `collect_failure`（代码 8）：仅确认已停止片段失败。无需 grip 修饰键；
  按钮共享一秒防抖。采集器至少在停止完成一秒后接受结果确认。
  运行时自身的控制日志记录器忽略这些事件。显式 ESTOP 请求即使身体 FSM 已是 PASSIVE，
  也会导出代码 9。
* ACTIVE 中的跟踪／输入／会话／参考故障会冻结，并在 `freeze_timeout_s` 后请求 `hold`，
  不会请求 damping。
* 混入（`blend_in_s`，默认 1.0）：ACTIVE 之外将窗口固定为实测机器人姿态；
  激活及冻结恢复后，对每个窗口行使用 smoothstep 渐变；0 表示不改帧。
* `info.contract_version = holodeploy.holomotion_vr/6`。
* v5 -> v6（2026-10-17，站立行走）：帧携带摇杆 `velocity`（站立子模式行走，
  控制器 `stand_walk`）。手势、传输格式及事件名不变。
* v4 -> v5（2026-10-15，用户决定使用头显独立操作）：在 PASSIVE/DAMPING/ESTOP 中
  释放左键再次发送 `standup`（v3 行为），使准备、激活和切换均可在头显中完成。
  STANDUP 同遥控器 start 一样重新使能 HAL 并清除 guard 锁存；站起检查（电机错误、
  电池、外部 lowcmd）不变。传输格式及事件名不变。
* v3 -> v4（2026-10-15，安全调整）：头显不执行站起；在 PASSIVE/DAMPING/ESTOP 中
  释放左键不发送事件，只提示“stand up with the remote start”。站起和 guard 锁存释放
  （HAL 重新使能）由 Unitree 遥控器 start 执行。事件名和传输格式不变，仅停止发送该事件。
* v2 -> v3（2026-10-13）：左键切模式、A 开始／停止／确认、B 失败、双摇杆超过 0.3 秒
  ESTOP。骨架布局及 trigger 轴不变。
* v1 -> v2（2026-10-11）：片段手势改为 `collect_*` 事件（v1 为 `episode_toggle`／
  `episode_discard`）；帧过期／断连／缺少输入时将模拟量置零。

骨架字段、参考规则、就绪、手势、冻结／hold 或混入语义变更必须更新版本和测试
（`operator/holo_tests.rs`、`hd-app/tests/operator_holomotion.rs`）。

原始骨架传输使用共享 operator_teleop/1 约定，传输格式不变。
重定向／参考处理仍为 HoloMotion 专用。
