# Operator 头显 UI 约定 — holodeploy.operator_blueprint/1

[English](operator_blueprint.md) | 简体中文

当前 HoloMotion 身体会话设置 `sources.operator.blueprint.collection: off`，
不启动外部采集或视频流。本文描述身体会话 UI。
兼容任务／采集字段仍由源码定义，不构成受支持的采集流程。
此范围说明不改变传输格式或其版本。

原生 `operator_xr` 来源发布机器人侧 Operator Blueprint。
传输格式：Operator SDK `operator.blueprint.v1`／`operator.blueprint_state.v1`／
`operator.blueprint_event.v1`；能力 `blueprint_v1`。
实现：`rust/crates/hd-io/src/operator/ui/`；配置：
`sources.operator.blueprint`（[operator_xr.yaml](../configs/sources/operator_xr.yaml)）。
用户文档：[Operator XR 头显 UI](../docs/teleop/operator_xr.zh-CN.md)。

## 范围和安全

* UI 显示状态。其线程不持有运行时句柄，不能发送 FSM、片段或采集启停事件。
  站起、激活、模式切换、急停和记录控制仍由已有头显手势
  （[operator_xr.md](operator_xr.zh-CN.md)）、遥控器、guard 及 HTTP 路径负责。
* 由独立 `<source>-ui` 线程发布，不在控制线程发布。
  控制端使用 relaxed 原子操作写 `ControlShared`；拒绝警报通过 `try_lock` 传递，
  锁竞争时丢弃警报。控制线程不调用 SDK、HTTP 或阻塞锁。
* 离散变化（控制灯、状态栏或提示）立即发布，但受 `min_interval_s`（0.1 秒）限制。
  连续值（实测速率）最多按 `publish_hz`（2 Hz）发布。状态不变时不重复发布。

## Blueprint

`blueprint_id: holodeploy.operator`；`revision` 初始为进程启动的 Unix 秒数，
每次重新发布时增加，包括状态更新被拒后重建。

| id | 类型 | 锚点 | 绑定 |
| --- | --- | --- | --- |
| `control_lamp` | status_lamp | left_controller | `state`=`control.lamp_state`，`text`=`control.lamp_text` |
| `collect_lamp` | status_lamp | right_controller | `state`=`collect.lamp_state`，`text`=`collect.lamp_text` |
| `alert_prompt` | label | head | `text`=`control.alert_text`，`visible`=`control.alert_visible` |

`video_panel: false` 省略视频面板。`collection: off` 省略结果提示及任务菜单。
保留采集状态灯不会启动采集器。

## 兼容和降级

`Blueprint::retain_supported` 将候选界面限制为所链接 SDK 规范支持的内容。
被删除条目只记录一次日志，其状态键永不发布，因为 SDK 拒绝未绑定状态。
无 `blueprint_v1` 的头显经 SDK 协商后不接收 Blueprint，但命令来源仍正常工作。
旧版规范丢弃未知条目。发布失败后每隔 2 秒重试，不影响命令。
任务菜单兼容逻辑在源码中实现，不属于当前身体 UI 范围。

## 身体会话状态

| 键 | 值 |
| --- | --- |
| `control.lamp_state` | `unknown`、`passive`、`damping`、`standup`、`hold`、`teleop`、`frozen`、`estop`；超过 `stale_after_s`（1 秒）无控制 tick 时为 `unknown` |
| `control.lamp_text` | 模式及该模式的左键手势，例如 `Hold: L-click = activate` |
| `ui.status_text` | `<mode> \| <rate> \| <collection>`；ACTIVE 中以 1 秒窗口统计整数 Hz 控制频率；`--Hz` 表示策略未运行，`?Hz` 表示未知（ACTIVE 首秒或循环过期） |
| `ui.status_state` | ESTOP 或频率低于 `rate_low_hz`（45）时为 `error`；其他实现值含 `ready`、`recording`、`finishing`、`not_ready`、`connecting`、`not_recording` |
| `collect.lamp_state`／`_text` | 采集关闭时为 `off`／`No rec`；不轮询采集器状态 |
| `control.alert_visible`／`_text` | FSM 请求被拒／取消（`CommandSource::notify_refused`）或通知包含 `ignored`／`refused` 后显示 `alert_s`（5 秒）；文本不超过 120 字符 |

采集关闭模式从不联系外部采集器。任务选择兼容事件不授权驱动机器人，
也不在此部署中启用外部采集。组件 ID、状态键、词汇或接受动作改变时，
必须更新版本及 `hd-io/src/operator/ui/{tests,wire_tests}.rs` 中的对应测试。
