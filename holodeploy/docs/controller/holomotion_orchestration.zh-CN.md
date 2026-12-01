[English](holomotion_orchestration.md) | 简体中文

# HoloMotion v2 Orin 本体运行时

本页描述保留的 Orin JP5 启动器及其仅本体进程生命周期，取代历史双机采集编排流程。首次安装见[从零部署](holomotion_v2_deploy_from_scratch.md)；控制器语义与验证边界见 [v2 部署](holomotion_v2_deploy.md)。

## 入口与归属

以下路径相对于源码中的 `holodeploy` 或机器人上当前生效的 `current` payload。

```text
ops/makefiles/Makefile.operator-holomotion-g1
  -> ops/runtime/orin_jp5_session.sh
  -> ops/orin_jp5_session.py
  -> ops/runtime/holodeploy_runtime.sh body
       -> HoloRetarget sidecar
       -> holodeploy-guard: FSM, safety, Unitree HAL / LowCmd ownership
       -> holodeploy-rs: Operator XR, reference window, v2 inference, state recording
```

部署根目录（通常为 `~/ws/holodeploy`）包含 `current` 和本地 Makefile。源码树的 `Makefile.workspace` 与机器人侧 `Makefile.operator-holomotion-g1` 是不同入口，不能互换。两者在 Orin 上都使用当前仅本体会话实现。

| 在机器人部署根目录执行 | 范围 |
| --- | --- |
| `make prepare` | 准备、retarget 检查、只读 preflight 和运行时依赖检查；无本体动作 |
| `make prepare MODE=record` | 为状态录制模式准备；仍无本体动作 |
| `make policy-check` | 带 PASSIVE 门控的受控 shadow/无 writer policy 检查 |
| `make retarget-check` | 参考侧检查，不启动本体控制 |
| `make status` / `make version` | 检查归属本会话的进程/部署身份 |
| `make run` | **真机本体 VR**，要求现场确认与交互 START |
| `make record` | **真机本体 VR 加运行时状态 episode**，授权要求相同 |
| `make start` | `make run` 的兼容别名 |
| `make stop` | 操作者使机器人进入安全状态后，停止本会话 |

`run` 与 `record` 二选一，不能并行叠加。当前入口只启动本体会话所需服务。

## Profile 构造

`ops/orin_jp5_session.py` 基于 `configs/profiles/orin_jp5_holomotion_v2_operator.yaml` 生成本体 overlay。模型由 `configs/controllers/holomotion_v2.yaml` 与部署环境选择。正常 policy 周期为 20 ms，输出为 29 个关节目标。

会话显式关闭外部手部/采集服务和视频流。Record 模式启用 `recording.enabled` 与 `runtime.auto_record_on_activate`，不会启用旧采集图。不要用旧环境变量覆盖来启动已移除服务。

实时链路为 Operator XR 身体输入 → HoloRetarget → 50 Hz `reference_qpos` → motion window → v2 控制器。运行时等待配置的 sidecar 就绪并执行参考/激活门控。源不可用或过期时应诊断原因，不能绕过门控。

## 启动门控

1. 检查 payload/二进制身份、必需配置和模型产物、容器环境、推理 provider 及 retarget 就绪状态。
2. 有动作会话启动前，操作者必须确认具体机器人、模型、参考源、支撑装置、控制权及急停。启动器要求交互输入 `START`。
3. 本体运行时在释放控制权前执行 `preflight --skip-dds`。该静态检查不能代替随后完整的 preflight。
4. 经授权的 `prepare-control --confirm-real` 释放内置运动控制。**这可能在 policy 动作开始前撤掉主动支撑。**
5. 随后必须通过完整只读 DDS preflight，包括外部 LowCmd 检查。Supervisor 按顺序启动所需参考 sidecar 和 guard/policy，先等 guard 就绪再运行 policy。

不要为了测试文档运行释放控制权或真机启动命令。不得绕过 START、`--confirm-real`、固定模型哈希、参考就绪、watchdog 或独立 guard。

当前本体部署的 XR 接收、retarget sidecar、policy 和 guard 位于同一主机。控制周期、参考新鲜度和 watchdog 截止时间使用单调时间。NTP 状态与 UTC 审核结果只作诊断元数据，不阻断本体启动或运行状态记录。UTC 未同步会使日志日期时间偏移，不会改变 50 Hz 策略时钟。

## 停止与故障边界

`holodeploy-guard` 拥有机器人 FSM 和 HAL writer。`holodeploy-rs` 经 guard IPC 发送策略输出，不直接连接硬件。模型故障、IPC/心跳故障、命令过期和面向硬件的 watchdog 是独立保护路径。见[运行时架构](../../claw/architecture/details.md)。

常规 v2 HOLD 请求先执行配置的有界 STAND 准备，再交接 guard。STAND 仍进行 policy 推理；Guard HOLD 不进行。急停、damping 与故障不会等待正常过渡。

Supervisor 跟踪本会话进程，停止前验证进程身份。`stop-owned` 是本体运行时底层清理操作；`make stop` 是会话级入口。停止进程不能替代让实体机器人进入安全且有支撑的状态。

## 数据与诊断

状态 episode 包含 `meta.json`、`ticks_*.npz`、`events.jsonl`。运行输出、模型和机器人本地配置不进入源码管理。

启动失败时，按顺序定位首个失败门控：payload/容器身份、模型/provider、retarget/参考、控制权、preflight、运行时就绪。使用 `make status` 与本会话日志。不要反复重启故障控制器，也不要套用历史机器的 IP 与路径。

离线动作用 [v2 部署](holomotion_v2_deploy.md)中的 clip profile。旧 MCAP `holodeploy replay` 入口会主动报错。启动器中残留的历史字段或分支不构成支持的部署流程。
