[English](operator_xr.md) | 简体中文

# HoloMotion 的 Operator XR 接入

Rust 运行时提供原生 `operator_xr` 人类输入源。当前 HoloMotion 部署选择 `mode: holomotion`：头显骨架送入 HoloRetarget，返回的 `reference_qpos` 组装为动作窗口。Wire 格式、模式、冻结与恢复见 [HoloMotion VR](holomotion_vr_teleop.zh-CN.md)。Python 提供 MuJoCo HAL 和开发工具；机器人侧输入源原生运行。

## 在 Pico 上安装 Operator

我们使用 Pico 上的 Operator 进行真机遥操测试。

在头显上开启开发者模式和 USB 调试，用 USB 连接工作站并在头显内确认调试授权。从 [Operator Releases](https://github.com/lovemoon-ai/operator/releases)下载 `-pico.apk`，用 Android Platform-Tools 安装。下面的文件名是示例。

```bash
adb devices
adb install ./Operator-v0.1.3-pico.apk
```

需要从源码构建时，按 [Operator 的构建与安装指南](https://github.com/lovemoon-ai/operator/blob/main/claw/develop/build-app.md)操作。正式部署请使用与对应部署包一起验证过的头显版本。

## SDK 依赖

SDK 包名为 `operator-xr` 1.0.0，导入名 `operator_xr`。固定源码提交为 `7a932917b0b6ffb249c337e4b7f9ff6d7f33ebd2`，包含 Blueprint `menu_select` primitive（合并 `ce90c64`）。记录的头显 APK 为 v1.0.1；上游 VERSION 仍为 1.0.0，且没有 v1.0.1 tag。源码 pin 独立于版本标签确定实际 SDK。

相比前一 pin `b971ba224a44a7beb58b0e425254f8c0425186b7`，变化只涉及 `teleop-protocol/src/blueprint.rs` 和生成的 `blueprint_spec.rs`（spec sha256 前缀 `5df3bac1`）。其余 38 个运行时文件、XR 状态/输入/会话代码和命令映射保持一致。`SOURCE.json` 保留前一 pin 的审查来源。Rust、Python、C/C++ 共用上游核心；本接入使用 Rust API：`XrSession`、`BridgeConfig`、`FrameSnapshot`、`InputEvent`、`SessionStats`。

审查证据及尚未完成的设备验证见 Operator 验证。文档和交付元数据不能替代实际 SDK 源码 pin。

## Profile 与启动

| Profile | 用途 |
| --- | --- |
| `sim_holomotion_v2_operator.yaml` | MuJoCo，经重建的 `hd-py` 运行 Rust |
| `real_g1_holomotion_v2_operator.yaml` | 无背包 G1 实时本体控制，process guard |
| `real_g1_holomotion_v2_operator_shadow.yaml` | 实机状态输入与无动作 shadow HAL |
| `orin_jp5_holomotion_v2_operator.yaml` | Orin 仅本体会话基础配置，关闭采集 UI 和视频流 |

Profile 将 Operator 源与对应控制器/HAL 组合，继承 guard、watchdog、远程急停、模型 pin、状态录制及 HTTP 动作权限。使用 Rust 后端；冻结的 Python 控制循环没有原生 Operator 源。

工作站准备后，构建扩展并检查仿真配置：

```bash
make rust-py
.venv/bin/holodeploy validate configs/profiles/sim_holomotion_v2_operator.yaml
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2_operator.yaml
```

仿真需要独立运行参考 sidecar；Python 仿真 CLI 不会自动启动。将兼容头显连接到广播的会话（`$HD_ROBOT_NAME`，默认 `holodeploy`），开启身体追踪，先松开所有数字按钮再使用控制。Preflight 检查源配置、G1 关节顺序和输入端口可用性；不证明真实头显追踪或参考已经就绪。

机器人准备、控制权释放及 guard/policy 启动见 [Orin 本体运行时](../controller/holomotion_orchestration.zh-CN.md)与 [v2 部署](../controller/holomotion_v2_deploy.md)。任何有动作的命令都必须在执行前立即取得明确授权。

## 输入与保护

| 输入 | HoloMotion 行为 |
| --- | --- |
| PASSIVE、DAMPING 或 ESTOP 中左摇杆单击/释放 | 请求 standup；在 guard 门控下释放急停锁存 |
| HOLD 中左摇杆单击/释放 | 进入控制器 STAND 参考 |
| STAND 中左摇杆单击/释放 | 通过参考/激活门控后进入遥操 |
| 遥操中左摇杆单击/释放 | 返回 STAND |
| 双摇杆按住 >0.3 s | ESTOP；取消待执行模式/录制手势 |
| 遥控器 `start`、`A`、`B`、`L1` | 起立、STAND、HOLD、damp |
| 遥控器 `select` 或 `L2+R2` | 急停 |
| 食指扳机 | 模拟量保留在骨架流中 |

当前无背包入口支持[公共摇杆行走](../controller/joystick_replay.zh-CN.md)：R1 选择行走。v2 遥操模式下，遥控器 A 请求 STAND。松杆站稳后，头显左摇杆单击返回新鲜跟踪。离线动作模式用 A 激活播放。头显 A/B 采集手势和手部模拟字段保留为兼容接口；当前仅本体会话不启动独立采集服务或手部驱动。运行时状态 episode 由 `make record` 录制。

连接、输入丢失或保护性切换后，所有数字按钮必须先回到中立。完整 SDK 输入组保留短按，ESTOP 优先。左摇杆模式切换发生在释放时，使双摇杆组合能取消单击；即使很短的双击组合也会取消待执行单击。身体追踪丢失时有效急停仍可用。

两个手柄重新允许中立输入前，必须有已知输入成员、非零输入时间戳以及明确的 `ax_button`、`by_button`、`primary_click` 电平。缺手柄/键、显式空输入和未知 presence 都不能算中立。临时未知输入时 SDK 保留已知基线，不伪造释放；应用立即清空 held/chord 状态，并再次要求中立。基线耗尽后就绪无效，直到重连后的推断恢复。输入故障取消待激活请求；仅追踪恢复不会自动激活。

Python 原始/离线解析中，`{}` 表示存在、采用默认 pose/input 的手柄；缺失或 null 仍为 `None`。存在不证明追踪或输入有效，应检查 `pose.valid` 与 SDK presence 元数据。普通 parser 没有 receipt 元数据，应在默认规范化前保留左右输入对象原始成员关系。Rust 源直接使用 snapshot/event 元数据。

## 坐标、时间戳与新鲜度

HoloMotion 要求活动、有效的 `pico_bd_24` 骨架，24 个唯一且被追踪的关节、有限姿态、单位四元数、匹配坐标空间和持续推进的 body sample。Wire 姿态为 xyz 米和 **xyzw** 四元数；运行时机器人向量采用机器人关节顺序和 **wxyz**。基变换由 HoloRetarget 执行；Operator 骨架发布保留 SDK 姿态。

`mode: holomotion` 接受配置的 `godot_world`、`openxr_stage` 或 `xr_origin`。未知或不匹配空间被拒绝；该源不证明任意骨架兼容。需要的 body、bone、controller 时间戳必须非零且单调。仅 frame ID 重复与否不能证明 sample 新鲜度。

Worker 线程拥有 SDK socket 等待与锁、snapshot 和有界数字事件队列。控制线程尝试自己的 cache 锁而不等待。Age 通过公开的 `snapshot_age_ns` / `frame_age_ns` API 计算，并核对 SDK instance/run 时钟域。可信事件 receipt 仅在匹配 snapshot 域中比较；不将 event/stats 时间戳与无关外部时钟相减。即使 worker 停滞，控制 cache 仍用本地经过时间推进 SDK age。`FrameSnapshot.age_ns` 单独只表示捕获时的年龄。

Linux monotonic 时间不计 suspend。通过带区间界限的 CLOCK_BOOTTIME 与 CLOCK_MONOTONIC offset 检查，在主机恢复后使 readiness 无效，并用 offset 边界考虑本地时钟抢占。缓存追踪不能在 suspend 后直接恢复动作。客户端时钟可发现个别 sample 冻结，但 v1 时间戳不能独立证明硬件采样持续推进。默认源超时为 0.2 s。

断连、追踪过期/冻结/无效、队列丢失或 SDK/连接 generation 改变都会清除 readiness。HoloMotion 使用参考冻结/KEEP 路径；SuperMimic wrapper 请求 HOLD，要求新窗口后重新激活。同 tick 的保护事件优先于 standup、hold、activate。

## 头显 Blueprint UI

契约：[holodeploy.operator_blueprint/1](../../contracts/operator_blueprint.md)。实现：`rust/crates/hd-io/src/operator/ui/`。配置： [Operator source](../../configs/sources/operator_xr.yaml)中的 `sources.operator.blueprint`。

保留 UI 显示机器人状态、模式、策略帧率和拒绝告警。它没有 runtime handle，不能发送 standup/activate/hold/damp/estop。动作控制权继续由既有手势、遥控器、guard 和 HTTP 权限管理。当前 Orin 本体 profile 使用 `collection: off`：右灯显示 `No rec`，不显示采集 outcome 提示或 Task 菜单。`make record` 的运行时状态录制独立于历史采集 UI。

| 元素 | 行为/数据 |
| --- | --- |
| 左手柄灯 | Guard FSM、源模式、冻结状态及当前左摇杆作用；E-STOP 红闪；1 s 无控制 tick 显示 `Control ?` |
| 右手柄灯 | 当前仅本体会话显示 `No rec` |
| 状态栏 | 模式与策略 tick 实测频率；非 ACTIVE 显示 `--Hz`，刚开始计量或循环停滞时显示 `?Hz` |
| 帧率告警 | 1 s 窗口的 ACTIVE tick 频率取整；低于 `rate_low_hz`（45 Hz）时状态栏变红，ESTOP 也变红 |
| 告警 | 非阻塞的 guard/source 拒绝原因；通常显示 5 s |

Blueprint 发布、HTTP 轮询和头显事件运行在独立 `<source>-ui` 线程。控制 tick 仅写少量原子量；拒绝提示用 `try_lock`，锁不可用则丢弃。离散变化发布最小间隔为 0.1 s；连续量最多 `publish_hz`（默认 2 Hz）；状态没变不重发。

发布前，SDK `Blueprint::retain_supported` 去掉不支持的 primitive/属性/绑定及其 state key，仅记一次日志。不支持 `blueprint_v1` 时不发 UI，输入仍工作。发布失败每 2 s 重试，不断开命令源。历史任务菜单兼容 `select`（`menu_select`）和 `rows`（`menu_item`，默认最多 12 行）；这些接口不会在当前版本启用采集服务。

```yaml
sources:
  operator:
    blueprint:
      enabled: true
      collection: "off"
      publish_hz: 2.0
      rate_low_hz: 45
```

UI 文字为英文。字体、布局与真实 APK 交互需要设备验证，loopback 不能证明。SDK 中的视频流元数据是接口；当前本体 profile 不提供摄像头流。

## 诊断与验证

Episode/HTTP 诊断包括 `connected`、`calibrated`、`stream_mode`、`frame_age_s`、SDK/session generations、`receive_sequence`、frame/error counts、lost-input counts、`left_input_present/right_input_present`、`input_baseline_exhausted/input_baseline_overflows`、`input_status`。HoloMotion 参考/冻结计数见 [HoloMotion VR](holomotion_vr_teleop.zh-CN.md)。映射契约是 [holodeploy.operator_xr/7](../../contracts/operator_xr.md)，继续复用既有 CommandFrame 和 episode 编解码器。

```bash
cd rust
cargo test --locked -p hd-io operator
cargo test --locked -p hd-runtime --test source_activation
cargo test --locked -p hd-app --test operator_profiles
cargo clippy --locked --workspace --exclude hd-py --all-targets -- -D warnings
```

测试覆盖 SDK wire 握手、短按、断连/重连、端口释放、无效/冻结 sample、队列溢出、按住的键、组合键优先级、激活门控、UI 帧率/告警行为及继承的 profile 安全。Loopback/软件结果不能作为真实头显或机器人验收。历史验证只适用于证据中固定的 SDK、控制器、profile 和机器。
