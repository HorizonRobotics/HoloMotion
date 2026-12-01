[English](holomotion_vr_teleop.md) | 简体中文

# HoloMotion 全身 VR 遥操作

当前 v2 部署使用 Operator XR 头显、HoloRetarget sidecar 和 `holomotion_link` 控制器。保留的 v1.4.1 `holomotion_motion` 控制器共用参考传输，但观测契约不同。本页描述共享输入/模式行为；[v2 部署](../controller/holomotion_v2_deploy.md)定义真机验收边界。SuperMimic 实时 wrapper 有独立窗口与掉线行为，见 [SuperMimic](../controller/supermimic_hour1.md)。

```text
headset <-> Operator SDK <-> holodeploy-rs (operator_xr, mode: holomotion)
  worker PUB :6003 body_poses -> HoloRetarget sidecar at 50 Hz
  sidecar PUB :6002 reference_qpos -> RefStream -> 13-frame QposRing
  -> blend-in -> CommandFrame.joint_reference/root_reference -> controller
```

实现：`rust/crates/hd-io/src/operator/holo.rs`（骨架发布与 HoloState）、`operator/state.rs`（`poll_holomotion`）、`operator/mod.rs`（socket/worker）、`hd-io/src/holomotion_ref.rs`（编解码、RefStream、接收与 blend）。契约：[holodeploy.holomotion_vr/6](../../contracts/holomotion_vr.md)。

## 骨架输出

两个流均为单个 ZMQ frame：topic 字节、1280 字节 NUL 填充紧凑 JSON header，以及按字段顺序排列的小端数组。Header 标识版本 1、`endian: le`、count 和各字段的 name/dtype/shape。Rust packer 与 HoloMotion `pack_numpy_message` 逐字节相同；golden fixture 为 `rust/crates/hd-io/tests/data/holomotion_skeleton_packet.bin`。

骨架 PUB **bind** `tcp://127.0.0.1:6003`，topic `body_poses`，SNDHWM 1 和 CONFLATE。只有 worker 发布。每个推进的有效 body sample 发一条；断连、过期（> `timeout_s`）、骨架无效或 body sample 停止推进时，以 `heartbeat_hz`（默认 10 Hz）发 `tracking_valid=0` 心跳。有效追踪要求活动的 `pico_bd_24`、24 个唯一且被追踪的关节、所需 6DoF flags（`flags & 0xA`、`flags & 0x5`）、有效有限姿态、单位四元数及匹配坐标空间。

| 字段 | 类型/形状 | 含义 |
| --- | --- | --- |
| `body_poses` | f32 `[24,7]` | SDK/SMPL 顺序的 xyz 米 + **xyzw** 四元数，上游不做基变换；心跳中为零 |
| `frame_seq` | i64 `[1]` | 每个新 sample 的 SDK receive sequence，SDK 会话重启时重置；心跳重复最后值 |
| `sample_t_ns` | i64 `[1]` | CLOCK_REALTIME sample 时间估计：now − SDK receive age −（frame 时间戳 − body sample 时间戳）；心跳为零 |
| `mono_ns` | i64 `[1]` | 主机 CLOCK_MONOTONIC 接收时间（now − receive age），心跳时为发布时间；sidecar 使用同主机时钟判断过期 |
| `coordinate_space` | u8 `[1]` | 0 godot_world、1 openxr_stage、2 xr_origin |
| `tracking_valid` | u8 `[1]` | 1 为样本，0 为心跳/重置请求 |
| `grip_left`、`grip_right` | f32 `[1]` | Grip 模拟量；未知、过期、缺失或心跳时为零 |
| `trigger_left`、`trigger_right` | f32 `[1]` | 相同有效性规则的扳机模拟量；兼容手部输入 |
| `controller_analog` | f32 `[2,4]` | 左/右行依次为 trigger、grip、primary_x、primary_y |

报文含十字节 topic 共 2036 字节。当前仅本体部署不会因模拟字段而启动手部驱动。

## 参考输入与时序

参考 SUB **connect** `tcp://127.0.0.1:6002`，topic `reference_qpos`。`reference_qpos` 为 f32 `[36]`：root xyz、root **wxyz** 和 29 个机器人顺序关节角。`frame_index` 为 i64 sidecar 50 Hz slot。可选 `timestamp_realtime`、`timestamp_monotonic`、`retarget_ms`、`source_frame_seq` 提供遥测；`source_age_ms` 等未使用字段会被忽略。

共享 RefStream 忽略重复帧、填补不超过 `max_gap_fill`（5）的间隙；大间隙、索引回退或过期后重新收到报文会重建 ring，要求重新填入 13 个新鲜帧。`stale_after_s`（0.6 s）无新帧即过期。Sidecar 在 tracking 无效或骨架 age 超过 0.2 s 时停止输出，但 slot index 继续推进，因此充分间隙后的恢复会重建窗口，避免拼接两段动作。

13 行依次为过去、当前、十个未来帧与导数尾帧。在 50 Hz 下当前行比最新输入落后 11 slot（220 ms）；十个未来行对应当前偏移 1…10，尾帧供最后中心差分使用。排队延迟与头显、重定向、可选骨架插值及网络延迟分别计算。v2 读取配置中的未来行子集；此传输窗口不改变模型历史长度。

## 模式与保护

| 情况 | 行为 |
| --- | --- |
| HOLD 中参考未就绪 | 以断连/追踪/priming/stale 原因拒绝激活，窗口标记 `reference_stale` |
| 新鲜追踪/输入及完整新鲜窗口 | 源允许激活；控制器和 guard 继续执行各自门控 |
| 遥操丢失追踪、手柄输入或参考 | 标记参考过期，控制器冻结最后当前姿态；推理与 cache 继续 |
| 在 `freeze_timeout_s`（2 s）内恢复 | 仅从重建的新鲜窗口恢复，并做 blend-in |
| 冻结达到超时 | 默认 `on_freeze_timeout: keep` 锁存 KEEP；选 `stand` 则请求 STAND |
| 双摇杆按住 >0.3 s | ESTOP，追踪丢失/blend 时也有效；取消同 tick 模式手势 |
| 遥控器 select 或 L2+R2 | HAL 急停；L1 damp 与 B HOLD 保留 |

STAND 使用控制器默认姿态参考，无需头显。Guard FSM 仍为 ACTIVE，runtime/source 状态另标 stand 子模式。从 HOLD 按遥控器 A 或左摇杆单击，经含腿误差检查的 guard 激活门控进入 STAND。从 STAND 左摇杆单击，经正常 source/controller 门控进入遥操。从遥操按遥控器 A 或左摇杆单击回 STAND。遥控器 B 回 HOLD。STANDUP 在 ramp 完成前忽略模式单击。

内建参考使用重复默认关节与直立 root，高度为配置的 `stand_height`（保留 v1.4.1 默认 0.79 m）。过渡时长由控制器决定。v1.4.1 使用 `stand_blend_s`；当前 v2 另为普通 HOLD 提供有界 STAND 准备和力矩连续交接。每次 stand/teleop 切换都对齐机器人 heading 重新捕获 yaw，保留 KV。STAND 继续策略推理；Guard HOLD 停止策略。故障、急停及 damping 保留即时保护路径。

当前 v2 没有 stand-walk 步态。保留的 v1.4.1 `stand_walk` 步态库和历史背包仿真属于独立控制器能力；其摇杆 gain 与仿真结果不构成 v2 行为证据。

HTTP `stand` 属于动作事件，要求 `allow_motion_events`；不支持的控制器会拒绝。Stand/teleop 切换按配置的录制策略分段自动运行时录制。状态录制不会启用外部数据集采集服务。

## 遥操中断后的 KEEP

KEEP 仍处于 ACTIVE，由 HoloMotion 控制并保持最后姿态。即使 tracking 恢复，参考仍过期，直到主动重新进入。头显显示 `Keep: waiting for tracking` 或 `Keep: L-click = teleop`。左摇杆单击要求新鲜追踪和完整窗口，否则报告 `teleop refused in KEEP: ...`。遥控器 A 仍进入 STAND；B HOLD、L1 damp 与急停行为不变。

重新进入使用 `RefBlend::enter_from_held`，`blend_in_s: 0` 时也执行。最大关节距离不超过 `entry_close_rad`（0.2 rad）时 ramp 为 `entry_close_s`（0.3 s）；否则用距离 / `entry_rate_rad_s`（1 rad/s），限制在 max(blend_in_s, entry_close_s) 与 `entry_max_s`（3 s）之间。日志报告距离和 ramp。遥测含 `human_source/keep`、`keeps`；KEEP 中 robot-stream `reference_stale` 保持 true。

## Blend-in

`holomotion.blend_in_s` 默认 1.0 s（零关闭普通 blend）。`BlendIn` / `RefBlend` 避免激活/恢复时参考突变：

- 非 ACTIVE 时将关节和 IMU roll/pitch 固定到实测姿态。基座高度未知，保留实时参考高度；录制的 HOLD 参考因此反映实测姿态。
- 首个 ACTIVE tick 使用固定帧，并从该 anchor 开始 ramp。
- 恢复以最后新鲜输出的当前行为 anchor，与冻结姿态一致。
- 第 k 行表示 now + (k−1)·dt，使用 `alpha=smoothstep((t_k−t_start)/blend_in_s)`。未来行提前，同一参考时刻跨窗口保持相同 alpha。
- 关节与 root 高度线性混合；roll/pitch 从 anchor 做 slerp，保留实时 yaw 及控制器对齐。Root xy 不变；策略观测有限差分速度。
- 最旧行达到 alpha 1 时结束。零时长输出与原始窗口逐 bit 一致，测试为 `blend_off_is_bitwise_the_raw_window_even_with_robot_state`。

`kind: zmq_reference` 支持相同机制，默认时长为零。HOLD 输出固定；启用后在激活和恢复时 ramp。SuperMimic 实时适配器要求零 blend，因为其导出特征必须单独一致重建。

## 配置

```yaml
sources:
  operator:
    kind: operator_xr
    mode: holomotion
    coordinate_space: godot_world
    timeout_s: 0.2
    holomotion:
      skeleton_endpoint: tcp://127.0.0.1:6003
      skeleton_mode: bind
      skeleton_topic: body_poses
      heartbeat_hz: 10
      reference_endpoint: tcp://127.0.0.1:6002
      reference_mode: connect
      reference_topic: reference_qpos
      fps: 50
      stale_after_s: 0.6
      max_gap_fill: 5
      rcvhwm: 1000
      freeze_timeout_s: 2.0
      blend_in_s: 1.0
```

当前 v2 fragment 为 `configs/profiles/operator_holomotion_v2.yaml`。按需使用 `sim_holomotion_v2_operator.yaml`、`real_g1_holomotion_v2_operator.yaml` 或其 `_shadow` 版本。`HOLOMOTION_SKELETON_ENDPOINT`、`HOLOMOTION_ZMQ_ENDPOINT`、`OPERATOR_COORDINATE_SPACE` 覆盖端点/空间；sidecar 必须同步修改。Preflight 还检查骨架 PUB 端口。

工作站仿真先构建 `hd-py`、启动 [sidecar](holoretarget_sidecar.zh-CN.md)，再执行：

```bash
HOLODEPLOY_VIEWER=true .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2_operator.yaml --backend rust
```

真机启动按 [Orin 会话流程](../controller/holomotion_orchestration.zh-CN.md)，有动作前立即取得授权。Loopback 头显仅为开发 fixture，结果不能作为真实头显验证。

### 开发用 loopback 头显

上面的 sidecar 和 MuJoCo profile 运行后，在工作站第三个终端使用合成头显：

```bash
cargo run --release --manifest-path rust/Cargo.toml -p hd-app --example operator_loopback_headset -- \
  --left-click-at 6 --left-click-at 8 --wave-at 10 \
  --tracking-off-at 20 --tracking-off-for 3 --left-click-at 26 --duration 35
```

最初两次单击在仿真脚本起立后分别请求 STAND、遥操。Fixture 开始挥手、中断追踪三秒，再请求从 KEEP 重新进入。实际门控仍生效，定时不保证激活成功。`--host` / `--port` 选择源端点（默认 127.0.0.1:63901）。`--replay /path/to/skeleton.npz` 改为循环播放 float32 `[N,24,7]` 的 `body_poses`，需显式 `rate_hz`。`--coordinate-space openxr_stage` 要求源同步设置 `OPERATOR_COORDINATE_SPACE=openxr_stage`。`--estop-at T` 发 400 ms 双摇杆组合。这些命令仅用于 MuJoCo/null HAL 开发设置，不得指向真实机器人会话。

## 遥测与测试

除 [Operator 诊断](operator_xr.zh-CN.md)外，`human_source/<key>` 提供 `skeleton_fps`、`skeleton_sent`、`skeleton_heartbeats`、`skeleton_send_drops`、`ref_fps`、`ref_age_s`、`ref_ready`、`ref_stale`、`ref_frames`、`ref_dup`、`ref_gap_frames`、`ref_resets`、`ref_rx`、`ref_bad`、`ref_overflow`、`ref_discarded`、`ref_frame_index`、`ref_source_frame_seq`、`retarget_ms`、`frozen`、`freeze_s`、`freezes`、`hold_requests`、`recoveries`、`blend_active`、`blend_alpha`、`blends`。`info.input_status` 给出 live/frozen/拒绝原因。历史名称 `hold_requests` 还计数冻结超时的 stand 请求。

```bash
cd rust
cargo test -p hd-io
cargo test -p hd-app --test operator_holomotion
cargo test -p hd-app --test operator_profiles
```

测试覆盖 wire golden、发布、门控、冻结、KEEP、恢复、ESTOP、blend，以及 loopback SDK 头显/假 sidecar/null HAL 集成。历史 v1.4.1 测量和吊架观察仅适用于记录中的版本与 profile。

## 剩余验证边界

- 实际 body sampling 可慢于广播帧率。2026-10-14 调查发现，上游 30 Hz limiter 在 72 Hz 或 48 Hz 会话传输下量化为 24 Hz。Worker 依据 body sample 时间戳去重，不用 receive sequence 伪装采样。部署 APK 和真实采样频率仍需确认；见参考质量调查。
- 恢复会重置 sidecar 地面校准、步长限制和 root 四元数连续性。Root 姿态可能跳变；仅参考恢复不会自动重新对齐大 yaw 漂移。
- 激活时没有基座高度 anchor，保留实时高度。
- 冻结策略推理、KEEP、STAND、HOLD 是不同控制状态。历史仿真或无 fault 状态不能证明地面稳定性或硬件验收。
- 运行时 episode 不会自动保留全部原始骨架/参考报文。复现需要正确模型、profile 和参考产物；产物保存在 Git 外，并遵守源数据分发限制。
