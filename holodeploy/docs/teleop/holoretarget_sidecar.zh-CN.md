[English](holoretarget_sidecar.md) | 简体中文

# HoloRetarget 参考 sidecar

Sidecar 将原始 PICO 骨架转换为 50 Hz G1 `reference_qpos`。当前 HoloMotion 本体部署支持 Rust CPU 求解器 `holodeploy-retarget-rs` 和保留的 Python GPU 实现 `python -m holodeploy.retarget`。应显式选择部署实现；求解器可用本身不构成目标设备或真机验收。

```text
Operator XR worker PUB :6003 body_poses
  -> sidecar SUB connect -> IK / sequence state at 50 Hz
  -> sidecar PUB :6002 reference_qpos
  -> operator/zmq_reference consumer -> HoloMotion controller
```

Rust 实现：`rust/crates/hd-retarget` 与 `hd-retarget-sidecar`；架构见 [Rust retargeting](../../claw/architecture/hd_retarget.md)。Python 实现：`python/holodeploy/retarget/`（`wire.py`、`sidecar.py`、`backend.py`、`synth.py`、`cli.py`）。共享配置：`configs/retarget/holoretarget.yaml`。工具包括 `scripts/replay_skeleton.py`、`make_skeleton_fixture.py`、`retarget_bench.py`、`retarget_ab.py`。

## 输入契约

两个流都使用 topic 字节 + 1280 字节 NUL 填充 JSON header + 按字段顺序排列的小端数组。Header 声明版本 1、endian `le`、count 和字段 name/dtype/shape；支持标量编码 `f32`、`f64`、`i32`、`i64`、`u8`、`bool`。

骨架 SUB connect `tcp://127.0.0.1:6003`，topic `body_poses`，CONFLATE（最新优先）。

| 字段 | 类型/形状 | 含义 |
| --- | --- | --- |
| `body_poses` | f32 `[24,7]` | PICO/SMPL 顺序，xyz 米 + **xyzw**；原始 SDK 右手 y-up 姿态 |
| `frame_seq` | i64 `[1]` 或标量 | 必需发送端 sample sequence；序号变化表示新 sample |
| `sample_t_ns` | i64 `[1]` | 采样时间，供遥测 |
| `mono_ns` | i64 `[1]` | 同主机 CLOCK_MONOTONIC 接收/采样时间，用于 age；零则回退本地接收时间 |
| `coordinate_space` | u8 `[1]` | 0 godot_world、1 openxr_stage、2 xr_origin；接受集合可配置，变化重置 sequence |
| `tracking_valid` | u8 `[1]` 或 bool | 零立即停止输出 |
| `grip_left`、`grip_right` | f32 `[1]` | 可选；IK 忽略 |

PICO adapter 将位置 `(x,y,z) -> (x,-z,y)`、朝向 `Rx(+90°)*q` 转为 z-up；上游不应预先转换。错误 topic/header/大小、尾随字节、缺姿态/sequence、错误 shape、NaN/Inf、位置绝对值超过 100 m、零四元数和未知坐标空间会被拒绝并计为 `bad`。Tracking-invalid 心跳不检查姿态有效性。

## 输出契约

参考 PUB bind `tcp://127.0.0.1:6002`，topic `reference_qpos`。报文匹配 `hd-app/src/zmq_reference.rs` 解码器和独立 golden fixture `python/tests/fixtures/retarget/reference_qpos_golden.bin`。

| 字段 | 类型/形状 | 含义 |
| --- | --- | --- |
| `reference_qpos` | f32 `[36]` | Root xyz 米、归一化且半球连续的 **wxyz**、G1 机器人/URDF 顺序的 29 关节角（`UNITREE_G1_29DOF_NAMES`） |
| `frame_index` | i64 `[1]` | 50 Hz slot，即使不发布也推进 |
| `timestamp_realtime` | f64 `[1]` | 发布时间 `time.time()` |
| `timestamp_monotonic` | f64 `[1]` | 发布时 monotonic 时间 |
| `retarget_ms` | f64 `[1]` | IK 调用耗时 |
| `source_frame_seq` | i64 `[1]` | 使用的输入骨架 sequence |
| `source_age_ms` | f64 `[1]` | 此 tick 的骨架年龄 |

## 时序与 sequence 规则

- 第 k 个 tick 目标为 `t0+k/50 s`，`frame_index=k`。超出一个周期的 overrun 跳到当前 slot（`skipped_slots`），保持墙钟网格。
- 最新优先模式每 tick 使用最新有效骨架；对更快输入做抽取，不伪造硬件 sample。
- Rust `interp_delay_ms>0`（配置默认 30 ms）在拟合的 `frame_seq` 时钟上，对 now 减延迟处的两侧骨架插值。拟合使用两秒接收时间的下包络。前 16 样本或无法及时获得插值区间时用最新优先。72 Hz 索引假设必须与实际采样一致；接收率不代表采样率。计数为 `interpolated`。
- `rerun_on_repeat: true` 时，没有新骨架也重跑 IK。保留的 HoloRetarget 默认每次一次 Newton 迭代、0.5 rad 关节步长限制，重复求解使其继续收敛。地面校准对 50 次调用取滑动最小值。False 则不求解，重复最后 qpos。
- 同主机 `mono_ns` 得到合理的 0…60 s age 时使用 now 与其差值；否则用自最近新 sequence 起的时间。Age 超过 `stale_timeout_s`（0.2 s）、tracking 无效或空间不接受时停止发布；slot 继续推进。充分恢复间隙使 consumer 重建 13 帧窗口；源的过期规则另行冻结 HoloMotion。
- 启动及停止后首个可用骨架在求解前调用 `reset_sequence()`，从实时数据重启地面校准、步长限制及 root 四元数连续性。
- 不发布非有限/畸形 qpos。计数 `nonfinite`、重置 sequence，root 四元数范数误差超过 0.05 则丢弃。IK 异常增加 `retarget_errors` 并限频记日志。Root 高度超出 `[0.3,1.3]` m 或关节超出配置容差时增加 `root_z_out` / `limit_out`；诊断检查不改变运行时 guard 限制。
- 每五秒记录 state、published/ticks、rx/new/bad、errors、resets、IK p50/max 和 CPU。`--stats-json` 退出时写计数、延迟、CPU 与启动时长。

## 无机器人动作运行

构建 Rust 运行时后，从 `holodeploy` 执行：

```bash
rust/target/release/holodeploy-retarget-rs --warmup-only
rust/target/release/holodeploy-retarget-rs --config configs/retarget/holoretarget.yaml
```

`--fake-backend` 为无 IK 软件 fixture。共享端点/速率选项包括 `--skeleton-endpoint`、`--reference-endpoint`、`--rate-hz`、`--stale-timeout-s`、`--duration`、`--status-file`、`--stats-json`。Rust 接受但忽略 Python 专用的 `--holoretarget-root` / `--warp-cache-dir`。

确定性的离线 Rust replay 不打开 socket：

```bash
rust/target/release/holodeploy-retarget-rs --replay /path/to/skeleton.npz --replay-out /path/to/reference.npz
```

输入 `body_poses` 为 `[N,24,7]`，可选 reset `[N]`；输出包含 `qpos` `[N,36]`、`retarget_us`、`accepted`。录制与 replay 输出保存在 Git 外。

Python 实现需要独立 `.venv-retarget`、兼容的 NumPy/Warp/Newton 依赖及 HoloRetarget 包/资产。`HOLORETARGET_ROOT` 指向**包含** `holoretarget/` 的目录；`holoretarget.asset_root` 可覆盖资产路径，默认使用包内 `assets`。运行依赖包括 numpy、pyzmq、PyYAML、warp-lang、newton、newton-actuators、trimesh、scipy。按 [Orin 安装](../controller/holomotion_v2_deploy_from_scratch.md)选择目标版本；历史工作站 wheel 不证明 JP5 兼容。

```bash
HOLORETARGET_ROOT=/path/to/parent .venv-retarget/bin/python -m holodeploy.retarget --warmup-only
HOLORETARGET_ROOT=/path/to/parent .venv-retarget/bin/python -m holodeploy.retarget --config configs/retarget/holoretarget.yaml
```

HoloRetarget 源码是带 Apache-2.0 LICENSE/NOTICE 的外部依赖；G1 MJCF/mesh 保留 Unitree BSD-3-Clause notices。准备本地安装资产时保留许可证。PICO 输入不需要 SMPL 人体模型。内核编译发生在 socket ready 前；依赖或源码变更后在目标机器预热。依赖和大资产包保存在本仓库外。

## 状态与进程管理

状态 JSON 在状态变化及每秒原子替换。`--status-file` 可覆盖；运行时使用 `<HOLODEPLOY_STATE_DIR>/retarget.status.json`。独立运行默认 `$XDG_RUNTIME_DIR/holodeploy/retarget.status.json`，否则 `/tmp/holodeploy-<uid>/retarget.status.json`。

| 状态 | 含义 |
| --- | --- |
| `warming` | 配置/求解器/内核加载与预热，detail 报告具体步骤 |
| `ready` | 预热完成且 socket 已绑定；不要求已收到可用骨架 |
| `streaming` | 正在发布参考 |
| `stale` | 停止发布，detail 标识过期/无效追踪/空间 |
| `error` | 初始化致命错误，exit 3 |
| `stopped` | 干净退出 |

字段包括 pid、state/detail、updated realtime/monotonic、启动时间、frame index、最后 IK 耗时、近期 p50/max（250 次求解）、计数、端点和启动时长。退出码：0 为正常 SIGTERM/SIGINT/duration，3 为初始化失败，1 为意外崩溃。SIGTERM 在下一 tick 停止并关闭 socket，也可安全中断预热。

本体运行时在显式启用 retarget 配置或存在 Operator HoloMotion 源时启动 sidecar。`HOLODEPLOY_RETARGET=on|off` 覆盖选择；`HOLODEPLOY_RETARGET_IMPL=python|rust` 选择实现（shell 默认 `python`；部署会话/环境可选择 Rust）。`HOLODEPLOY_RETARGET_BIN` 覆盖 Rust 可执行文件。Python 使用 `HOLODEPLOY_RETARGET_PY` 与 `HOLORETARGET_ROOT`。

启动顺序为相应 preflight、sidecar ready、guard、policy。`HOLODEPLOY_RETARGET_READY_TIMEOUT_S` 默认 150 s；超时/初始化失败会在 guard/policy 前中止。崩溃重启 backoff 为 1、2、4… s，最大 `HOLODEPLOY_RETARGET_BACKOFF_MAX_S`（30），在 `HOLODEPLOY_RETARGET_RESTART_WINDOW_S`（60 s）内最多 `HOLODEPLOY_RETARGET_MAX_RESTARTS`（5）次。耗尽后报告 `retarget=failed`，运行时返回失败状态。参考丢失仍按所选 controller/source 的 freeze/KEEP/HOLD 规则处理；重启 IK 不绕过门控。

操作者先让实体机器人安全，再按顺序清理 policy、guard、sidecar。`stop-owned` 检查 PID 身份。日志位于会话的 `retarget.log`。不要同时启动独立 user service 与编排 sidecar，它们都会 bind :6002。授权与控制权释放顺序见 [Orin 本体运行时](../controller/holomotion_orchestration.zh-CN.md)。

## Fixture 与验证

`python/tests/fixtures/retarget/stand_wave_squat_72hz.npz` 是合成数据：540 帧、72 Hz 下 7.5 s、约 116 kB。它用通用成人骨长覆盖 A-pose 站立、挥手、浅蹲和躯干转动，不含许可动作数据集。关节系转换与相同骨架的 HoloSMPL 对比，最大差异为 2.4e-7。合成 fixture 时序不能证明真实头显采样频率。源数据集与模型资产仍须遵守各自许可和分发规则。

```bash
make test
HOLORETARGET_ROOT=/path/to/parent .venv-retarget/bin/python -m pytest -q python/tests/test_retarget_sidecar.py
```

Python 测试检查 golden bytes/独立解码、打包一致性、往返/拒绝、配置、新鲜度、sequence 重置/重复求解、过期停止/恢复、发送端时钟 age、无效追踪/空间、非有限输出、IK 异常及 loopback replay。无 HoloRetarget/Warp CUDA 时跳过 GPU 测试。Rust 求解/replay 检查使用保留 crate 测试和 `scripts/retarget_ab.py` 同输入对比。软件、GPU-loopback、目标时序与用户确认真机结果必须分别报告；其他平台历史耗时不构成当前设备验收。
