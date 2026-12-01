# hd-retarget：Rust HoloRetarget

[English](hd_retarget.md) | 简体中文

`rust/crates/hd-retarget` 移植 Python sidecar 使用的 HoloRetarget 在线路径。库将 Unity 坐标的 PICO `body_poses[24,7]`（`px py pz qx qy qz qw`）转换为 `qpos[36]`：根 xyz、根四元数 wxyz，以及按 `G1_29DOF_NAMES` 排列的 29 个 G1 关节。它是纯库：无 I/O 或 GPU，内部使用 f64，每次调用不分配内存。

```rust
let mut r = hd_retarget::Retargeter::new(&hd_retarget::RetargetConfig::default())?;
let qpos: [f32; 36] = r.retarget(&body_poses);
r.reset();
```

开始新序列时调用 `reset()`，包括重新获得追踪时。它恢复 `q0`（骨盆高 0.793 m）、清空地面窗口与输出历史。

## 配置与 sidecar

`RetargetConfig` 对应 `configs/retarget/holoretarget.yaml` 的 `holoretarget:` 块，键和默认值与 Python `HoloRetargetConfig` 一致。`use_cuda_graph`、`profile_timing` 接受但忽略。不支持的路径会报错：实现仅支持 `target_table: ik_match_table2`、`robot_asset: holoretarget_mjcf`、`root_seed_mode: pelvis|off` 与 `ground_calibration_mode: sliding_min`。

`hd-retarget-sidecar` 中的 `holodeploy-retarget-rs` 是 Python sidecar 的替代实现。接受相同 YAML，仅 Python 使用的 `holoretarget_root`、`warp_cache_dir`、`warp_device` 接受但忽略。它保留 `reference_qpos` wire 协议、50 Hz `frame_index` 网格、过期/追踪/坐标/重置规则、输出检查、CLI 参数与退出码（0 正常、3 初始化致命错误、1 崩溃）。状态为 `warming`、`ready`、`streaming`、`stale`、`error`、`stopped`，带有 `backend: rust`。

```bash
cd rust
cargo build --release -p hd-retarget-sidecar
./target/release/holodeploy-retarget-rs --config ../configs/retarget/holoretarget.yaml
./target/release/holodeploy-retarget-rs --warmup-only
```

预热自检对合成站立骨架调用 100 次。编排运行时仍默认 `HOLODEPLOY_RETARGET_IMPL=python`；显式使用 `HOLODEPLOY_RETARGET_IMPL=rust` 选择 Rust。`HOLODEPLOY_RETARGET_BIN` 可覆盖 `$HOLODEPLOY_BIN_DIR/holodeploy-retarget-rs`。构建、payload 和 `ensure` 必须包含所选二进制。不能仅凭工作站测试修改默认值；先验证目标设备路径。

库编译时内嵌 `assets/retarget/holoretarget/` 的逐字节相同 `g1_mocap_29dof.xml` 与 `smplx_to_g1.json`；哈希见其中的 `SOURCE.md`。`asset_root` 可改为从磁盘加载相同布局。机器人资源仍受原来源条款约束。

## 算法：单次调用

Python 生产目标路径为 `holoretarget/_gpu_targets.py`，IK 参考为 Newton 1.0 的 `newton/_src/sim/ik/`。`_engine_impl.py` 的 CPU target helper 使用不同关节坐标约定，不作为本实现参考。

1. **目标（`targets.rs`）。**各关节计算 `q = normalize(Rx(+90) * normalize(q_pico) * Ry(180))`、`p = (x, -z, y)`。`ik_match_table2` 的十六个非零权重目标使用 `p_t = (p_h - p_pelvis) * scale_h + p_pelvis * scale_pelvis + rotate(u_t, offset_t)` 和 `u_t = normalize(q_h * rot_offset_t)`。骨盆/躯干/腿缩放 0.9，手臂 0.8，未提供值时（手）为 1.0。
2. **地面与初值。**环形缓冲保留最近 50 帧每帧的最低目标高度（`ground_target_scope: all`）。`offset = ground_height - min(window)` 加到位置目标与根初值，允许为负（`ground_lift_only: false`）。根初值为 `pelvis` 时，每次将浮动基座设为骨盆目标，29 个 hinge 使用上次投影输出作 warm start。
3. **IK（`ik.rs`）。**MJCF 模型有 38 个 body（一个 free、29 个 hinge、八个 fixed）、36 个坐标和 35 个 DOF。Newton `IKOptimizerLM` 使用解析 Jacobian。125 个残差包括 16×3 的 `w_p (target - p_link)`、14×3 经过符号规范化的 `w_r axis_angle(q_link * q_target^-1)`，以及 35 个关节限位项 `w_l (max(0, q-hi) + max(0, lo-q))`，其中 `w_l = joint_limit_weight = 8`。
4. **Jacobian 与求解。**世界坐标运动子空间给出位置行 `-w_p (v + w x p)`、旋转行 `w_r w`，以及 `q >= hi` / `q <= lo` 时的限位行 `+-w_l`；只有祖先 DOF 非零。单次 LM 每次重设 `lambda = 0.1`，用 Cholesky 解 `(J^T J + lambda I) d = -J^T r`，再积分 `q' = integrate(q, 0.75 d)`。free joint 为 `p += 0.75 (v + w x p)`、`r = normalize(r + 0.75 * 0.5 (w,0) r)`。只有 `(cost - cost') / (0.5 d.(lambda d - J^T r) + 1e-8) >= 1e-3` 时接受，`cost = sum r^2`；否则保留初值。
5. **打包（`pack.rs`）。**在限位内选择最接近上一输出的 2π 分支（首帧用限位中点），截断，再施加每次 `max_joint_step = 0.5` rad，随后再次截断。结果写回作为 warm start。根四元数归一化、符号连续，输出 wxyz。

## 验证与数值边界

库一致性测试为 `cargo test -p hd-retarget`；sidecar 状态、golden wire 与 ZMQ 测试为 `cargo test -p hd-retarget-sidecar`。运行时编排测试包括 `python/tests/test_runtime_orchestration.py -k rust`。golden 生成与重放检查需要明确提供的来源资源/fixture，不属于真机测试。

保留的设计记录保存 2026-10-15 的精确测量表及原始实验计划。其中正常 stand/wave/squat 输入的自由运行关节最大误差为 `9.6e-5` rad，容差 `5e-4`。这些历史测量绑定当时的源码、输入与硬件，不是本次验收结果。

投影会让关节恰好落在限位上。限位 Jacobian 在边界增加 `w_l² = 64` 阻尼，但位于边界内 `1e-6` 的状态没有此项。warm start 与 `max_joint_step` 会在对抗性噪声输入上放大小差异。保留的 stress 场景中，即便 GPU 实现与加入 `1e-6` 输入噪声的自身比较，漂移也约为 0.29 rad。分阶段检查与自由运行检查回答不同问题；不得为通过一致性测试而静默修改此行为。

## 比较 Python 与 Rust

`scripts/retarget_ab.py` 写入 `--out/report.json`，退出码 0 为 PASS、1 为 FAIL、2 为准备错误。`scripts/retarget_ab_ns.sh` 提供工作站测试框架。

- **Replay：**以相同调用顺序将记录骨架输入两个实现，启动时、追踪丢失后或超过 `stale_timeout_s` 的间隔后重置。关节验收为 p99 ≤ `1e-3` rad、max ≤ `1e-2` rad（混沌片段也可取加入 `1e-6` 输入噪声的 Python 基线的两倍），根误差 ≤1 mm，输出均为有限数。
- **Live shadow：**记录 PUB 6002 的 primary 和 SUB 6003/PUB 6102 的被动 shadow，按骨架帧比较。独立 50 Hz 相位导致不同 warm-start 历史；同一实现的两个实例也如此。硬检查要求两路均有流、无 NaN、`frame_index` 连续段结构在 ±1 内相同、Rust IK p99 <1 ms。关节 p99/mean 必须不超过同实现基线三倍（`--baseline`，下限分别 0.05/`1e-3` rad）；没有基线时 p99 ≤0.15 rad。

切换会驱动机器人的参考路径是独立真机操作，需要仓库规定的即时现场确认和安全检查。保留 Python sidecar；通过 `HOLODEPLOY_RETARGET_IMPL=python` 或取消覆盖即可回退。被动 shadow 与实际控制切换必须分开报告验证阶段。
