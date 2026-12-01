# SuperMimic 多模型离线会话

[English](supermimic_session.en.md) | 简体中文

这是独立入口 `run_supermimic_session.sh`，不是替换 `run_supermimic.sh`。
旧单模型程序和旧遥操程序保持原行为；只有新会话正常播放完 clip 才自动回摇杆。
摇杆行走仍由独立 Transformer 策略执行，**不是交还宇树原生运动模式**。

新入口默认使用已经通过本次仿真的 `arm_wave.npz`。原舞蹈完成模型切换流程，
但仿真中跟踪倾角超过 25° 验收界限、最终 HOLD 姿态失稳，**未通过落地部署验收**。
不能因程序能够切换就认为任意舞蹈及退出姿态安全；旧脚本的默认动作未更改。

## 安装与启动

必须先部署包含 `supermimic_session` 控制器的新 Rust payload，不能只拷贝脚本。
安装新 payload 后在机器人上新增入口，不覆盖旧入口：

```bash
cd ~/ws/holodeploy
install -m755 current/ops/runtime/run_supermimic_session.sh ./run_supermimic_session.sh
./run_supermimic_session.sh check transformer mlp
```

`check` 只做完整只读 preflight 和逐个初始模型的 model-check，不释放官方控制权，
不启动 Guard/LowCmd，不绕过预检失败。已有控制程序必须先由现场人员安全停止。
若官方控制器仍发布 LowCmd，完整预检会拒绝；不要把 `check` 当作模式释放命令。
首次检查可能为所有策略构建 TensorRT engine，耗时和内存高于单模型。

确认悬吊、急停、现场操作者及预检结果后，启动命令为：

```bash
./run_supermimic_session.sh run transformer mlp
```

程序要求交互终端，并输入 `START` 才继续；之后仍执行原有 runtime 启动门禁。
首次真机测试应悬吊，不能仅凭仿真结果直接放地行走。

## 连续操作

1. 遥控器 `start` 起身，`R1` 进入摇杆；松杆等待过渡结束。
2. `A` 开始当前模型的 clip。初始模型是启动参数中的第一个。
3. **正常播完自动回摇杆，不需要再按 R1**。过渡期间强制零速度，结束后需松杆一次才允许走。
4. 用摇杆走回场地中心；这一步由人控制，不是机器人自主回中心。
5. 停稳松杆，在第二个 SSH 终端运行菜单：

   ```bash
   cd ~/ws/holodeploy
   ./run_supermimic_session.sh menu
   ```

6. 输入 `mlp` 或本次已加载的模型名；回车刷新，确认当前模型和选择结果。
   `queued` **仅表示请求排队，不表示选择成功**。被拒绝时停稳后重新选择。
7. 再单独按遥控器 `A` 开始该模型，从 clip 第 0 帧重新播放；无须 kill 或重启进程。

正在播放时也可 `R1` 提前回摇杆；换模型必须在摇杆模式，摇杆归零、过渡结束且行走策略就绪。
菜单本身不能启动动作；选择与 `A` 同时发生时会拒绝这次激活，需要再次按 `A`。
`B` 是有界回站后进入真正 HOLD，不等同正常播完；`L1` 阻尼，`select` / `L2+R2` 急停。
急停、故障、HOLD 不会触发自动回摇杆或自动播放。

菜单 `q` / Ctrl-C **只退出菜单，不停止机器人**；需要停止时先按既有现场安全流程处理本体，
再结束主程序。`./run_supermimic_session.sh status` 只读取状态。

## 模型和动作

- 默认预加载 `transformer mlp`；每个会话最多 6 个不同模型，全部在进入控制循环前加载、校验和预热。
- 支持 `transformer`、`mlp`、`dr_mlp`、`dr_trans`、`amp_mlp`、`amp_trans`。
- 例如 `./run_supermimic_session.sh run transformer mlp dr_mlp dr_trans amp_mlp amp_trans`。
  六个主策略加一个行走实例占用更多内存，必须先对同样列表做目标机检查。
- 一个会话只切换预加载列表，不在行走中读取新模型或构建 engine。
- 默认动作 `arm_wave.npz`，每个模型使用各自目录中的同名 clip。
  如需另一已验证动作，启动前设置 `SUPERMIMIC_SESSION_CLIP=<动作文件名.npz>`；检查和启动应使用相同值。
- 自动生成的 version-1 catalog 保存在 `state/supermimic-session/catalog.*.json`。
  模型必须匹配已有 manifest SHA，clip 计算并固定 SHA；运行时仍用原有加载器完整校验。
  不要在运行过程中修改 catalog、模型或 clip。
- 启动检查不会杀掉旧进程或删除旧 socket。若异常断电留下 `state/supermimic-session.sock`，
  必须确认原会话已经退出再人工清理，不能在运行中删除。

## 验证边界

操作实现见 [RFC 0009](../../claw/rfc/0009-supermimic-session.md)。
本机测试、MuJoCo、Orin 交叉编译不等于目标机 TensorRT/内存检查或真机动作验收。
回退时安全结束新会话后使用原 `run_supermimic.sh`，不要同时启动两个控制程序。
