# 0009 SuperMimic 多模型离线会话

- 日期：2026-11-03
- 状态：Implemented（本机）；目标机无驱动检查和现场验收待完成
- 用户批准：新增程序，旧 `run_supermimic.sh` 仍能正常运行。

## 决策

新增 `supermimic_session` controller、`supermimic_session_clip` source 和独立
`run_supermimic_session.sh`。不把热加载逻辑放进旧入口，不重启 Guard，不交接宇树原生控制权。
模型池启动时加载全部选定模型、校验相同 rate/default pose/gains，并逐一做有限值推理预热；
通过现有 `JoystickController` 复用一个持续运行的 walker。主策略选择不重置 walker，
再次 `A` 时重置目标主策略历史、上一动作和 yaw 对齐，并沿用 PD 力矩连续过渡。

同一 catalog 同时确定模型与对应 clip；clip 由原 SHA/schema 加载器验证。
ControllerInfo 静态记录整个模型池加 walker 的权重哈希；每次开始 episode 记录
`session_policy.policy_id`，tick telemetry 带 `selected_policy`，参考仍保留 clip 身份。

## 安全边界

- 只有新 source 的正常 EOF 转换成自动 STAND；旧 source EOF 仍是 HOLD。
- 过渡期零速度，之后必须观察到松杆才重新开放行走，防止动作结束时预先推着的杆立即生效。
- 本地私有 Unix socket 仅传 status/select；有界队列、超时和 best-effort 状态，网络线程不控制本体。
- 只在 ACTIVE+STAND、松杆、过渡完成、walker ready 时换模型；A 必须另一次操作。
- HOLD、急停、阻尼和零力矩在同 tick 优先于 EOF/选择；故障不自动回摇杆。
- Controller/source 选择不能一致完成时 fault。空闲不重新载入权重，也不改变当前行走命令。
- Guard、writer/watchdog、SHA、遥控器急停、激活门禁、授权脚本均不放宽。

## 范围与取舍

预加载上限 6，默认只载 Transformer+MLP，避免不必要的 Orin 内存开销。
不实现任意文件热加载、自动行走回中心或自动开始下一舞蹈；现场人员走回中心、选模型、按 A。
原单模型和实时遥操启动脚本不变。新功能不自动同步到机器人，不默认启动任何真实动作。

- [用户操作](../../docs/controller/supermimic_session.md)
- [version-1 本地协议](../../contracts/supermimic_session_menu.md)
- 本次验证
