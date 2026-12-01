# 0003 runtime 停止时子进程退出码偶发误报 143

- 状态：可执行
- 优先级：P2（不影响停止行为）
- 负责人：待认领
- 创建日期：2026-10-16
- 相关：v0.2.0 L0（仿真记录）

## 目标与背景

`python/tests/test_runtime_orchestration.py::test_collection_crash_restarts_then_gives_up_body_keeps_running`
在负载下约 1/18 失败：`holodeploy_runtime.sh` 在 SIGTERM 停栈时记录 `hand exit status 143`，
而期望为 0。单独运行 5/5 通过；6 路并发 36 次中 3 次失败。

已观察到：失败时 fake hand 的 TERM trap 已执行（日志有 `opened on shutdown`），
进程全部退出（`LEFT: 0 0`，`RC=1` 正确），只有记录的退出码不对。
把 fake 的空转改为 `sleep & wait` 无改善。推测是 runtime 自身在停止流程中 `wait`
被信号打断，返回 128+15，而不是子进程真实退出码。

## 范围

定位 `holodeploy_runtime.sh` 中 stop_child / reap 路径记录退出码的方式；修正后在负载下复测。
不改变停止顺序、超时或任何安全相关行为。

## 验收条件

- [ ] 6 路并发运行该测试 36 次全部通过。
- [ ] 真实停止顺序与超时不变（相关 orchestration 测试全部通过）。

## 完成记录
