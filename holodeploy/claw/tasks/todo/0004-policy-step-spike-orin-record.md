# 0004 Orin record 会话 policy 单步 32 ms 尖峰

- 状态：可执行
- 优先级：P2（未计入 overrun，无故障）
- 负责人：待认领
- 创建日期：2026-10-16
- 相关：v0.2.0 发版记录

## 目标与背景

v0.2.0 L4（john-orin，HoloMotion `make record`，会话 `20261016T073032Z-body-215664`）中
policy `max_step=32.35 ms`，超过 20 ms 控制周期一次；p99 4.95 ms、p99.9 6.24 ms，`overruns=0`。
`make run`（无采集）同机 max 7.91 ms。现有日志只有汇总，看不出尖峰发生的时刻与阶段。

## 范围

确认尖峰发生的 FSM 阶段（启动 / STANDUP / ACTIVE / 录制开始）与同时刻的采集、编码、retarget 负载；
确认 overrun 计数口径为何不计这一拍。不调宽任何时序或安全阈值。

## 验收条件

- [ ] 能定位尖峰时刻与原因，或增加按时刻记录的超阈值单步日志。
- [ ] 下一版 L4 在 Orin record 下 max_step < 20 ms，或给出可接受的解释。

## 完成记录
