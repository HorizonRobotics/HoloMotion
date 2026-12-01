# Code review SOP

English | [简体中文](02-review.md)

1. Read [repository rules](../../AGENTS.md); determine scope from status, diff and related tasks.
2. Follow the call chain from entrypoints through configuration, protocols, core logic, downstream side effects and tests.
3. Check the boundaries relevant to the changed modules:

| Change | Review focus |
| --- | --- |
| Guard / HAL / runtime | FSM, activation epoch, latch, disconnection, watchdog, e-stop and exclusive lowcmd ownership |
| Controller / inference | Joint order, wxyz, observation/action layouts, finite values, model hashes and parity |
| Protocol / config | Version, codec, all senders/receivers, missing fields, old configurations and rejection of invalid layouts |
| Recording | Timestamps, freshness, backpressure, bounded queues, delivered rate and process replacement |
| Operations scripts | Target host/architecture, content verification, session conflicts, fallback and actuation authorization |

4. Ensure tests cover specific triggers, especially fault paths; missing-model skips do not count as passes.
5. Documentation review checks links, sources, status and actual commands, distinguishing plans, implementations and validation records.

Report each finding's severity, trigger, impact, file location and recommendation.
State explicitly when no blocking findings exist, while preserving actual validation gaps.
