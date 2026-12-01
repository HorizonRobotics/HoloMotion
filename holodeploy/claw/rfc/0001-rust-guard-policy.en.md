# 0001 Rust guard / policy ownership

English | [简体中文](0001-rust-guard-policy.md)

- Status: Implemented (retrospective documentation of the existing implementation)
- Written: 2026-10-15; this is not the original decision date
- Sources: [Architecture](../architecture/details.md), [Rust runtime](../../docs/rust.md), [repository rules](../../AGENTS.md)

## Background

Model inference can crash, block or time out. Real-robot safety control, HAL command refresh and remote emergency stop must keep working independently of the inference process.

## Implemented decisions

- Real deployment uses Rust with separate guard and policy processes. Real profiles must use a process guard.
- Guard owns the HAL, FSM, state checks, safety filtering, activation gates and latches. Policy arbitrates sources and runs controllers, exchanging state, commands and heartbeats over a Unix socket.
- HAL writer keeps an independent watchdog and low-level remote emergency stop; these do not depend on timely execution of the policy control loop.
- Policy connection loss follows FSM state: ACTIVE / DAMPING damps and latches; STANDUP / HOLD keeps standing and latches. Reconnection alone cannot reactivate.
- Simulation embeds the same GuardCore. Python remains responsible for simulation, tools and parity references.

## Tradeoffs and constraints

Two processes require IPC, session checks and health monitoring, isolating policy crashes from the safety process. Unix socket EOF exposes process exit, and policy cannot directly corrupt guard memory. This records tradeoffs reflected by the implementation; it does not invent historical discussions or votes.

## Validation and maintenance

Implementation and tests are in `rust/crates/hd-guard`, `hd-runtime` and `hd-hal-unitree`. See the sources for the detailed failure matrix. This documentation work did not rerun fault injection or real-robot validation.

Do not relax timeouts, watchdogs, emergency stops, activation gates or model pinning to fix runtime issues. Actuating validation still requires confirmation immediately before execution under AGENTS.md.
