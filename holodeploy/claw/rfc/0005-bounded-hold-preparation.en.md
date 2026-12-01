# 0005: v2 bounded HOLD preparation and torque-continuous handoff

English | [简体中文](0005-bounded-hold-preparation.md)

Status: Proposed (2026-10-27; code for the requested fix was implemented and passed workstation regressions and simulation; independent design approval and robot acceptance remain open).

## Problem and evidence

The default v2 path has no backpack. Original HOLD restarted from measured joint positions, removing support torque when switching to high-stiffness standing PD: at 4.5 s, the right ankle fell from approximately 15.65 Nm to 0.18 Nm. Preserving only the instantaneous torque fixed that instant, but dynamic postures at 5.5, 6.5 and 8.5 s still fell. A single passing point cannot establish the fix.

Sending `stand`, then `hold` three seconds later with torque continuity kept all three dynamic scenarios stable through 30 s. They actually entered Guard HOLD; the model did not remain ACTIVE indefinitely.

## Proposal and boundaries

- v2 profiles explicitly enable `runtime.hold_prepare_s: 3.0` and `guard.hold_torque_continuity: true`. Generic defaults remain 0 / false, preserving original v1.4.1 and other controller transitions.
- A normal `hold` in ACTIVE first selects controller STAND. Logs explicitly state that the policy continues running. After the fixed deadline, the original Guard HOLD is sent, retaining the original STANDUP interpolation and eventually stopping inference.
- Repeated HOLD does not extend the deadline. Successful teleop recovery, explicit stand or a protection event cancels pending HOLD. Rejected activate does not cancel a stop request. A new protection event takes priority over an expiring HOLD.
- Emergency stop, damp, zero_torque, model errors, IPC disconnect and watchdogs always use their original protection paths without preparation.
- Without STAND support, use original Guard HOLD directly; do not claim static HOLD prematurely.
- Guard converts the most recent valid command's PD torque at the current state into an interpolation starting point under the new standing gains. It first limits by motor effort and still applies original joint, gain and standing-torque limits afterward.
- No wire-contract change, new Guard FSM mode, disabled model SHA check or relaxed safety limit.
- Robot acceptance is incomplete. Preparation is not emergency stop and does not guarantee unsupported stopping for arbitrary motion or payload.

## Recorded validation

Guard regressions cover differing gains, velocity/feedforward, effort limits and disabled configuration. Runtime regressions cover fixed deadlines, repeated requests, cancellation, rejected activate, protection priority, model failure and absent STAND support. The final Guard/Runtime set passed 123 checks.

No-payload v2 requested HOLD at 3.6, 4.0, 4.5, 5.5, 6.5 and 8.5 s. Each run lasted 30 s, ended in actual Guard HOLD and did not fall. Policy inference stopped after handoff. v1.4.1 retained its original path and passed regression. Python passed 31 tests, including four automated MuJoCo regressions. See the validation record for details and unaccepted boundaries.
