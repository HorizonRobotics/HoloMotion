# 0006 SuperMimic live canonical references and XR supervision

English | [简体中文](0006-supermimic-live-reference.md)

- Status: Implemented (software fix; target-device and physical robot acceptance excluded)
- Date: 2026-10-30
- Scope: repair the new teleoperation implementation without changing the existing v2 window or guard/watchdog.

## Problem and solution

The new source prematurely mixed robot pose into the canonical template, causing the ONNX to transform it again. Angular velocity was wrong across quaternion hemispheres. The SuperMimic controller ignored stale flags, and the operator profile was not connected to XR.

The source retains a separate 22-frame window and produces the same 730+604 features as the offline reference. Rotations remain in canonical coordinates inside the source; the existing ONNX wrapper still injects robot state. Relative rotation takes the shortest arc.

The existing Operator XR source is composed under `sources.live.operator`. It owns the SDK session, skeleton publishing, tracking gate and button events. Its 13-frame output is only used to judge tracking validity, never as policy input. The additional 22-frame receiver accepts references only while supervision is valid and refills its window after recovery. Both subscription endpoints must match. Deployment planning recursively recognizes this composition's XR/retarget dependencies.

The fixed v2 window is neither generalized nor modified, and no wire protocol is added. The cost is two reference subscribers in one process and, on recovery, satisfying the XR gate before filling the SuperMimic window.

## Failure and recovery

Stale references, tracking loss or an unready window in ACTIVE request existing bounded HOLD and latch against automatic recovery. Dynamic targets are not retained as a static frozen reference. The controller independently rejects stale input. Emergency stop, damp and stand/hold control events remain available; new activate requests are rejected while unready.

Do not reuse qpos-only blend-in because it cannot update canonical features consistently. Configuration rejects this blend, and activation-error gates remain unchanged. A future smooth-entry implementation must recompute features across the full window and be validated separately.

## Validation

See the repair record. The offline NPZ model interface, original weights, v2 source/controller and robot authorization boundary are unchanged.
