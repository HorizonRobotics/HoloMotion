# RFCs and important decisions

English | [简体中文](README.md)

Before cross-module architecture, protocol, safety-boundary or long-term workflow
changes, use the [template](template.en.md) to record the problem, options and validation plan.
After discussion reaches a conclusion, update the original RFC with the conclusion,
reasons, evidence and status; preserve rejected options and open questions.

Statuses: `Proposed`, `Accepted`, `Implemented`, `Rejected`, `Superseded`.
Keep a proposal Proposed until confirmed; add validation evidence after implementation.
Use filenames `0001-short-title.md`, allocating the next number above the current maximum without reuse.

| RFC | Status | Conclusion |
| --- | --- | --- |
| [0006 SuperMimic live reference](0006-supermimic-live-reference.md) | Implemented | Canonical 22-frame reference, supervised XR composition, HOLD on disconnection; target-device and hardware acceptance remain separate |
| [0005 Bounded v2 HOLD preparation](0005-bounded-hold-preparation.md) | Proposed | Ground-exit fix: policy STAND, then bounded handoff to independent Guard HOLD; e-stop and watchdog unchanged |
| [0001 Rust guard / policy responsibilities](0001-rust-guard-policy.md) | Implemented (retrospective) | Two Rust processes for hardware deployment separate model inference from safety control |
| [0003 Versioning and release process](0003-versioning-and-release.md) | Implemented | Repository-wide SemVer tags, graded rc gates L0–L4, P0/P1 must be zero before release |

Deleted collection and camera-calibration RFCs are no longer body-deployment
entrypoints; existing numbers are preserved without renumbering.

These conclusions were extracted from existing repository design, implementation
and validation documents; they are not newly proposed or approved decisions.
The compilation date is 2026-10-15; original discussion and validation details
remain authoritative in each linked source.
