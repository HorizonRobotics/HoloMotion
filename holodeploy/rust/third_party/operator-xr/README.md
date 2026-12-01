# Operator XR runtime snapshot

Public SDK package: `operator-xr`, Rust import: `operator_xr`.
Pinned source commit: `7a932917b0b6ffb249c337e4b7f9ff6d7f33ebd2` (Operator local `main`
HEAD, includes the Blueprint `menu_select` primitive). See SOURCE.json for upstream file
hashes. Against the previous pin `b971ba224a44a7beb58b0e425254f8c0425186b7` only
`teleop-protocol/src/blueprint.rs` and the generated `blueprint_spec.rs` changed
(`SOURCE.json` `previous_pin` keeps the b971ba2 review provenance). The headset APK in
use is v1.0.1; the upstream VERSION file is 1.0.0 and the repository has no v1.0.1 tag.
Unpublished. This source snapshot
keeps holodeploy reproducible without a developer-machine path, Python, or
an unpublished git dependency. SDK source files are copied unchanged; the nested
workspace manifest only lists the three runtime crates. Apache-2.0 license is
in LICENSE. Replace the path dependency with the same upstream git revision once
it is published and verified; do not use the unrelated crates.io `operator`.
