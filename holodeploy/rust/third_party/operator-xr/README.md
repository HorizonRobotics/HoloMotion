# Operator XR runtime snapshot

HoloDeploy uses the Rust package `operator-xr` (imported as `operator_xr`)
from [Operator XR](https://github.com/lovemoon-ai/operator/tree/7a932917b0b6ffb249c337e4b7f9ff6d7f33ebd2).
The nested workspace includes three runtime crates. Local test fixtures use
documentation IP addresses. [SOURCE.json](SOURCE.json) lists the pinned
revision, modified files and SHA-256 checksums of the packaged files.
See [LICENSE](LICENSE) for the Apache-2.0 terms.

Run the bundled unit tests from the nested `rust/` directory with
`cargo test --workspace`. The sample XR configuration uses the SDK default
adapter endpoint.
