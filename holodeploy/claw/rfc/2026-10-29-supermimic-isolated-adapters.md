# SuperMimic first-hour adapters

Status: implementation approved by the user on 2026-10-29.

Keep the existing HoloMotion v2 controller, reference pipeline, profiles, weights,
guard and runtime safety rules unchanged. Register two additional native Rust
controllers and a separate offline source. No real-robot execution is authorized.

The deployment ONNX includes the actor, frozen normalization, observation assembly
and history/cache update. Its inputs are robot-order-mapped proprioception,
prepared reference features, previous raw policy action, memory and step index.
This avoids copying model-specific observation math into the v2 implementation.

The new offline source uses the existing numeric `CommandFrame.extras` extension
point with an explicit `supermimic_reference_v1` key. Its 1334 values are the
730-value MLP goal and the 604-value original-MoE observation evaluated with an
identity robot rotation, default joints and zero sensors/actions. The graph
replaces robot-dependent terms. Current joint/root reference channels retain
their ordinary meaning. Prepared files identify their schema, input SHA-256,
joint order and training source. They are not interchangeable with v2 clips.
The Python/native validation bridge forwards this one numeric extension key.
It is an in-process adapter contract, not a change to the Frame/5 wire codec;
reproduction uses the pinned prepared clip and profile alongside recorded state.

MLP: 32 observations of 93 values; first observation fills history at reset.
Transformer: 604 values, one-layer 32-slot KV cache; reset clears cache and index.
Future targets use offsets 1,3,...,19 at 50 Hz. Preserve the training derivative
and endpoint conventions, including original-MoE future velocity scaling.
Training collection adds noise and clips actions to [-20,20], but the original
noise-free evaluator does not clip actor output. This adapter follows evaluation,
with zero joint-calibration offsets as in `warp_backend.reset(evaluation=True)`.
The existing guard remains authoritative; runtime calibration overrides are
rejected rather than guessed. The local handoff document confirms the above
input and streaming contracts, and the specified commit verifies this distinction.

This first adapter supports offline clips, not VR or policy STAND. Missing or
invalid references reject activation; stale references fail inference. Looping
is deliberately unsupported until its reset/transition semantics are validated.
At the end of the clip the source requests HOLD instead of inventing a new
standing-policy behavior. No simulation result is a real-robot acceptance.

Gate export using original-source observation/actor comparisons, sequential ONNX
checks with resets, native-controller parity, and separate closed-loop MuJoCo
reports. Render new results below the requested data directory without replacing
its existing v2 results. Build new binaries and Python bindings in isolated paths.
