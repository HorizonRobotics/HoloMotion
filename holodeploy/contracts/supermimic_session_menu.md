# SuperMimic session catalog and local menu / 1

Two new, opt-in version-1 formats; existing CommandFrame, robot stream and
episode schemas are unchanged. Implementations: `hd-controllers/src/session.rs`,
`hd-app/src/supermimic_session.rs`, `ops/runtime/supermimic_session.py`.

## Catalog

YAML or JSON document with integer `version: 1` and `policies`, a list of 1..6 entries:

```yaml
version: 1
policies:
  - id: transformer
    controller:
      kind: supermimic_transformer
      model: /models/supermimic_final/transformer/policy.onnx
      manifest: /models/supermimic_final/transformer/manifest.json
    clip:
      clip: /models/supermimic_final/transformer/clips/arm_wave.npz
      sha256: <64 hexadecimal characters>
```

IDs are unique, 1..48 ASCII alphanumeric/underscore/hyphen characters.
Only `supermimic_mlp` and `supermimic_transformer` are accepted, without nested
joystick controllers. All members share 50 Hz, default pose and PD gains.
Parent controller provider/fallback/pinning/rate settings override members.
`initial_policy` must exist; source and controller must use the same catalog and
initial ID. Catalog loading never substitutes absent models or unpinned clips.

## Local menu

Linux Unix datagrams, UTF-8 JSON. Server pathname is `menu_socket` in the source
config; permissions `0600`. Clients bind their own private filesystem socket to
receive replies. No TCP listener or robot motion/ownership API is exposed.
Maximum request buffer 1024 bytes, queue capacity 8, at most one selection
consumed per control tick. Replies have integer `version: 1`.

- Request `{"version":1,"op":"status"}` returns `policies` (IDs),
  `selected_policy`, `mode`, and `notice` (human-readable, not a machine enum).
- Request `{"version":1,"op":"select","policy":"mlp"}` returns
  `{"version":1,"queued":"mlp","requires_remote_A":true}` if enqueued.
- Unsupported version/op/ID, malformed JSON or a full queue returns
  `{"version":1,"error":"..."}`; it never activates a model.

Queue acknowledgement is NOT acceptance. Runtime only accepts selection in
active joystick submode after neutral input, transition completion and walker
readiness, with no concurrent protective event or pending HOLD. Poll status to
see the selected ID and refusal notice. Refused requests are not retried.
Status is best effort and may lag a tick; clients must not infer permission to
actuate from a cached status. Physical remote `A` is a separate readiness-gated
activation request; simultaneous selection/completion and activation is refused.

Selection changes the primary policy and rewinds its paired clip while the same
walker continues. A failed source/controller handover faults the runtime rather
than running the wrong model with the wrong clip. Model history is reset only
when activating that selected policy, never when merely viewing/selecting it.
The server refuses to replace an existing socket; cleanup removes only its own
socket inode. Closing the client does not stop the session.
