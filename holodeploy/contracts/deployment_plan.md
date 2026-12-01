# Deployment plan (`holodeploy.deployment_plan/2`)

English | [简体中文](deployment_plan.zh-CN.md)

After configuration is read, `holodeploy-rs plan` resolves declarations without
opening model artifacts, drivers or sockets or starting services.
Version 2 retains existing components, dependencies, endpoints,
start/stop order, launch decisions and platform/safety fields. It adds
`model_assets`, a list of `{owner, manifest, verified:false, verification_owner}`.
Each manifest follows [model_assets/1](model_assets.md). Owner is `controller` or
`source.<name>`; the plan records verification ownership but does not verify files.
Backend requirements are declarations, not proof of availability.

The current Orin session selects a v2 body profile and disables external
collection/hand services. Its record mode enables runtime state recording, not
the legacy collection graph. Compatibility fields in the generic plan do not
authorize removed services or make an old profile a supported deployment.
Launchers consume resolved fields and must not infer dependencies from a model
name. Inspection does not authorize actuation or replace complete preflight.
