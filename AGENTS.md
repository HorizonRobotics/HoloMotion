# HoloMotion Agent Instructions

## Cross-harness discovery

- Treat `.agents/skills/` as the canonical Agent Skills tree. Codex and the
  official DeepSeek Harness discover it directly.
- `.claude/skills` must resolve to that same tree so Claude Code uses identical
  skill content. Never copy skills between the two locations.
- `AGENTS.md` is the canonical project-instruction file. `CLAUDE.md` must
  resolve to it so repository rules stay identical across harnesses.
- Interpret capability names in skills semantically. Use the current harness's
  equivalent file, search, shell, planning, or user-confirmation tool instead
  of assuming a vendor-specific tool name.
- Files under `agents/`, such as `agents/openai.yaml`, are optional
  harness-specific presentation metadata. They must not contain required
  workflow semantics.

## Use project skills automatically

Inspect the skill descriptions under `.agents/skills/` and use every skill that clearly matches the user's task. Do not wait for the user to name a skill.

- Start with the task-level workflow skill, such as motion preparation, training, deployment, teleoperation, or diagnosis.
- Use supporting utility skills for the training interpreter, Isaac Lab source lookup, and Ruff formatting when needed.
- Combine skills when a task crosses workflow stages.
- Read current source, configuration, and linked documentation before relying on remembered commands.
- If no skill matches, continue with normal repository analysis.

## Confirmation and validation

- Use `type(scope): summary` for merge request titles, matching this repository's recent merged changes.
- Choose the title type and scope from the final diff.
- Never commit, push, tag, publish, or release without explicit user confirmation.
- Never run a command that can send actions to a real robot without explicit user confirmation immediately before that action.
- Distinguish static checks, simulation results, runtime checks, and user-confirmed real-robot results.
- Preserve unrelated user changes.

## Source architecture

Use the owners described in `holomotion/src/README.md`.
The main layers are core, data, env, models, algo, training, evaluation and deploy.
Keep utils small and shared. Do not recreate a motion_tracking or modules umbrella.
Core definitions and data loading do not depend on execution entrypoints.
Models do not import environment or learning procedures.
Algorithms do not import training, evaluation or deployment entries.
Provide export services from training entries through explicit callbacks.
Pure tensor rewards and packing stay in core; backend readers stay with env.
Keep reference sampling with data, including online target sampling.
When moving code, retain file-relative paths and archived configuration bindings.
Use `holomotion/tests/test_entrypoints_and_config.py` to verify dependency direction.
