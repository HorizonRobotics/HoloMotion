# holodeploy project knowledge base

English | [简体中文](CLAW.md)

`claw/` is the common entry point for people and agents looking up project knowledge, decisions, practices and tasks. Its categories follow the `~/ws/conductor/claw` convention; the content applies to this project.

## Start here

1. Read [AGENTS.md](../AGENTS.md) and follow the robot safety rules and repository conventions.
2. Read the [architecture](architecture/README.en.md) for modules, data flow and detailed design.
3. Before changing code, consult [RFCs and decisions](rfc/README.en.md), [SOPs](sop/README.en.md) and [lessons](lessons/README.en.md).
4. Use the [task directory](tasks/README.en.md) to find and maintain pending work, acceptance criteria and completion records.

## Directory responsibilities

| Directory | Contents | Entry point |
| --- | --- | --- |
| `architecture/` | Current architecture, module boundaries, data flow and detailed design; `history/` preserves superseded designs | [Architecture](architecture/README.en.md) |
| `rfc/` | Major proposals, discussion outcomes, tradeoffs, status and superseding decisions | [RFC index](rfc/README.en.md) |
| `sop/` | Repeatable development, review and diagnosis procedures for agents | [SOP index](sop/README.en.md) |
| `lessons/` | Evidence-based incident reviews, root causes and prevention | [Lesson index](lessons/README.en.md) |
| `tasks/todo/` | Pending goals, scope, dependencies and acceptance criteria | [Pending tasks](tasks/todo/README.en.md) |
| `tasks/done/` | Completed tasks, validation and delivery records | [Completed tasks](tasks/done/README.en.md) |
| `notes-before-release/` | Risks that must be addressed before release; clear the directory at release | [Notes](notes-before-release/README.md#english) |

## Maintenance

- `docs/` is for holodeploy users: installation, deployment, operation, configuration and data-export manuals. Put design, implementation details and validation records under `claw/`; `contracts/` continues to define versioned protocols. Prefer links to full duplication.
- Put new project knowledge in the categories above. Update relevant descriptions and indices when implementation changes.
- Architecture describes current behavior; RFCs distinguish proposals from decisions; tasks describe future work. Do not present a suggestion as an approved decision or a historical test as current validation.
- State the source and scope of conclusions. Preserve historical records when superseded and link the replacement.
- SOPs do not override root safety rules. Report static checks, simulation, no-writer robot checks and robot actuation results separately.
- Do not commit model weights, private site configuration, credentials, full videos or large runtime artifacts. Record the necessary hashes and evidence locations in documentation.
