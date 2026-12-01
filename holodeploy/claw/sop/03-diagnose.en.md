# Diagnosis and lessons SOP

English | [简体中文](03-diagnose.md)

1. Record version/commit, configuration, host architecture, time, symptoms and validation category.
   Separate static checks, simulation, hardware checks without actuation and hardware actuation.
2. Establish facts from logs, status, configuration and existing evidence; label unverified causes as hypotheses.
   A ready flag, device enumeration or source FPS does not prove the full path works.
3. Narrow reproduction, preferring offline fixtures, null HAL, loopback or explicitly shadow configurations.
   Check effective configuration and targets first; a filename alone cannot prove there is no robot actuation.
4. Do not hide issues by changing safety limits, system time or drivers; follow AGENTS.md confirmation rules for hardware actuation.
5. After fixing, validate the original trigger and adjacent fault paths; separately record executed, skipped and failed checks.
6. Once the root cause is established, use the [lesson template](../lessons/template.en.md)
   to record symptoms, root cause, fix, prevention and evidence; put unresolved follow-ups in [to do](../tasks/todo/README.en.md).

Include only necessary log excerpts. Keep models, large videos, caches and private
configuration in suitable runtime directories; repository docs record their sources,
checksums and applicability.
