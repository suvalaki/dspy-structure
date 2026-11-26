# Repository instructions for Codex

Read `ARCHITECTURE.md` (system design), `SPEC.md` (normative technical specification), `GOAL.md` (delivery and acceptance gates), and `PLAN.md` (sequencing) before implementation. The task is to deliver the working v1 package and evidence, not to expand the architecture.

- Reuse DSPy signatures/modules/traversal/evaluation/decision types/serialization and Optuna search/trials/storage. Only implement missing structural integration. User amendments permit typed choice-location discovery and restricted, nonexecuting static forwarding inference, with explicit errors for undetermined contracts. No automatic codebase discovery/portfolio acquisition, dynamic portfolios, mutation, nested prompt optimization, model training, runtime routing or new execution/optimization engine.
- Verify pinned upstream APIs through executable tests before relying on pseudocode. Prefer small dependency surface, native conventions, deterministic tests and documented explicit failures.
- Keep registry, native module resolution, scoring and semantic context concerns distinct. Structural optimizer changes implementation selection only. Do not change registered component state or original student.
- Preserve existing repository conventions and unrelated user changes. Run tests at each gate. Do not invent credentials, pay for model calls by default, or report unexecuted work as complete. Record real blockers/deviations in `IMPLEMENTATION_STATUS.md`.
- Use GOAL.md gate matrix to decide when finished. If subagents are available, follow PLAN.md ownership boundaries and integrate/review their work; otherwise execute serially.

- Match the pinned DSPy revision’s Google Python style, Ruff configuration and applicable pre-commit hooks; use its exact lint/format settings with only justified extension-specific adaptations. Verify upstream settings before coding. Run Ruff lint/format and relevant pytest checks after each milestone.
- G14 is mandatory: offline pytest must pass, with ≥90% statement and ≥85% branch coverage overall and ≥85% statement coverage per substantive module. Use coverage.py/pytest-cov branch measurement and separate threshold checks, test critical failure paths directly, retain reports, and do not relax rules/exclusions or game the metrics. Provide matching local/CI quality commands and record actual results.
