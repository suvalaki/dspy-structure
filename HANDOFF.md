# Codex handoff — design and requirements only

This bundle contains design documents, not source code, a scaffold or a completed build. The intended next step is to provide these documents to Codex in the target repository and instruct it to implement the project. No implementation has been started by preparing this bundle.

## Documents and authority

| File | Purpose |
|---|---|
| `AGENTS.md` | Persistent repository-level engineering instructions for Codex |
| `ARCHITECTURE.md` | System design, component boundaries, data flow, rationale and scope |
| `SPEC.md` | Normative detailed technical and code specification, including public APIs and coding standards |
| `PLAN.md` | Ordered milestones, compatibility spikes, parallel ownership and testing gates |
| `GOAL.md` | Delivery goal, mandatory acceptance gates and stopping criteria |
| `HANDOFF.md` | Reading order and copy-ready task prompt |

Read AGENTS, ARCHITECTURE, SPEC, GOAL and PLAN before implementing. SPEC is normative for technical details, GOAL for delivery evidence, and PLAN for sequencing. Prefer verified actual upstream APIs over illustrative pseudocode; record necessary deviations without widening scope. The architecture summary does not override SPEC.

## How to use

Extract the archive into a new or existing target repository. The files are at the archive root. If the repository already has an AGENTS.md, reconcile its instructions without discarding unrelated requirements. Then give Codex the following task prompt.

## Initial Codex prompt

> Read AGENTS.md, ARCHITECTURE.md, SPEC.md, GOAL.md and PLAN.md in full. Deliver the working v1 extension defined by GOAL.md, using SPEC.md as the normative technical specification and PLAN.md as the implementation sequence.
>
> Start with M0 upstream compatibility spikes and pin tested versions. Verify DSPy's actual lint, formatting, pre-commit and scoped typing conventions; reuse them. Reuse DSPy and Optuna capabilities instead of implementing replacement frameworks. Do not implement deferred features. The structural optimizer optimizes implementation identity only.
>
> Maintain IMPLEMENTATION_STATUS.md, including architectural decisions, deviations, commands, test outputs and gate evidence. Use parallel subagents only if available and follow the plan's ownership boundaries. Run and fix tests and linting at every milestone. Default tests and benchmarks must be offline; paid/live provider calls require explicit authorization. Do not invent test results or benchmark gains.
>
> Continue through the milestones until the working package and all feasible mandatory acceptance gates are satisfied, including the separate statement/branch coverage thresholds and per-module coverage floor. Do not stop after writing a scaffold, plan or tests that have not run. If an environmental blocker prevents a gate, finish all feasible work and record the exact blocker, affected gate and reproduction instructions. At completion provide the evidence-backed report specified in GOAL.md.

## Design-only status

This package is deliberately documentation-only. It contains no Python modules, test files, lockfiles, CI configuration, implementation artifacts or fabricated validation evidence. Codex is responsible for creating and validating those outputs during the build. Provisional defaults and version-sensitive integration points are identified in SPEC.md; actual dependency pins and lint configuration must be validated during M0.
