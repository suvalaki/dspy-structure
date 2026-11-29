# Implementation plan — DSPy Structural Optimizer

2026-11-29 cookbook independence follow-up: inspect current source/evidence and
verify pinned Pydantic Settings CliApp and native DSPy endpoint construction APIs
first. Move each task's specifications, conversions, metrics and settings into
its buildable recipe library; retain generic sampling/evaluation/reporting in
shared support. Replace scattered CLI plumbing with typed settings, explicit
source precedence and independent OpenAI-compatible task/decision endpoints.
Keep Ollama provisioning/content verification explicit and preserve exact
historical reports and protocols. Validate offline imports/help, isolated repeat
builds, artifact behavior, failure restoration, installed execution and all
existing quality gates. Follow the existing validation/integration ownership
boundaries; do not change core structural semantics or run live/paid calls.
The user's later OO clarification adds a small single-use ExperimentDriver with
visible phases, native sampler strategies, observational callbacks, typed report
variants and standard logging. Verify native callback order, detached snapshots,
failure-phase checkpoints and library/CLI logging ownership. Keep tracking
integration optional and application-owned; add no scheduler or framework.

2026-11-27 OpenRouter/dependent-library follow-up: preserve exact historical
recipe sources/reports, package shared utilities and all recipes as buildable
workspace libraries, verify installed execution outside the checkout, then add
a fixed Hugging Face GGUF/local-task recipe with an independent OpenRouter
decision LM. Validate real native rich-Choice provider evidence, content-pin
task weights, supply bounded task/strategy/selection/history middleware and
retain actual contexts/probabilities/draws and separate selector costs. Run
matched Random/TPE/full-context/no-history studies with fixed budgets/held-out
policy, record all outcomes and failures, update docs/governing evidence, then
rerun both interpreter suites, coverage, strict docs and existing quality gates.

2026-11-27 cookbook follow-up: validate the installed local Ollama/DSPy provider
route and explicit generation bounds. Pin five public Hugging Face datasets,
keep gold out of inputs, implement isolated direct/decomposed/reviewed portfolios
with nested alternatives, and verify them with offline native DSPy tests. Use
the existing optimizer and native Random/TPE for bounded real local experiments;
separate selection from final assessments, retain failures/costs/provenance and
verify scorer-free architecture replay. Generate comparison tables from completed
reports, document every recipe/setup/API/result and limits, then run both supported
interpreters and all existing quality gates. Keep recipe implementation, dataset
conversion and runner responsibilities separate; no core engine changes.

2026-11-27 setup-scope follow-up: add constructor_defaults and registry_scope
using standard context managers/context variables; test nesting, precedence,
exception restoration, independent contexts/tasks and compilation after scopes
exit. Keep explicit configure calls and captured metadata, preserve registries
and bound optimizers, and document scope limits without constructor interception.

2026-11-27 occurrence-configuration follow-up: attach configuration to ordinary
native module instances, bind it through registered constructor factories, and
preserve automatic choice discovery. Cover independent settings, nested branches,
defaults/overrides, deferred required arguments, explicit factories/controls,
aliases, fixed boundaries, payload exclusion, native copying/saving, replay and
schema-5 compatibility digests. Keep configuration values out of semantic context.
Update executable examples, parameter/API guides and retained quality evidence.

2026-11-27 configured-decorator follow-up: bind explicit init_args/init_kwargs
through standard partial factories, reusing constructor validation and existing
registration/resolution. Test lazy construction, argument validation, unchanged
classes, shallow container capture, nested configured replacement and replay.
Keep semantic class descriptions/source useful without exposing bound values.
Update executable guides, the decorator example, parameter reference and evidence;
run both supported interpreter suites, strict docs and unchanged quality gates.

2026-11-27 deprecation follow-up: isolate legacy composite metadata/source
inference behind lazy compatibility adapters, emit actionable warnings, introduce
canonical ContractError with deprecated importing alias, and migrate examples,
internals and primary docs. Retain explicit composition/native sampler controls.
Test all compatibility entry points and warning provenance, run canonical flows
with LegacyAPIWarning as an error, add CI checks and a dedicated migration guide,
then refresh supported-interpreter coverage and documentation evidence.

2026-11-27 accepted review follow-up: fix contract/choice boundary recursion with
fixed/atomic occurrence controls; retain explicit restrictions and sharing. Add
regressions for mutable scalar copying, immutable native state, unchanged-setter
rewrites, static call/annotation/conflict safety, discarded interiors, actual
semantic partial structure, scorer subclass costs and historical-winner snapshot
restoration. Consolidate state access and contract merging, reuse compile analysis,
scope semantic sessions, add pure materialization and validation-only compilation.
Update compatibility schema/docs and test both supported interpreters, native
serialization/replay, semantic provider mocks and all quality/coverage gates.

Latest accepted work (2026-11-26): add opt-in TypedModule class decoration that
registers the inferred nominal contract in a package registry by default. Make
the optimizer's explicit registry optional, preserve isolated overrides and
frozen compile snapshots, and provide inspection/reset between sessions. Test
decorator validation, unchanged classes, zero eager construction, import/duplicate
semantics, default nested selection/replay, snapshot isolation, native deployment
and Optuna-free imports. Update executable documentation and retained quality
evidence without implementing package scanning or changing the resolver.

Latest accepted work (2026-11-26): implement ``TypedModule[Signature]`` using native
DSPy inheritance and standard generic introspection; feed its concrete contracts
into existing discovery and selected-factory validation. Validate generic binding,
inheritance, nominal conflicts and native copy/save/load, then exercise registered
alternatives at multiple nested levels with conditional branch identities, aliases,
native/semantic samplers and exact replay. Update the executable nested example,
Python documentation and retained quality evidence on both supported interpreters.

Further accepted work (2026-11-26): add restricted static contract inference for
unchanged forwarding methods and explicit return contracts; reject unresolved
automatic programs before scoring. Reuse the same resolver, selected-root
registration assertions and FixedTrial replay. Cover successful forms and direct
failure paths, no-forward/no-provider preflight, source availability, annotations,
aliases/cycles, inferred-root identities and study schema compatibility. Preserve
manual mode and explicitly declared arbitrary composites. Update executable docs,
run both supported interpreters and retain coverage/quality evidence.

Post-v1 user amendment (2026-11-26): add automatic typed choice-location discovery
as the primary interface, preserving ModuleChoice as the lower-level interface.
Use native signatures and explicitly typed composite contracts; reuse the existing
resolver and Optuna lifecycle. Extend upstream, alias/conditional/container,
replay, semantic and isolation regressions, then rerun all quality/coverage gates.
In parallel, build robust Sphinx Python documentation with generated API
references, complete parameter descriptions, numerous offline executable guides,
strict warning-free builds, drift checks and matching CI validation. No automatic
public hosting or live-provider calls are part of this amendment.

This plan is an execution sequence for `GOAL.md` and `SPEC.md`. Do not implement later-stage optional capabilities before required gates. Milestones are ordered by dependency; each ends with executable evidence. Run relevant pytest and Ruff checks in each workstream, record coverage of implemented modules, and enforce full package thresholds at M6.

## M0 — Inspect and validate upstream integration

Inspect repository, existing tooling and dependencies. Establish a tested DSPy/Optuna version pair (or pinned commit where release does not support decision types). Set up project/lock and offline pytest. Audit the pinned DSPy CONTRIBUTING.md, pyproject.toml, pre-commit configuration and relevant CI; mirror Ruff lint/format rules and applicable hooks, adapt package paths and import identity, record the upstream revision and differences. Configure pytest-cov branch coverage, separate threshold checks, and a minimal CI workflow per SPEC.md §12. Create small disposable spikes or retained compatibility tests:

- Native DSPy `Module` traversal, copy, path replacement, aliases, lists/dicts/tuples, precompiled predictor state and root placeholder. Identify actual helper names; compare native traversal deduplication to alias-aware needs.
- Actual dynamic rich `Choice` signature, nonempty output description, `.probabilities` via native DSPy routes. Use offline fake provider response through real adapter boundaries for both routes; inspect real API if optional credentials provided. Confirm selector LM isolation.
- Native Optuna sample hook ordering, already-selected params, shared repeated suggestion, conditional branch IDs and `FixedTrial` replay. Confirm ordinary categorical sampling has no arbitrary weighted parameter; standard weighted primitive is sufficient.
- Native `Evaluate` result and metric invocation/error/thread behaviour; native save/load and downstream compile compatibility. Inspect MIPROv2/GEPA budgeting precedent.

Record versions, exact commands, outcomes, APIs requiring deviations and any real blocker in `IMPLEMENTATION_STATUS.md`. Do not add a replacement framework if a spike fails. Gate: compatibility facts proven or explicitly limited; package toolchain runs.

## M1 — Registry and native composition

Implement registry/spec, frozen snapshot, module prototypes, `ModuleChoice` and internal resolution. Build deterministic tests using small real DSPy modules with Python-only forward methods. Implement canonical parameter identity, alias-aware replacement (reuse native utilities), candidate restrictions, sharing, cycle/expansion guards. Start with `FixedTrial` replay; no sampler or scoring dependency yet. Add tests for inactive factories never invoked and original/prototype state unchanged. Gate: G02–G04 and replay portion of G10.

## M2 — Scoring, budget and native Optuna compilation

In parallel with M1 once interfaces are fixed, implement `ScoringStrategy`, `ScoringResult`, default `ProgramScoring` and reservation-based metric budget. Test with real native Evaluate including example-level threading and failure paths. Integrate StructuralOptimizer with actual `study.optimize`, native Random/TPE, scalar maximize, study config checks, trial attributes and stopping callback. Retain best program, expose study and reconstruction. No decision-model code required for this stage. Gate: G05, G08, G09 and deterministic winner tests. Use explicit enqueued trial to prove exact optimum in test; unforced search for benchmarks.

## M3 — Semantic sampler and context pipeline

Parallelizable after M1 establishes DecisionSpec/bridge contract. Implement native `DecisionSampler` as an Optuna sampler; register per-trial metadata before `suggest_categorical`, bind/unbind session, extract validated native Choice probability evidence and use standard weighted categorical draw. Implement minimal context/middleware pipeline and default Optuna history; optional descriptions/source, history opt-out and custom enrichment. Test actual native decision adapters through mocked provider responses, including two backend paths, correct choice distribution, previous choices, changed history, singleton bypass and malformed probability evidence. Test source unavailable and action-space immutability. Gate: G06–G07 and full structural compile using semantic sampler.

## M4 — Persistence and native compatibility

Validate full-program serialization and state-only save after replay. Assert resolved winner has no search objects/choices and can execute with decision model disabled. Verify subsequent native optimizer on eligible resolved student, with previously compiled prototype behavior documented. Test study resumption/reconstruction incompatibility and budget scope. Gate: G10.

## M5 — Examples and experiments

Create runnable deterministic example demonstrating conditional choices, registry, shared selection, standard and semantic samplers (offline mock mode explicitly labeled). Add optional provider example with clear opt-in. Implement small exhaustive benchmark reference; compare Random, TPE (and multivariate/group when supported) and semantic mock, configurable seeds and budgets, unique architectures, best score versus metric calls, elapsed time and decision calls; optional live semantic/ablation path. Output raw CSV/JSON or console data using simple standard libraries, no dashboard. Run smoke benchmark and store real output. Gate: G11–G12.

## M6 — Review and handoff

Run clean install, full offline tests, Ruff lint and format checks, applicable pre-commit and scoped type checks. Run coverage with branch measurement and enforce G14 (90% statements, 85% branches overall; 85% statements per substantive module); inspect missing lines/branches and add meaningful regression tests before acceptance. Record raw coverage totals, per-file results, commands and any justified exclusions. Verify CI configuration matches the local commands and pinned upstream style. Review implementation against every requirement in SPEC.md and G01–G14; check for scope creep, hardcoded provider responses in production, accidentally serialized optimizer objects, hidden mutable state, budget exhaustion, and duplicate functionality. Run a fresh-process save/load test. Review docs against actual API, correct examples. Update status and final report with exact versions/commands and results. Gate: all feasible mandatory criteria satisfied; list any true blockers, never mark unexecuted tests passed.

## Parallel work breakdown (if multi-agent tooling is available)

| Workstream | Owns | Dependencies |
|---|---|---|
| A: Composition | registry.py, choice.py, resolver.py, their tests | M0 DSPy spike |
| B: Evaluation | scoring.py, budget.py, their tests | M0 Evaluate spike |
| C: Decision policy | sampler.py, middleware.py, their tests | Agreed DecisionSpec/metadata interface from A; M0 Choice/Optuna spikes |
| D: Integration | optimizer.py, integration tests | A/B public interfaces; C for semantic integration |
| E: Validation | examples, benchmarks, README, independent review | Agreed public API; executable integrated package |

Coordinator owns pyproject/lock, shared interfaces, merge decisions and status. Freeze interfaces before parallel implementation; use disjoint file ownership and small diffs. Review each branch against SPEC.md, integrate tests and resolve conflicts rather than blindly merge. If no subagents, execute milestones serially. Do not require multi-agent machinery in the delivered package.

## Status template

In `IMPLEMENTATION_STATUS.md`, record each milestone: status (pending/in progress/passed/blocked), changed files, test commands and outputs, deviations with rationale, and next dependency. Maintain gate matrix G01–G14. At completion record real versus mocked tests, credential-dependent skips, exact version/commit, benchmark conditions and limitations. Keep the log concise and factual.
