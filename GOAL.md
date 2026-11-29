# Codex goal — deliver a working DSPy structural optimizer

## Current follow-up — independent cookbook libraries (2026-11-29)

Refactor all cookbook examples into independently useful task libraries, retaining
shared infrastructure where behavior is genuinely common. The original G01–G14
gates remain mandatory. This follow-up authorizes offline engineering validation,
not fresh live or paid model calls; earlier measured demonstrations remain
historical evidence.

| ID | Refactor acceptance | Required evidence |
|---|---|---|
| F01 | Recipe-owned data contracts, pinned datasets, conversions, metrics, portfolios and settings | Independent imports/builds and preserved provenance/partition/portfolio tests |
| F02 | Typed Pydantic settings and native CliApp entry points | Executable pinned API/CLI tests, validation, documented explicit source precedence and credential secrecy |
| F03 | Independent generic task/decision model endpoints | Native DSPy provider-boundary tests; no required Ollama administration/catalog calls; explicit pinned-provider option |
| F04 | Understandable repeated inspection/build/setup/run behavior | Offline imports/help/default inspection, fresh isolated registries, explicit artifact replacement, scoped state restoration |
| F05 | Packaging, documentation and unchanged quality gates | Installed external-CWD commands, strict docs, lint/types/pre-commit, both supported interpreter suites and retained coverage reports |
| F06 | Historical evidence preserved | Original source/report hashes unchanged; no fresh performance claim or silent methodology change |
| F07 | Small explicit experiment application interface | Visible driver phases, native sampler strategy, ordinary observational callbacks, typed progress/failure/complete reports and standard logging with offline lifecycle/failure tests |

## User follow-up — OpenRouter decision sampling and recipe libraries

The user supplies an OpenRouter key through OPENAI_API_KEY in an ignored .env
and authorizes a live cookbook demonstration. Their clarification chooses DSPy
structure selection around a fixed Hugging Face model, rather than model training
or inference-hyperparameter search. Keep the original core acceptance gates.

| ID | Follow-up acceptance | Evidence |
|---|---|---|
| R01 | Existing five recipes and new decision recipe have their own pyproject and real core/shared-library dependencies | Buildable wheels, locked workspace, installed imports/CLIs outside repository CWD |
| R02 | Fixed Hugging Face task model and separate real OpenRouter selector | Exact GGUF content verification, independent native DSPy LMs, real rich-Choice provider spike, no credential disclosure |
| R03 | Sufficient bounded middleware context without held-out leakage | Task/metric/objective, eligible strategy semantics, active structure/selections, public selection demos and compact completed history; offline regressions and captured contexts |
| R04 | Existing DecisionSampler actually samples native Optuna structural choices | Study sampler instance, per-trial normalized probabilities and selected IDs, nested branch parameters, native budget and selector-free assessment/replay checks |
| R05 | Measured demonstration and context ablation | Matched Random/TPE/decision/no-history reports with real quality, failures, task calls, selector calls/tokens and explicitly labeled price estimates |
| R06 | Documentation, preservation and quality | Historical source/report hashes retained; new runnable guide; both Python suites, unchanged coverage floors, strict docs, lint/type/pre-commit evidence |

## Current user goal — real-data cookbook (2026-11-27)

Create at least five runnable recipes using known Hugging Face or DSPy datasets,
multiple hierarchical implementations per task, and local Docker Ollama. Measure
baseline versus selected programs and explain improvements, regressions, costs
and limits. The user authorizes local model downloads and inference for this goal.
The existing optimizer API and original mandatory quality gates remain in force.

| ID | Cookbook acceptance | Required evidence |
|---|---|---|
| C01 | Five public, reproducible datasets | Pinned dataset revisions, seeded row identities/content hashes, explicit splits, deterministic metrics and gold excluded from model inputs |
| C02 | Real alternative hierarchies | Direct plus two hierarchical root implementations per task, registered interchangeable children, ordinary DSPy/TypedModule discovery and offline dataflow tests |
| C03 | Runnable native optimization | Shared opt-in local Ollama runner using native DSPy LM/Evaluate and native Optuna Random/TPE; bounded trials, tokens and metric accounting |
| C04 | Completed measured comparisons | All five tasks assessed after selection on held-out rows, raw per-trial/per-row results, failures retained, baseline/selected quality and logical calls, scorer-free topology replay |
| C05 | Useful cookbook documentation | Setup, each recipe's contracts/tree/parameters, optimizer setup/run, result interpretation and cache/small-sample/generalization limits |
| C06 | Engineering evidence | Both supported Python suites, unchanged coverage gates, strict HTML/executable docs, Ruff, scoped typing, applicable pre-commit hooks and implementation/decision log |

Positive quality gains and general search-policy superiority are not acceptance
requirements. Do not tune against held-out results, implement deferred optimizer
features, or present interrupted experiments as final evidence.

## Mission

Implement, test, document and validate the v1 package defined in `SPEC.md`, following `PLAN.md`. Deliver an installable, lightweight DSPy-specific Python extension that selects registered implementations of nominal signatures inside native DSPy modules using Optuna, with an optional DSPy decision-model sampler whose probabilities adapt through context. The final compiled object is a normal DSPy module. Finish the implementation, not just a design or scaffold.

## Execution instructions

- Read `AGENTS.md`, `ARCHITECTURE.md`, `SPEC.md` and `PLAN.md` before changing code. Inspect the existing repository and preserve its conventions and unrelated work. If it is empty, create the package structure in the spec. Do not assume dependencies or credentials exist.
- Validate upstream APIs first with small executable compatibility spikes. Pin actual working versions/commit; prefer existing DSPy/Optuna capabilities to custom implementations. If a proposed helper differs from the installed API, adapt the thin bridge and document the change; never fake support or silently broaden scope.
- Work through milestones until all mandatory acceptance criteria pass. Use independent workstreams/subagents if actually available; assign clear ownership, avoid conflicting writes, integrate and review. Do not wait for user input on ordinary engineering choices; use the conservative defaults in SPEC.md. Record consequential deviations and unresolved blockers.
- After each milestone run its tests, fix failures and record evidence in `IMPLEMENTATION_STATUS.md`. Maintain a runnable main branch/worktree; do not declare success merely because tests were written. If live credentials/network are absent, complete offline integration tests and explicitly mark live validation as not executed. Do not make real paid model calls unless configured and explicitly authorized by the environment/user.
- No unbounded runs or expensive default benchmarks. Do not modify upstream installed packages, introduce mutation/discovery, train models or implement other optimizers. Keep the public API small and preserve the agreed structural-only objective. Avoid adding infrastructure to satisfy hypothetical future functionality.

## Mandatory acceptance gates

| ID | Requirement | Evidence required |
|---|---|---|
| G01 | Reproducible install and imports; tested dependencies pinned | Clean install command and version output; registry/choice layer independent of Optuna imports |
| G02 | Explicit registration, exact nominal compatibility, frozen portfolios, no inactive alternatives instantiated | Registry tests incl. same-schema different signatures, duplicate IDs, fresh instances and precompiled prototype state |
| G03 | Native embedded `ModuleChoice` and recursive conditional resolution | Root/nested/list/dict/tuple tests, stable branch IDs, bounded expansion, zero unresolved choices |
| G04 | Sharing semantics and isolation | Independent occurrences, shared key same ID/separate instance, alias same object, original and prototypes unchanged |
| G05 | Native Optuna optimization | Real Random/TPE studies with identical conditional space, default evaluator or custom scorer, native trial persistence and winner selection |
| G06 | Native DSPy decision probability sampling | Actual `Choice`/`Predict` adapter tests for Jev and generative routes with mocked provider boundary; valid weighted draw, error cases, history conditioning, separate task LM |
| G07 | Composable context middleware | Default lightweight Optuna history; optional descriptions/source; custom enrichment; disabling history for ablation; immutable action space |
| G08 | Extensible scoring | Default score parity with `dspy.Evaluate`; custom strategy objective/observations and shared budget accounting; no built-in local scoring needed |
| G09 | DSPy-style budget enforcement | Tests for all primary budget modes, reservations, concurrency inside native evaluator, exceptions and exhaustion; no overshoot or infinite loop |
| G10 | Compilation and reconstruction | Actual winner returned; `FixedTrial` replay, native save/load, no registry/Optuna/decision calls at inference; subsequent native optimizer smoke test |
| G11 | Documentation and executable examples | README with minimal working application, API, supported scope, budget units, trust/serialization, reproducibility limits, live provider setup and deferred capabilities |
| G12 | Reproducible benchmark harness | Small exhaustive reference + Random/TPE + semantic mock smoke benchmark; repeatable commands and measured outputs clearly labeled; live semantic benchmark optional |
| G13 | Final engineering review | Results and limitations; no remaining mandatory unimplemented stubs or unjustified duplicate frameworks |
| G14 | DSPy-aligned code quality and test coverage | Pinned upstream style audit and adapted Ruff/pre-commit configuration; lint, format and applicable scoped type checks pass; offline pytest passes; ≥90% statement and ≥85% branch coverage overall, ≥85% statement per substantive module, direct invariant tests, uncovered-branch review, CI and machine-readable coverage evidence |

All gates mandatory except credential-dependent live requests and positive research results. An offline mock benchmark demonstrates mechanics, not semantic superiority. Real benchmarks, if authorized and completed, must count semantic model calls and use comparable evaluation conditions. Do not invent quality improvements.

## Deliverables

1. Installable source package and dependency lock/configuration.
2. Deterministic unit, integration and regression suite exercising real pinned DSPy and Optuna (mock only provider calls where required), plus DSPy-aligned Ruff/pre-commit settings, CI, reproducible quality commands and coverage evidence.
3. Runnable example and benchmark harness with measured smoke-run output.
4. README and concise implementation status/review log recording exact commands, versions, results and deviations from SPEC.md.
5. Final report mapping G01–G14 to pass/fail/not-run evidence, unresolved risks and live-test instructions.

## Definition of done

A user can register two or more implementations per signature, embed nested `ModuleChoice` in an ordinary DSPy student, compile with Random/TPE or DecisionSampler, observe native trial history and scores, reconstruct a trial, and save/use the returned resolved program with native DSPy. Tests demonstrate the invariants and exact metric-budget accounting. G14 is a hard completion gate; do not lower thresholds or broaden coverage/lint exclusions to pass. No optimizer-generated implementation, prompt mutation, candidate growth or custom execution engine exists in v1.

When all gates pass, stop implementation and provide a concise evidence-backed completion report. If a gate cannot be satisfied due to environment limitations, finish all feasible work and report the exact blocker, affected gate and reproduction command; do not substitute an untested claim for evidence.
