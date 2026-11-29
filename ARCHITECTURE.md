# DSPy Structural Optimizer — architecture

Version 1.0 · Current architecture · Implemented

2026-11-29 cookbook refactor: each installable task library owns its dataset
revision, row contract, conversion, metrics, portfolio and typed settings.
Shared support owns generic disjoint sampling/provenance, native evaluation,
reporting and validated OpenAI-compatible LM settings. Recipe entry points use
Pydantic Settings CliApp; configuration is separate from structural registration
and selection. Imports, help, inspection and repeated build calls stay offline;
build calls create fresh explicit registries. Live execution requires --run,
environment/dotenv loading is explicit, and existing output artifacts require an
explicit overwrite choice. Scoped native cache/settings changes restore prior
state even on errors. Task and decision LMs have independent endpoint, model,
credential and generation settings, using native DSPy execution. Ollama model
administration and pinned GGUF verification remain explicit provider-specific
operations, not requirements on compatible endpoints. Historical sources,
reports and protocol remain unchanged; the refactor adds no live measurement or
claim of search-efficiency superiority.

The cookbook's small ExperimentDriver application object exposes configuration,
selection, finalization, held-out assessment and scorer-free replay phases.
An explicit strategy supplies a native sampler; ordinary lifecycle callbacks
observe detached events without changing Optuna state. TypedDict report variants
describe schema-1 progress, failure and completion JSON. Named standard-library
loggers supply diagnostics; CLIs configure handlers explicitly. Tracking adapters
may consume the callbacks, but no tracker/server dependency, custom execution
loop or core optimizer behavior is added.

Cookbook recipes are independently buildable dependent libraries under cookbook/,
with a shared application package and a common uv workspace lock. The OpenRouter
recipe uses an independent native DSPy decision LM and the existing DecisionSampler
as Optuna's actual sampler. Middleware projects task semantics and bounded
selection-only evidence/history; context recording is observational. The task
LM in the historical run served a content-pinned Hugging Face GGUF locally through Ollama. None of this
changes the core optimizer, creates a new search runtime or trains model weights.

The real-data cookbook is an application layer under cookbook/. Ordinary API
lessons live under examples/; cookbook imports and entry points use the installed
recipe packages directly. The former examples/cookbook forwarding layer is removed.
Dataset
conversion/metrics, isolated registered portfolios and the opt-in experiment
runner are separate conventional Python modules. Optional Hugging Face/LiteLLM
dependencies do not enlarge the core package requirements. The runner delegates
execution/evaluation to DSPy and selection to the existing optimizer with native
Optuna samplers; it adds reporting, not an execution or optimization engine.

Occurrence-specific constructor settings use `configure(native_module, ...)`.
It returns the same native object and records local metadata. Automatic discovery
and the existing resolver bind these settings over registered defaults before
sampling that occurrence. Configuration payloads are not structural children or
semantic context. Registry factories remain unchanged; configured candidate
records are local to resolution. Schema 5 fingerprints active source settings
for replay/resumption without persisting their raw values.

Optional setup scopes use native context managers and context variables.
`constructor_defaults` supplies nested defaults only to explicit configure calls,
which capture their own metadata. `registry_scope` supplies the default registry
target for registration and optimizer construction. Exiting restores the previous
context, without clearing entries or changing captured optimizer portfolios.
These scopes never intercept DSPy constructors or add inference-time routing.

Constructor configuration is explicit registration metadata expressed through
standard partial factories: `@register(init_args=(...), init_kwargs={...})` binds
the class constructor without changing that class or constructing a candidate.
Existing registry/resolver logic still constructs only selected alternatives.
Containers are captured shallowly and values remain application-owned references;
this adds no dependency-injection layer or runtime configuration search.

2026-11-27 deprecation amendment: native predictor signatures and
`TypedModule[Signature]` are the canonical contract interfaces. Composite
signature attributes, Annotated contracts and successful source inference are
lazy compatibility adapters that emit `LegacyAPIWarning`, scheduled for removal
in the next breaking release. `ContractError` replaces the old exception name.
Compiler session bookkeeping is private; old methods and helper/metadata imports warn
and delegate during migration. Explicit registries, `ModuleChoice`, `fixed`,
`resolve_program`, native Optuna hooks and documented extension protocols remain
supported. Canonical programs and examples must run with legacy warnings treated
as errors. The migration guide supersedes the earlier inference recipes below.

2026-11-27 review-fix amendment: contract metadata and replacement policy are
separate. Optional fixed occurrence metadata protects a node or atomic subtree;
ordinary typed/decorated discovery remains the common path. Safe module-state
access/copying and contract declaration merging are shared internal utilities.
A private compilation session holds a frozen registry for optimization and replay.
Pure resolve_program materializes selections without scoring. Selected native
branches are installed before semantic context is read. Stable enrichment records
are distinct from private resolver/session plumbing; no new execution model exists.

Latest user amendment: opt-in ``@register`` decorators can populate the package's
process-local ComponentRegistry from concrete TypedModule generic contracts.
StructuralOptimizer uses it when no explicit registry is supplied. Explicit
registries remain isolated. Normal Python imports execute registration; no
package scanning or runtime routing is introduced. Each optimizer retains the
snapshot bound to its study, and clearing the mutable registry preserves earlier snapshots and
compiled programs. Decorators return the native class unchanged.

Latest user amendment: ``TypedModule[Signature]`` is the explicit generic contract
interface for custom composites. It inherits native DSPy behavior unchanged;
standard Python generic introspection supplies exact nominal contracts to the
existing discovery prepass. Every selected implementation's nested modules pass
through the same registry lookup and resolver. Unregistered contracts stay fixed;
invalid/unbound/conflicting generic contracts fail explicitly. No execution graph
or automatic portfolio acquisition is added.

Implementation update, 2026-11-26: the package is implemented. The user has
clarified that automatic discovery of choice locations in ordinary typed DSPy
programs is the high-level interface; explicit ModuleChoice is the lower-level
interface. Both feed the same native resolver. Registry enrollment remains
explicit. See the amendment at the top of SPEC.md and the executable documentation
under docs/ for the current API and supported contract declarations.

The earlier restricted static forwarding recognizer now exists only for deprecated
compatibility. Unknown active contracts fail with ContractError before evaluation;
forward is never probed. Canonical typed programs do not load this source adapter.
Declared/registered contracts remain assertions of external compatibility.

This document explains the architecture and its rationale. `SPEC.md` is the normative code specification, `GOAL.md` defines acceptance, and `PLAN.md` defines the implementation sequence. Package API names describe this extension; upstream behavior is verified by executable integration tests.

## 1. Objective

Introduce implementation identity as a compile-time optimization parameter in DSPy. A nominal signature may have multiple registered implementations: a direct prediction, a mapping over independently assessed inputs, a batch strategy, a multi-stage program or deterministic computation. Implementations may contain additional unresolved choices. Optimize the whole resolved program against a supplied metric, not an assumed sum of local scores.

For a student P and fixed registry R, each valid conditional configuration z resolves to a concrete native DSPy module P(z). Search for a configuration maximizing the scalar validation objective J(P(z)). The length and active parameters of z can depend on earlier choices. The search does not modify prompts, demos, weights, implementation code or the registry.

The research hypothesis is that native DSPy decision-model probability evidence conditioned on semantic and empirical context can improve optimization efficiency relative to black-box search. This is a hypothesis to measure, not a required positive benchmark outcome.

## 2. Architecture and dependency boundaries

```mermaid
flowchart TD
    Manual[Explicit registration] --> Registry[ComponentRegistry]
    Future[Future discovery and config loaders] -.-> Registry
    Student[Native predictors and TypedModule composites] --> Resolver[Recursive module resolver]
    Explicit[Optional ModuleChoice controls] --> Resolver
    Registry --> Resolver
    Optimizer[StructuralOptimizer] --> Resolver
    Optimizer --> Study[Optuna Study]
    Resolver --> Bridge[Decision metadata bridge]
    Resolver --> Trial[Trial suggest_categorical]
    Study --> Trial
    Trial --> Native[Native Optuna sampler]
    Trial --> Decision[DecisionSampler]
    Bridge --> Decision
    Study --> Middleware[Context middleware]
    Middleware --> Decision
    Decision --> DSPy[DSPy Predict and experimental Choice]
    DSPy --> Weighted[Standard weighted categorical draw]
    Weighted --> Resolver
    Native --> Resolver
    Resolver --> Concrete[Concrete native DSPy program]
    Concrete --> Scoring[ScoringStrategy]
    Scoring --> Evaluate[Default DSPy Evaluate]
    Scoring --> Budget[DSPy-style metric budget]
    Scoring --> Study
    Study --> Winner[Best completed trial]
    Winner --> Final[Resolved native DSPy module]
```

### Component management

`ComponentRegistry` is an application-owned, explicitly populated collection of `ComponentSpec` records. Index by exact DSPy signature class identity. IDs are stable, unique strings. Factories instantiate fresh modules; module prototypes retain existing optimized state via copying. Registry metadata may include descriptions and application information, but not optimization scores or search policies. The registry does not import Optuna, discover components automatically or depend on optimization.

The registry is the boundary for future discovery/configuration adapters. An immutable snapshot fixes eligible portfolios for the duration of a study. The application controls registration, resources and candidate semantics.

### Composition

Native predictor signatures and `TypedModule[Signature]` composite declarations
establish exact nominal contracts before evaluation. Each active registered
contract becomes a structural choice, including children introduced by selected
alternatives. `fixed` separately controls replacement of a node or atomic subtree.
The lower-level placeholder below adds restrictions and explicit sharing to that
same resolver.

`ModuleChoice` is a native `dspy.Module` placeholder that holds the required signature, optional eligible IDs and optional shared key. It does not hold instantiated alternatives. Ordinary DSPy modules may contain these placeholders and ordinary fixed submodules. Unresolved placeholders fail if executed.

Resolution copies the student, discovers placeholders using upstream traversal where suitable, requests categorical selections and replaces placeholders with concrete modules. Recursively resolve choices introduced by selected implementations. Never instantiate inactive branches. Supplement upstream traversal only where necessary for alias-aware replacement and containers. Support root choices, deterministic branch-qualified IDs and bounded expansion. Final inference uses ordinary DSPy semantics with no registry or sampler dependency.

### Optimization

`StructuralOptimizer.compile(student, trainset=..., valset=...)` integrates the resolver with `study.optimize`. The study owns categorical parameters, trial lifecycle, persistence, objective values and history. Native Random and TPE samplers must work on exactly the same space as the semantic sampler. Architecture trials are sequential in v1; native DSPy example-level concurrency remains available.

`DecisionSampler` is the minimal Optuna sampler adapter for native DSPy experimental `Choice` probability evidence. It is not a new stochastic optimization algorithm. The resolver registers the current signature, path and eligible candidates before `trial.suggest_categorical`. The sampler enriches context, obtains probabilities using native DSPy Jev or supported generative decision route, validates evidence, and draws using a standard weighted categorical primitive. Optuna persists the ID. Its ordinary RandomSampler does not provide a public arbitrary-probability option; the adapter supplies that missing bridge. No custom annealing, numerical calibration, exploration schedule or learned policy weights.

### Scoring and budgets

`ScoringStrategy` receives a resolved program plus evaluation context and returns a scalar objective and JSON-compatible additional observations. Default `ProgramScoring` delegates to native `dspy.Evaluate` over a fixed validation set. The scorer owns evaluations; middleware owns their presentation. Component-level scoring is an extension point, not a required v1 implementation.

Use DSPy-style evaluation budget modes (`auto`, `max_full_evals`, `max_metric_calls`) plus native Optuna time/trial limits. Reserve a conservative metric-call upper bound before starting an evaluation; account for actual calls, including failures, and release unused reservations. Never publish incomplete evaluations as equivalent full scores. Metric calls are not tokens or monetary cost.

## 3. Choice identity and sharing

| Case | Expected semantics |
|---|---|
| Distinct placeholders, same signature | Independent parameters and instances |
| Distinct placeholders, same explicit shared key | Same candidate ID, separate instances |
| Multiple references to same placeholder object | One parameter and same concrete instance |
| Nested choice in different candidate branches | Distinct branch-qualified parameter identities |
| Runtime loop calling same selected module | No additional structural parameter |

Shared keys require identical nominal contracts and canonical portfolios. Preserve ordinary module aliases and preoptimized state; use native DSPy copy functionality and verify its alias behavior. Candidate factory results must be stable across trials. Fixed candidate sets do not guarantee termination: cap depth and expansion without forbidding finite recursive decomposition.

## 4. Trial lifecycle

```mermaid
sequenceDiagram
    participant O as StructuralOptimizer
    participant T as Optuna trial
    participant R as Resolver
    participant S as DecisionSampler (optional)
    participant E as ScoringStrategy
    O->>O: Freeze registry, validate budget and study
    O->>T: Native study.optimize objective
    T->>R: Copy student and resolve
    loop Each active unresolved choice
        R->>R: Find eligible components, register decision metadata
        R->>T: suggest_categorical(name, ids)
        T->>S: Sample if semantic sampler selected
        S->>S: Build context, native DSPy Choice, weighted draw
        S-->>T: Candidate ID
        T-->>R: Selected ID
        R->>R: Instantiate selected component, replace aliases
    end
    R-->>T: Concrete module and selections
    T->>E: Reserve budget and evaluate
    E-->>T: Objective and observations
    T-->>O: Completed trial, native history
    O->>O: Stop when budget or native stopping limit reached
    O-->>O: Return best concrete native DSPy module
```

The sequence shows the semantic route; native Optuna samplers bypass the semantic bridge. `FixedTrial` replays the same resolver without any sampling. No bespoke ask/tell lifecycle, no extra history database, no architecture-specific execution engine.

## 5. Context is the policy adaptation mechanism

The frozen decision model produces probabilities p(a | C) over eligible implementation IDs. C changes as native Optuna trial scores accumulate. Sequential decisions see prior choices in the same trial. The model receives current nominal signature, candidate identities, module path, visible partial program and objective. Default history middleware supplies bounded recent completed trials and the best trial using native Optuna history. Optional middleware adds descriptions or source. Future custom middleware may add trace-derived context, local scores or summaries. Middleware cannot alter the action space or run hidden extra evaluations. Source and trace disclosure are explicit opt-ins.

Unmeasured implementations are eligible; absence of evidence is not a zero score. Program scores describe whole configurations, not causal contribution of a single component. No forced exhaustive pre-evaluation. Zero-probability candidates cannot be sampled by that distribution; native alternative samplers remain available. No assertion that context conditioning improves monotonically or trains model weights.

## 6. Return, replay and deployment

Return the best successfully evaluated concrete native DSPy module, preserving its selected state where practical. Retain the native study on the optimizer, with optional lightweight stats following DSPy conventions. Do not indiscriminately mark the entire module `_compiled` and thereby prevent compatible subsequent optimization. Native DSPy full-program save/load is the deployment path; state-only save requires rebuilding the architecture. Replay uses `FixedTrial` with the same student and unchanged registered factories. Reproducibility of architecture does not imply identical stochastic outputs. Native serialization containing executable objects is for trusted artifacts only.

## 7. Reuse versus new functionality

| Reuse | Implement only the missing bridge |
|---|---|
| DSPy signatures, modules, execution, copy, traversal | Nominal registration, placeholders, reference-preserving recursive replacement |
| Optuna categorical distributions, samplers and studies | Semantic decision metadata bridge and probability-weighted adapter |
| DSPy rich Choice, Predict, LM, caches | Context construction, configurable middleware |
| DSPy Evaluate | Pluggable scorer and budget accounting |
| Optuna FixedTrial, DSPy save/load | Thin replay and winner restoration |
| GEPA, MIPROv2, Flex | No new optimizer implementation; external composition only |

No new program IR, execution runtime, model client, mutation engine, history service, prompt optimizer, or statistical search engine.

## 8. Implementation scope and future work

**V1:** explicit registration, native embedded placeholders, fixed portfolios with conditional topology, independent/shared selection, native samplers, native DSPy semantic decision adapter, context middleware, native full-program scoring plus extension interface, evaluation budgets, native serialization and trial replay, tests and reproducible benchmark harness.

**Deferred:** automatic codebase discovery and config loaders (independent registry acquisition); portfolio expansion and revision management; integrated Flex/GEPA mutation and promotion; component-specific scorer and invocation cache; runtime choices; distributed trials; numerical policy updates or decision-model training. Structural optimization selects implementations only; prompt and demonstration optimization may be performed separately using native DSPy optimizers. Future component-specific scoring must distinguish actual input, target, selected implementation state, metric and evaluation environment. Independent invocation scores are not equivalent to scores for joint inputs.

## 9. Quality and acceptance

Match the actual pinned DSPy upstream style, Ruff settings and relevant pre-commit/type-checking conventions. Use deterministic pytest unit and real-library integration tests by default offline, mock external provider boundaries only as needed, and enforce at least 90% overall statement coverage, 85% overall branch coverage and 85% statement coverage per substantive module. The numerical thresholds are project requirements, not a claim about DSPy's thresholds. Follow SPEC.md for detailed quality requirements and GOAL.md for the acceptance gates. No claim of superior search performance without real measurements.

## 10. Verified integration and remaining limits

Executable compatibility tests establish pinned DSPy/Optuna behavior for module copying and reference sharing, dynamic Choice probability extraction in both supported routes, metric-call accounting under native evaluation, and reconstruction/save/load with subsequent native optimizer compatibility. Both decision routes use mocked provider HTTP boundaries in offline tests. The subsequent user-authorized OpenRouter cookbook adds real bounded generative decision sampling around a fixed local Hugging Face model; its measured runs show no held-out improvement on the small recorded sample. No general semantic-search superiority is claimed. See docs/cookbook/decision.rst, IMPLEMENTATION_STATUS.md and evidence/ for actual results and supported boundaries.

Implemented engineering defaults: standalone package designed for upstream compatibility; native TPE if unspecified; history window 20 plus best; 20/50/100 full-evaluation auto presets; sequential architecture trials; explicit failure on invalid probability evidence; finite recursion limits; one scalar maximized objective. See SPEC.md for exact normative behavior. Application factories, external resources, task correctness and compatible replay conditions remain application responsibilities.
