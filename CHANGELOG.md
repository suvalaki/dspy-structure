# Changelog

## Unreleased explicit cookbook study script

Add a small typed script for an explicit JSON settings file, native cache
directory and execution gate. Its visible `main` calls `dspy.configure_cache`
before `execute`, once for the campaign; setup stays outside the core and generic
runner. JSON separately declares task/decision cache flags and is validated as
`ComparisonSettings`. Inspection configures no cache and loads no data; JSON
`run=true` cannot bypass the script's `--run`. An application can supply its
validated frozen loader through Python without adding a dataset API. Document
the 200/400-row, three-seed, 39-attempt local study, with one native namespace
across all nine studies and separate unused calibration rows.

## Unreleased native cache setting pass-through

Pass the existing task and decision cache settings directly to native DSPy.
Task caching now defaults on and decision caching remains off by default; both
explicit booleans are supported. Remove the comparison-only cache prohibition,
cache-disabling scope and forced client mutations. Plans record actual settings,
and the runner preserves the caller's global native cache between studies.
Native ``dspy.configure_cache`` remains the backend/directory interface. Repeated
trials still count and run native evaluation, metrics and enabled reference traces;
only matching LM responses are reused. No score, module-output or subtree cache
is added. Historical uncached evidence is unchanged.

The local MLflow Compose image includes the pinned upstream DSPy3.5 chat UI fix.
Only frontend assets are rebuilt; the3.18 backend, SDK, native autologging and
existing trace records remain unchanged.

For future sampler-comparison runs with tracing enabled, add dataset reference
answers to article root traces through a native DSPy evaluation callback and
MLflow expected_answer expectations. Keep native autologging and gold-free model
inputs. Callback state expires after evaluation/errors; disabled tracing adds
no annotations. Existing verified article traces can be annotated without new
inference or changing their spans, predictions, metrics or trial results.

## Unreleased trial-count runner replacement

Replace the sampler-comparison application's time-to-target protocol with
best-score-by-trial reports and an optional accuracy target for early stopping
and trials-to-target. The default budget is 39 native attempts per sampler/seed;
repeats, failures and pruning consume it, without exhaustive-coverage guarantees.
Targetless execution uses the full budget, keeps target metrics null and omits
attainment rows. With a target, nonhits retain null counts and attainment includes
all observed runs. Delete custom clocks, latency/usage
counters, deadline settings and timing report fields without aliases or a
deprecation path. Endpoint request timeouts remain transport configuration.

Add small typed runner lifecycle callbacks and an MLflow logging callback.
Runner setup uses normal MLflow experiment/run configuration and native DSPy
autologging. Callback stages expose optimization-run, trial, assessment and final
outcomes; no Optuna autolog function or deprecated integration is introduced.
MLflow trials, heldout assessments and optimization summaries are flat records
with sampler/seed/order parameters, without a parent-run hierarchy.
Native tracing supplies durations. MLflow remains an optional Python extra;
an opt-in Compose profile provides a local tracking UI with the official 3.18.0
image, loopback binding and persistent SQLite/artifact storage. Historical
timing-based artifacts and prior 55% target runs keep their original measured
meaning and grouping; they are not rewritten to the new protocol.
The fixed 39-configuration AG News portfolio and four-export core API are
unchanged.

## Unreleased native decision-model correction

Require native decision capability when constructing `DecisionSampler`; ordinary
chat clients are rejected. The sampler consumes System One choice probabilities
through DSPy's existing native transport, without chat-generated confidence
numbers or token-logprob scoring. Cookbook task chat settings and native decision
settings/builders are separate; decision settings expose no unsupported generation
controls. Offline provider-boundary checks exercise `/v1/systemone` explicitly.
Historical chat-selector measurements remain preserved and are labelled as such;
they are not native decision-model performance evidence. No live inference or
version/dependency change is included.

## Original cookbook addition — superseded timing protocol

Add a separate AG News sampler-comparison application over 39 fixed prewritten
configurations. Typed inspection/settings and JSON/CSV reports compare native
Random, grouped multivariate TPE and DecisionSampler with paired seeds, complete
decision overhead, explicit target/deadline/failure semantics and separate heldout
assessment. Offline mocks validate accounting only; no live pilot or efficiency
claim is included. Existing core APIs and eight package versions remain 0.2.0rc3;
the additive workspace distribution uses the same prerelease.

## 0.2.0rc3 — named lazy shared dependencies (2026-11-29)

Registry.dependency(Type, id=...) declares a logical shared instance. Its constructor uses the existing Registry.adapter decorator. Build.shared(type_or_id) constructs on demand, validates with isinstance and memoizes by ID for one build. Same-type named resources remain independent; unique type shorthand honors explicit IDs. One collision-checked namespace distinguishes components and dependencies.

Provider frames can request other shared dependencies, detect cycles and retain failures without retry. They cannot consume structural children or add Optuna decisions. Structural ownership, complete preselection and all removed factory/legacy APIs remain unchanged. Every build/replay/nested or independent concurrent build gets fresh private caches.

Provider settings are explicitly bound; root kwargs are never injected. Application code owns cleanup and resource serialization limits. No ancestor scopes, global/contextvar cache, automatic close or runtime manager is added. The new offline lesson shows nested choices, primary/reporting pools, lazy counts, identity and application-owned successful/failed cleanup. All eight package versions/pins advance to 0.2.0rc3; historical results remain unchanged. No commit/push/tag/publication or live measurement is implied.

## 0.2.0rc2 — breaking constructor-adapter replacement (2026-11-29)

Registry.register now declares pre-existing implementation classes and fixed direct dependency signatures. Every selected component has an explicit Registry.adapter constructor. Build.child(name, **kwargs) materialises a preselected child; the old factory and repeated child Signature forms are removed without shims.

Adapter patterns support nominal contract fallbacks, partial constraints and exact implementation specialisations. Class references resolve to canonical registered string IDs (including explicit overrides); unknown/ambiguous types, default-ID collisions and duplicate patterns fail. Specificity is componentwise, with incomparable matching maxima rejected rather than ranked by registration order/count.

Native Optuna selects the complete active structure and resolves all adapters before application constructors run. Adapters bind heterogeneous/parent-derived child inputs through ordinary Python, consume each declared child once, and return the exact selected class/contract. Argument-binding errors remain construction-time; constructor failures never retry fallback adapters.

All eight workspace packages advance to 0.2.0rc2. Progressive examples, cookbook code/tests, native benchmark and docs are migrated. Earlier rc1/0.1 evidence remains historical and unchanged. No commit, push, tag, publication, live experiment or shared dependency upgrade is part of this task.

## 0.2.0rc1 — breaking explicit-construction replacement (2026-11-29)

Start from a root native Signature and explicit Registry builders. Parent builders request typed child strategies and inject them using ordinary Python constructors. Applications use native Optuna objectives/studies and DSPy Evaluate directly. DecisionSampler retains only native Choice probability evidence, weighted categorical draws and a small JSON context callback over native trial/history data.

Removed the entire 0.1 discovery/replacement and compatibility API: StructuralOptimizer, ComponentRegistry/ComponentSpec, ModuleChoice, fixed policies, global/decorator registries, configure/constructor scopes, legacy/static inference, middleware/scoring/budget/session frameworks and compatibility schemas. There are no deprecated aliases or shims. Rebuild applications around explicit builders; old studies and measured artifacts are not automatically migrated.

Replay uses unchanged builders and native FixedTrial; retain/save evaluated winners when state matters. Constructors/resources remain application-owned. Trial/time limits use native Optuna semantics, without the old strict metric reservation framework. TypedModule remains a native DSPy base dependency.

All workspace libraries advance together to 0.2.0rc1. Historical benchmark/cookbook reports remain evidence for 0.1 and are not new measurements. This release has not been tagged, published, committed or pushed by the replacement task.
