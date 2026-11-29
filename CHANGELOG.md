# Changelog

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
