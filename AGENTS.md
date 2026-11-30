# Repository instructions for Codex

The 2026-11-30 local MLflow UI amendment is explicitly authorized by the user:
apply upstream fix27909 to the local Docker UI, preserving the MLflow3.18.0
backend, SDK, native DSPy autologging and existing experiments. Build only the
release frontend with the exact upstream fix files, retain a SQLite-safe backup,
verify backend/package and experiment/artifact preservation, and check existing
traces in the browser. No new logging layer, model calls, dependency upgrades,
benchmark campaign or commit/push is authorized by this UI-only request.

The native-decision correction requires DecisionSampler to accept only a DSPy
BaseLM whose supports_decision_requests capability is exactly True. Ordinary
chat models and chat-elicited probability numbers are not supported sampler
inputs. Reuse DSPy's native System One translation; do not add a chat fallback,
token-scoring adapter, or alter upstream DSPy. Cookbook task and decision client
settings/builders are separate. Preserve historical generative-selector evidence
and label it honestly; it establishes no native decision-model performance.
All validation remains offline, with no new commit/push authorization.

The current runner-callback amendment replaces the sampler-comparison timing
protocol outright. Primary results are attempted native trials to first target,
best score by trial, selected configuration and separate heldout assessment.
Failed/pruned attempts consume the trial budget. Delete custom clocks, latency/
usage counters, timing settings/reports and compatibility aliases; native traces
provide durations. Keep AG News's fixed 39-configuration portfolio task-owned,
identical Random/TPE/native-decision choices and initialization, and predeclared
target accuracy. Six typed runner lifecycle hooks support one MLflow logging
callback; normal SDK setup/autologging stays in the existing runner, without a
new optimizer/tracking framework. Preserve tracing callbacks during evaluation.
MLflow server startup is an opt-in Compose profile, with persistent local storage.
The user authorized MLflow support and its required dependency resolution:
MLflow3.18.0 is the cookbook logging extra, cachetools7.3.5 is the unconditional
locked compatible version, and native DSPy/Optuna/NumPy pins remain unchanged.
No deprecated Optuna integration callback or alternate old dependency pin is kept.
No new live model/dataset/credential/remote-tracking call, image pull/start,
benchmark campaign or commit/push is authorized for these implementation checks.
Earlier local inspection, Tev pull and small live smoke were separately authorized
and completed; their artifacts stay historical. Prior commit/push at16f802e does
not authorize another commit. All preceding unrelated unstaged work is preserved.

The 2026-11-29 named shared-dependency amendment extends the rc2 adapter API and supersedes rejected ancestor scopes/choice hoisting. The adapter amendment supersedes the 0.2.0rc1 factory API and earlier graph-replacement/constructor-overlay/compatibility requirements. Read ARCHITECTURE.md, SPEC.md, GOAL.md and PLAN.md before implementation. Preserve preceding unstaged work and unrelated changes; never reset to HEAD to start an amendment.

- Select pre-existing module implementation classes with explicit declared direct Signature dependencies and deterministic constructor adapters. Start from a root Signature. Registry.register declares identity/dependencies; Registry.adapter handles construction. Build.child(name, **kwargs) materialises a preselected child, never samples or infers its contract.
- Native Optuna chooses parent/direct children; adapter dispatch is deterministic componentwise specificity, not another search variable. Exact implementation patterns beat contract fallbacks; incomparable matching maxima fail, irrespective of registration order or number of exact slots.
- Class references resolve immediately to canonical registered IDs. Default IDs are implementation module + qualified name. Explicit IDs take precedence; unknown/ambiguous types and duplicate IDs/patterns fail. No automatic enrollment, package scanning, subclass discovery or schema/string contract matching.
- Complete active selection and adapter resolution before invoking any application adapter/constructor. Order: parent, all direct child roots in declaration order, parent dispatch, recursive child selection/dispatch. Keep only bounded ephemeral selected-call records, discarded after construction; no persistent IR or execution engine.
- Adapter variants cannot change declared child slots/contracts. They share the parent's application construction inputs; their child calls can derive entirely different arguments. Use ordinary Python binding, with no argument filtering/routing, overlays, constructor recovery, DI scopes or source inference. Binding child arguments can only fail after parents derive them; do not promise universal preflight.
- Every selected implementation needs an explicit adapter. Constructor exceptions propagate without fallback retry. Validate exact selected return class and exact nominal execution contract. Unknown/repeated child requests and unconsumed selections fail; aliases reuse the constructed instance explicitly. Do not scan arbitrary graphs to prove wiring.
- Freeze component/adapter enrollment on first build. Adapters own fresh equivalent initialization/resources and must not retain Build/trial contexts. Contexts expire on adapter return/errors. Nominal declarations do not prove behavioral equivalence.
- Registry.dependency(Type, id=...) declares a named shared target, not a categorical candidate. Use the same Registry.adapter interface for providers. Build.shared(type_or_id) accepts no constructor kwargs and lazily memoizes validated instances by canonical ID for one build. Same-type named instances remain distinct; type shorthand requires a unique dependency. Components/dependencies share one collision-checked ID namespace, with explicit kind checks and no automatic enrollment.
- Keep shared values/failures/in-progress paths in build-local construction state, never Registry globals/contextvars/ancestor scopes. Repeated failures rethrow without another provider attempt; detect self/mutual cycles. Providers receive their own expiring Build frame, can request other shared dependencies, and cannot consume structural child slots or add hidden trial choices. No root kwargs are injected into providers. Complete structural preselection remains unchanged and nested ownership is never hoisted.
- Validate provider results with ordinary isinstance against the declared class (subclasses allowed). Bind settings explicitly in provider closures/defaults. Resources and configuration are not automatic trial metadata. Application code owns cleanup and persistence limits; no auto-close, runtime resource manager or guarantee that a pool can be serialized is added. Returned modules retain only explicit application references; arbitrary application code can still retain a context against the authoring rule.
- Reuse DSPy Signature, Module/TypedModule, Predict, Evaluate, rich Choice and serialization; Optuna studies/trials/samplers/storage/callbacks/FixedTrial. Keep only Registry/Build/TypedModule/DecisionSampler as top-level public core. No compatibility shims or optimizer facade.
- Semantic sampling uses the same portfolios/parameter identities/initialization and a separately supplied native decision LM. Validate labels/finite nonnegative positive probability mass. Native trial attributes/history own evidence; context callbacks must preserve the action contract. No hidden evaluations, trained policy or portfolio mutation.
- Execution after construction is ordinary native DSPy/Python with no attached registry/trial/sampler. FixedTrial replays unchanged selections/adapters/arguments without metrics/decision LM, not evaluation-mutated state. Retain/save actual winners with trusted native DSPy serialization; TypedModule retains its base dependency.
- Keep cookbook package-local ownership, Pydantic Settings/CliApp, independent compatible task/decision endpoints, typed reports/logging and understandable native lifecycle. Basic examples are progressive lessons. Preserve historical artifacts/outcomes and label original API versions honestly.
- No live/paid calls, credentials/real dotenv reads, dataset downloads, shared dependency upgrades, untrusted generated code, source synthesis/mutation, runtime routing, nested optimization or Flex/GEPA integration for this amendment. Existing pinned third-party dependency reuse for installed-wheel checks is permitted; do not call it fresh dependency bootstrapping.
- The existing eight packages retain version 0.2.0rc3. The additive sampler-comparison workspace distribution uses that same prerelease. MLflow is the explicitly requested optional logging dependency; the shared compatibility pin is changed directly, without a backward-compatibility variant. No gratuitous version churn is needed. Commit/push/tag/publication permissions are task-specific, as clarified above.
- Match pinned DSPy 3.5.0 Google style and exact applicable Ruff/format/pre-commit settings. G14 remains mandatory: full offline tests on Python 3.12/3.13, >=90% statement and >=85% branch coverage overall, >=85% statement each substantive module, branch measurement/separate thresholds and no relaxed exclusions or metric gaming. Run matching local/CI docs/doctests/package discovery/artifact checks and retain concise evidence.
- Use PLAN ownership boundaries for parallel agents, integrate all contributions, and complete an independent final review before handoff. Record actual results/deviations/limits in IMPLEMENTATION_STATUS.md.
