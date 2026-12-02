The user requires study artifacts to be explicitly enabled callbacks at experiment construction. Implement only in study-callbacks, preserving experiment10 and its frozen180 sources. Add small typed campaign-end lifecycle to existing callbacks; local StudyArtifactsCallback prepares plots, existing MLflow callback uploads reports/artifacts, explicit cookbook entrypoint callback tuple. Remove direct terminal plotting/logging helpers and hidden defaults. No compatibility shims/new framework. Complete unchanged offline G14 and independent review, then commit/push code/config/docs/tests only under the user's conditional authorization once callbacks are implemented. Never commit generated outputs/evidence/live settings or alter existing studies/services.

The authorized30-seed study is now RUNNING: build/thirty-seed-study/run_local.py, launcherPID59828, experiment10/study b79e9bd3912c4fa89cc571b6897574e8. All180 Python sources including untracked source files and controller are frozen; do not edit while active. Read-only checks and governing-doc/report updates remain allowed. Preserve all prior experiments.

The user explicitly authorized a new30-seed local study using the tested study-artifacts code. Use disjoint sampler seeds100..129,39 attempts per Random/TPE/Decision, same frozen200/400 rows with100 calibration reserved, installed local Qwen/Tev32k, task cache on/decision off, decision traces only. One grouped study parent owns3690 child records and automatic plots. Previous experiment9 is complete and has no worker; preserve experiments6/7/8/9. This supersedes the implementation-only live hold solely for this campaign. No downloads, cloud calls, service/dependency changes, credentials, commit or push. Freeze current Python sources at launch.

The automatic study-artifacts amendment supersedes the earlier flat MLflow-run policy for FUTURE runs. Implement only in study-artifacts, preserving the live compact-study176-file freeze and all existing experiments. One campaign-level native MLflow study run owns all trial/assessment/optimization records as direct children; seed remains a parameter, with no seed-level nesting. Always generate aggregate and individual-seed best-score plots from recorded attempts at terminal completion (honest partial/failed cases), save locally, and log plots/reports on the study parent when MLflow is enabled. Keep native DSPy tracing unchanged. No old flat-mode option/aliases or new tracking framework. Reuse already pinned Matplotlib as an explicit cookbook dependency, without upgrades/downloads. No live calls, existing-record reparenting, service changes, commit or push. Complete unchanged G14/docs/artifact gates and independent review.

The compact study is now RUNNING from build/compact-study/run_local.py (launcherPID43708), MLflowexperiment9;176 Python files including the controller are frozen. Keep them unchanged until completion; read-only checks and governing-doc/report updates remain permitted. Experiment8 is already complete, with plots on its native study-summary run; preserve all prior records.

The user explicitly authorized the compact-context local experiment and asked to stop the previous study. Read-only verification found experiment8 already complete (15 runs/585 trials) with no worker remaining; preserve it. Run a new separate compact-context experiment with the same seeds37/47/57/67/77,39 attempts per sampler, frozen200/400 rows, reserved100 calibration, no target, installed Qwen/Tev32k models, shared native task cache on and decision cache off, decision traces and trial scores only. This supersedes the offline-only hold for this stated run. No other model/download/service/dependency/credential/commit/push changes. Freeze Python sources at launch. The user additionally authorized plots of completed experiment8 as a study-level artifact: add one native MLflow study-summary run without editing prior records or rerunning models.

The compact-decision-context amendment is isolated from the running five-seed study. Remove redundant decision evidence: keep working candidate metadata on DecisionCall, native per-choice descriptions once, one referenced source entry per class, and complete architecture/component definitions and all requested scores. Preserve canonical IDs, fixed domains, mappings, seeded draws, caches and native DSPy/MLflow behavior. No live inference, source changes in decision-middleware, experiment mutation, commit or push. Complete unchanged offline gates and independent review.

# Repository instructions for Codex

The user has explicitly authorized the current five-seed local benchmark and
selected decision traces plus trial scores only. Use seeds37/47/57/67/77,
39 native attempts per sampler, frozen200selection/400heldout rows, no target,
reserved100calibration rows, native task cache on/decision cache off and the
existing local MLflow/Ollama services. Native log_traces=true and
log_traces_from_eval=false preserve decision traces and all metric/configuration
records while suppressing article/task tracing; keep the runner callback.
The context-only local tev1-benchmark-32k:0.8b alias reuses the original installed
Tev weights with num_ctx32768; original tag/digest remain intact and no weights
were downloaded or containers restarted. The worker is active from this checkout:
build/five-seed-architecture/run_local.py, launch/source receipts in that folder,
output evidence/local-architecture-five-seeds-20261202, MLflowexperiment8.
Do not edit Python sources while it runs; guards verify tracked source hashes
before actual model requests and at completion. Governing-doc/report updates and
read-only checks are permitted. Preserve all prior experiments and pending work.
No cloud inference, credential reads, further downloads, upgrades, service
changes or commit/push are authorized. This live-run authorization supersedes
earlier holds only for this stated campaign.

The current complete-architecture amendment supersedes component-level sampler
comparison and its repeat policy. Present all39 complete AG News architectures
as the initial flat native categorical domain for every comparison sampler.
Reuse ordinary registered root variants and explicit FixedTrial replay of the
original nested registry; do not introduce an optimizer/enumeration engine.
Supply a typed complete architecture-to-component map and the full explicitly
provided component descriptions/prompts/source catalog in decision evidence.
Default ExcludeEvaluated middleware narrows the actual native Choice question
using all completed trial records, never by renaming/shrinking Optuna's stored
categorical domain. Removal is monotone across stages; no added or reintroduced
choices. Default history includes all completed scores; explicit windows remain
available without changing exclusion. Random/TPE retain native repeat sampling;
only Decision uses exclusion. Native errors/pruned trials remain unscored and
eligible; the sequential runner stops cleanly when every architecture is scored.
Preserve native params separately from exact replay configurations. Keep native
DSPy autologging/cache/evaluation/heldout/reference/session behavior unchanged.
This is a new protocol, not comparable pooled evidence with historical component
search. Preserve pending work and all experiments. No new model run, dataset or
image download, credentials, dependency/service change, commit or push. Complete
unchanged offline G14, docs/package checks and independent review.

The current future-trace amendment is isolated in native-trace-metrics. The
larger benchmark continues from reference-answer-traces with its 170 frozen Python
sources untouched. Use the native MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false setting
visibly in study.py before the first trace for explicitly executed traced runs.
Keep native DSPy autologging, SDK/backend/services and all experiments unchanged.
The user explicitly declined backfill: do not add or change existing assessments.
No model rerun, live restart, upgrade or commit/push. Validate fast native trace
feedback in a fresh offline process and complete the unchanged quality gates.

The user explicitly resumed the larger local study and requires cache setup to
be visible in the cookbook script, not intrinsic to dspy-structure. study.py owns
the ordinary native configure_cache call and explicit JSON/cache-directory CLI
inputs. Generic execute/core never configure or reset caches. Inspect mode must
create no cache or load data, and ambient environment/JSON run flags cannot
authorize inference without the script's --run. After offline verification and
review, run the frozen200selection/400heldout,39attempt,three-seed local comparison
with installed Qwen/Tev and existing MLflow. Keep the100calibration rows reserved,
perform no hidden extra evaluations, and preserve prior stopped experiments.
This supersedes the earlier hold only for that requested study. No cloud calls,
downloads, credentials, dependency/service changes or commit/push are authorized.
The larger study is now running from this worktree with170frozen Python source
hashes. Do not edit those files while it runs; isolate any new code amendment in
another worktree. Read-only checks and report/governing-doc updates are fine.

The native-cache amendment removes comparison-specific cache prohibitions and
overrides. Pass task.cache and decision.cache unchanged to their native DSPy LMs;
default task cache is on and decision cache off. Preserve the caller's native
global cache object/settings/content across studies. Record actual requested
booleans in typed plans; no custom keys, result cache, module memoization, cache
wrapper or new cache configuration API. Delete the old uncached context outright.
Repeated attempts still count and native evaluation/reference traces still run.
Use isolated memory-only native caches in offline tests, never the user's disk
cache. The explicit study-script integration test may configure a native disk
cache under pytest's temporary directory and must close it afterward. Historical uncached runs retain their original meaning. All live runs
remain held until explicit user instruction to resume. No upgrades/commit/push.

The current reference-answer amendment adds native MLflow expected_answer
annotations to article root traces through a small DSPy evaluation callback.
Register it after native autologging only when tracing is enabled. Keep gold
labels out of all task/decision inputs; skip intermediate reasoning and selector
traces. Evaluation callback state expires at evaluation completion/errors.
Backfill only exact verified dataset matches through native log_expectation,
preserve existing annotations and all trace payloads/run outcomes, and prove
idempotency. No model reruns, benchmark interruption or service changes. The
original checkout is frozen by the live benchmark's source-hash check; implement
future-run changes only in this isolated worktree. Preserve prior uncommitted
code/config/docs, existing dependency pins and all experiments. No commit/push.

The current optional-target/flat-MLflow amendment supersedes mandatory target
stopping and parent/child logging for the sampler comparison. Omit target_percent
to run the native attempted-trial budget; optional predeclared targets still stop
early. Default39 attempts may repeat configurations; there is no deduplication or
exhaustive-coverage guarantee. Targetless reports use null target claims and no
attainment curve. Log flat trial/assessment/optimization records with sampler,
seed and order parameters, plus trial_number for trial records; no parentRunId.
Keep native DSPy autologging, backend/SDK and existing experiments unchanged.
The user authorized a local comparison with installed Ollama models and local
MLflow, then replaced the55% protocol with39 native trials per sampler/seed for
the prepared three seeds. Preserve the interrupted old protocol separately.
No cloud calls, credentials, new downloads, upgrades or new commit/push are
authorized. Other historical amendment restrictions below retain their scopes.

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
