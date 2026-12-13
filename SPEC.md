## Conditional objective reporting

The existing cookbook MLflowCallback optionally accepts an explicit
ConditionalObjective(aggregate=mean_score,scale=1). Default objective=None leaves
this reporting disabled; HotpotQA's script visibly supplies scale100 for its
fractional answer-F1 values. Use only already-produced native evaluation rows:
ObjectiveObservation contains the raw example, prediction and original score.
Custom deterministic read-only reducers may compute non-mean statistics from
these inputs, but may not infer, mutate predictions or replace optimizer scores.
This is an authoring contract: the frozen observation record does not deep-freeze
the original examples/predictions or enforce isolation from arbitrary reducers.

ObjectiveSummary records value, conditional_value, examples and
successful_examples. Conditional means no handled task exception, excluding only
typed FailedPrediction rows. Ordinary wrong answers and invalid citations remain;
this is not accuracy conditional on correctness. The same reducer applies to all
rows (including explicit failure penalties) and to the successful subset. Explicit
positive finite scaling preserves the reducer's units; negative metric values are
valid. Empty all-row/conditional cohorts produce None, never fabricated zeros.

Trial/heldout MLflow metrics are objective, conditional_objective,
objective_examples and conditional_objective_examples; omit undefined score
metrics but retain support. Optimization best_* summarizes the actual selected
winner and heldout_* its existing assessment, not a different conditional winner.
StudyReport.objective_reporting and MLflow objective_aggregate/objective_scale
identify the reducer. Reports retain numeric summaries, not raw observations.
Do not invent pooled study objectives by averaging non-mean trial summaries.

Optuna receives the unchanged ordinary answer-F1 objective, including configured
failure penalties. Conditional reporting cannot change choices, failure behavior,
traces, model requests or cache. Active experiment22 and all215 original sources
remain frozen in their original checkout. This amendment has no live rollout.

## Explicit task failure scoring

Generic cookbook evaluate/execute accept error_policy=None (strict). Explicit
ScoreFailure declares a nonempty tuple of Exception classes and a finite score
on the native zero-to-one objective scale. It handles matching exceptions only
inside the actual task call, returning a typed failed prediction. No inference
retry or parsing/repair is introduced. First traced and remaining examples use
the same boundary, one actual call and one metric each. Native Evaluate retains
max_errors=1 for unhandled errors. Recovering one task error must not mask a later
fatal task or metric error. KeyboardInterrupt/SystemExit are never handled.

Reports retain failed examples in the denominator, record index/example ID/type/
message/fractional score and expose failed_examples metrics. Nonzero fallback
affects answer F1 only; answer EM/support/joint remain zero and validity false.
MLflow logs failure details as JSON, numeric counts as metrics and the typed
policy description as experiment condition. Native ERROR audit traces remain
errors with correct expected_answer and assigned metric, never fake successes.
No decision sampling/construction/core-library changes. Historical experiment21
and its source archive remain unchanged; implementation authorizes no relaunch.

## First-task audit acceptance

FirstTaskTrace is an explicitly constructed cookbook callback, not decision
middleware or a core tracing policy. Each trial and heldout evaluation keeps
exactly one complete first-example task trace. All ordered task predictions and
native metric results are produced once per example; cache hits still produce
an audit trace. Native Evaluate remains sequential and fail-fast. The original
program is retained as winner; the evaluation-only first-prediction replay is
discarded after use. Native evaluation autologging stays off: later metrics must
never be attached to a stale retained trace ID. Capture the original root span
after native autologging and annotate only that ID with expected_answer and the
first native metric. References never become program/decision inputs. Callback
state expires on success/error and original model errors survive annotation
cleanup failures. No global flag changes or SDK patches. Current studies are
preserved separately; no fabricated sampler checkpoint continuation.

## Presentation ensemble acceptance

EnsembleDecisionPredictor supports native Choice output fields with nonempty
string labels and requires supports_decision_requests exactly True. A positive
explicit member count is separate from native generation settings. Callable
permutation and aggregation strategies compose independently. Validate complete
unchanged domains for every member/question before inference. Align returned
probabilities by stable ID; reject malformed, nonfinite, negative or zero-mass
distributions. Member/callback/provider failures propagate without partial pools
or fallback. Sync and async paths both execute the configured member count.

RandomPermutations uses independent uniform seeded shuffles with replacement;
BalancedPermutations uses widely spaced cyclic rotations of a seeded random base.
Fixed seeds reproduce plans without modifying the sampler's weighted-draw RNG.
Arithmetic and normalized geometric means preserve repeated identical forecasts.
Geometric pooling computes mean log probabilities in stable log space, preserves
exact zero vetoes and rejects disjoint common support without a hidden epsilon.
The pooled maximum preference is diagnostic confidence, never calibrated program
correctness. Mathematical claims state their independence/additive-position and
complete-balance assumptions; partial balancing supplies no universal guarantee.

DecisionSampler accepts a callable predictor_factory receiving each current
native Signature and returning a fresh Predict without inference. The sampler
binds its explicit LM and applies all existing action guards before middleware
and inference. Factory errors propagate without fallback. Shared middleware
retains the captured concrete predictor type, including through restrictions.
EnsembleDecisionSampler is an interchangeable thin subclass configuring
EnsembleDecisionPredictor through a partial factory; prediction returns pooled
probabilities and the inherited sampler performs one seeded weighted draw. The
former EnsembleDecision middleware helper is deleted without aliases. Native
fixed/enqueued choices and categorical singletons bypass predictor construction
when native Optuna bypasses semantic inference. Outer action guards, native Optuna
domains/defaults, SDK/cache/traces and the active benchmark remain unchanged.
Top-level exports and prerelease version remain unchanged. No compatibility
shims, graph engine, new requests schema or automatic ensemble evaluations.

Synchronous collection reuses public dspy.Ensemble with size=None. Compile the
empty dispatcher at predictor construction and use native Module.deepcopy for
independent per-call bound member lists; apply specialized aggregation afterward.
Do not invoke optimizer compilation during forward: preserve native MLflow
evaluation-scope cleanup, proven with log_evals=True and no caller-owned run.
Keep sequential native async member calls rather than abandoning blocking work
through asyncify. No SDK/adapter/private autologging bypass is introduced.

HotpotQA's explicit typed ensemble configuration selects n, random/balanced
permutation, mean_probability/mean_log_probability aggregation and a separate
permutation_seed. Its decision branch constructs the ensemble sampler inline.
Defaults are8/random/mean_probability/7. Protocolv4/defaultexperimentname isolate
the new sampling condition while preserving identical192architectures/taskprompts.
The authorized replacement campaign retains original splits/models/budgets/cache
policy and records ensemble settings in typed reports; prior results stay separate.

## HotpotQA citation and scalar-text acceptance

For protocol hotpotqa_complete_architecture_v3, all model-facing citations have
explicit title/sentence_index fields and a common maximum of8 references. Render
JSON-quoted original titles and original zero-based indices. Each task predictor,
including CoT's actual extended signature, requests native closed Pydantic output
schemas. Only Citations is a named array alias needed for native maxItems8; all
scalar text uses plain str, with no scalar text aliases/minLength/maxLength.
Concision remains prompt guidance, and native task output budget stays1024tokens.
Verify actual wire schemas across native providers and known/unknown structured
capability paths; exercise numeric-like answer/reasoning/facts/subquestion/title
strings. Root outputs remain official pairs with exact values, no source repair,
dropping, fuzzy mapping or gold lookup. Unknown references remain false positives.
Keep native fail-fast evaluation,192IDs/maps/sampler policies/middleware, existing
services/models/SDK/pins and all historical records. No custom parser/coercions,
relaxed retry or increased budget. Complete unchanged G14/docs/artifact gates and
independent review before a bounded retry in a fresh experiment, without pooling.

## Isolated HotpotQA acceptance

192 fixed complete architecture IDs map to exact native nested FixedTrial replay
through explicit adapters. All candidates accept question/context and return an
answer plus supporting sentence references. Gold answers/supporting facts are
metric-only, absent from task/decision inputs. Explicit local JSON data uses
seeded stratified disjoint selection/held-out partitions shared across samplers,
with exact IDs and content hashes. Official answer F1 is the objective; answer EM,
support and joint scores accompany held-out assessment. Default inspection has
no dataset/cache/model/MLflow side effects. The script visibly owns native cache
setup and explicitly enables artifact/logging callbacks. Pilot execution uses
installed local task/native-decision models and a separate MLflow experiment,
preserving the original frozen185 source files and all existing studies. Cover
all new substantive modules with unchanged G14 floors and native offline tests.

## Seed-dependent data acceptance

Different seed blocks deterministically vary evaluation membership; all policies in one block receive identical data, and samplers retain their original seed. Task generation seed stays independent. Record per-block effective data seed and per-seed data identities in schema5, with no old singleton data decoder. Optional explicit cached data-file input re-splits eligible non-calibration rows per seed, disjoint within block; inspection reads no file/data/cache. Test reproduction, variations, pairing, reserved-row exclusion and offline native logging.

## Explicit campaign callback acceptance

Remove direct terminal artifact helper logic. Explicit callback tuples at cookbook entrypoints enable local study plots; native MLflow logging remains its callback. Extend the existing small callback interface with typed campaign context/end hook, reverse end order, detached result snapshots, once-only terminal stages, all end hooks attempted on failure, original exception preserved. A caller can omit artifact callback. Inspect remains pure. Preserve native parent grouping/traces and frozen live sources.

## Study grouping and automatic plot acceptance

Replace flat-run logging with one parent study per campaign and direct child optimization/trial/assessment runs. Preserve caller-owned scopes and all native trace associations, close owned scopes on failures, and retain failure reports. Plot recorded one-based attempted-trial incumbents once at terminal reporting; failures/pruning count, absent/early-stopped trials are not fabricated, aggregate support counts remain explicit, and zero-score runs remain honest. Dynamic seeds/budgets/data sizes, PNG/SVG plus underlying CSV, no hardcoded live outcomes. The explicitly enabled artifact callback writes local plots without requiring MLflow. Parent artifacts own campaign reports and plots. Inspection performs no plotting/client/data/cache work. No compatibility flag or historical mutation.

## Compact decision context acceptance

DecisionCall owns active candidates separately from typed model evidence. Enforce the same ordered-subset/nominal guards before native inference. Never send copied candidate descriptions in evidence as well as criteria. Complete-architecture context reuses the shared catalog; generic component criteria retain authored descriptions and declared child contracts. Source records are stored once and explicitly referenced by implementation IDs, with availability/truncation retained. Preserve identities, reconstruction, all requested history and optional source limits. Validate actual native payload deduplication offline, unchanged sampling/guards and full G14. No running-study mutation or compatibility shim.

# DSPy structure 0.2.0rc3 technical specification

## Complete architecture choices and default exclusion

The comparison's39 candidates are now complete architectures, with stable
descriptive IDs mapped to exact nested FixedTrial selections. Register ordinary
root-class variants and replay the explicit original component registry; do not
generate classes/source or add a new execution/optimization engine. All policies
use the same complete native categorical domain. ArchitectureContext supplies
the full ID-to-component map. ImplementationContext includes all explicitly
supplied definitions; ImplementationCode includes the supplied registry's whole
registered class catalog, with nominal contract IDs and bounded cached source.

Default middleware is ExcludeEvaluated, ContractContext, ObjectiveContext and
TrialHistory. ExcludeEvaluated removes candidates whose current parameter ID has
a completed native score, using all completed records. Its unit is the registered
choice: complete-program exclusion requires complete-architecture candidates.
Failed/pruned records remain eligible. This is sequential exclusion, not a
concurrent reservation or an override of native fixed/enqueued suggestions.
DecisionCall.restrict_choices returns a fresh prepared predictor/evidence with
an ordered subset. Reject duplicates, additions, reordering and reintroduction
at every stage. Keep Optuna's stored distribution fixed. No remaining choices
raises ChoicesExhaustedError before inference/construction; one remaining choice is
forced without an LM call. The comparison stops after its last architecture is
scored, without an extra failed/pruned exhaustion trial.

History defaults to all completed scores (recent=None). Explicit zero/window
ablations remain possible and do not affect exclusion. Removed architectures
remain described in the full catalog and history. Random/TPE remain native repeat
sampling; report decision-only exclusion and the new flat prior explicitly.
Native params, exact replay configuration, best configuration and catalog
exhaustion are typed report fields. No historical runs/assessments are rewritten,
no live model/service calls are authorized, and all unchanged G14 gates apply.

The named shared-dependency amendment extends rc2 constructor adapters. Factory registration and request-time structural selection remain removed. There are no compatibility overloads/shims. Top-level exports remain Registry, Build, TypedModule and DecisionSampler.

## Identity and declarations

Registry.register(signature, implementation, *, id=None, children=None, description="") accepts a pre-existing concrete TypedModule class declaring the exact signature, or a native Predict class whose returned instances are checked. Plain untyped modules, factories/instances, invalid/unresolved/conflicting generics and wrong nominal declarations fail. Descriptions are public semantic evidence.

Default ID is implementation.__module__ + "." + implementation.__qualname__. Explicit nonempty unique IDs take precedence. Multiple explicit registrations of a class are allowed as variants; references to that class are then ambiguous and require a string ID. Default-ID collisions never overwrite entries. IDs identify implementations, not execution contracts: signatures still match exact class identity.

children is a fixed ordered mapping of nonempty direct dependency names to native Signature classes. Containers are captured into read-only records. Adapters cannot add/replace slots/contracts. Fixed internal helpers can be ordinary Python; no attribute/subclass/package/source scanner exists.

## Constructor adapter dispatch

Registry.adapter(implementation_reference, *, children=None) decorates an explicit function(Build, **application_inputs) and returns it unchanged. Parent references are registered implementation types or canonical string IDs. Unknown references fail. Class references resolve immediately to the unique actual registered ID, including explicit IDs; later registrations do not retarget them. Finish component registration before declaring adapters when type references are wanted.

A child pattern may be partial. An omitted slot or its exact declared Signature class is a contract fallback. A registered implementation class or string ID is an exact candidate constraint, checked against that slot's nominal signature. Signature types and implementation types have distinct meanings. Unknown slots, wrong contracts, unknown/ambiguous types/IDs, noncallables and duplicate normalised patterns fail explicitly.

For matching patterns, A dominates B only when A is at least as specific at every direct slot and strictly more specific at one. Exact candidate constraints beat contract wildcards. A unique maximal matching pattern is required; incomparable maxima fail even if one has more exact slots or was enrolled earlier. No matching adapter is an error. Every selected leaf/parent needs an explicit adapter; dispatch never invokes an implicit constructor, mutates a portfolio or adds an optimization variable.

Adapters for one implementation share its external application construction inputs. Their derived child calls can supply completely different arguments. This is an authoring contract enforced by normal Python calls for the selected adapter, not universal signature introspection. No keyword filtering, argument recovery, DI scopes, constructor overlays or automatic parameter search occurs. Constructor exceptions propagate without trying a less-specific adapter.

## Selection and materialisation order

Registry.build(root_signature, native_trial, **root_inputs) freezes both component and adapter enrollment, then uses native suggest_categorical. Trial is native Trial or FixedTrial. The root parameter is root. A selected branch appends ::escaped-ID; declared children append .a:escaped-name. Escaping includes dots and separators. IDs/domains/initialization are identical across samplers.

For each selected implementation: choose all direct child implementation roots in declaration order, resolve the parent adapter using those IDs, then recurse through the children in declaration order. Complete the entire active selected tree and all adapter resolution before invoking any application adapter/registered module constructor. Missing/ambiguous dispatch or selection bounds therefore fail without application-constructor side effects. Failed selection attempts can retain partial native params; they are not complete scored programs.

Only bounded ephemeral private selected-call records defer construction. No persistent/public IR, execution engine or runtime router is introduced. max_depth defaults to 32 (root included), max_choices to 256; both are positive integer limits on preselection.

Materialisation invokes the selected root adapter. Build.child(name, **kwargs) gets its contract/identity from the declared preselected child, then invokes that child's resolved adapter exactly once with explicit inputs. It neither samples nor accepts the old Signature positional argument. Parent values are computed in ordinary Python. Child binding errors can only occur after parent adapters derive those inputs; do not claim all binding errors are found before any construction.

Unknown/repeated child requests fail. Every declared selected child must be successfully materialised before its parent adapter returns; unconsumed choices are errors. A caught child-construction failure does not count as consumption and cannot be retried. Reuse a constructed instance for explicit aliases. Consumption does not prove arbitrary Python wiring or use of returned children; no graph scanner is added. Build contexts expire on return/errors.

An adapter must return an instance whose exact type is the registered implementation (subclass substitution is rejected) and whose exact nominal generic/native Predict contract is correct. Invalid results fail. Adapters own fresh equivalent initial state, resources and side effects; no copying/prototypes or constructor inference is performed.

## Named lazy shared dependencies

Registry.dependency(provided_type, *, id=None) declares a shared construction target, not a categorical candidate. provided_type is an ordinary class, with no DSPy execution-signature requirement. Default ID is type module + qualified name. Components and dependencies share one canonical-ID namespace; duplicates/collisions fail in either enrollment order. Multiple IDs of one provided type represent independent logical instances. Component, dependency and adapter enrollment freeze on first build.

Registry.adapter(type_or_id) enrolls the provider through the existing decorator. Provider child patterns must be omitted or empty; it has no structural slots. String IDs resolve exactly with kind validation. Adapter type references must be unique across component/dependency registrations. Build.shared(type_or_id) resolves dependency declarations only, with unique-type shorthand honoring actual explicit IDs; component child patterns resolve components only. Unknown, ambiguous and wrong-kind references fail without enrollment/imports/scanning. Finish enrollment before resolving adapter type references.

Build.shared accepts only a reference, with no per-request kwargs, parent argument inference, implicit root-argument injection, configuration hashing or first-caller configuration. Provider calls receive only their Build frame. Bind settings explicitly in application closures/defaults; distinct configurations use distinct IDs. Validate results with ordinary isinstance(value, provided_type), allowing subclasses. Missing providers, wrong types and ordinary binding/constructor failures fail on demand. Unused declarations remain unconstructed, even if their providers are missing.

Every Registry.build owns fresh private caches keyed by dependency ID. Repeated requests at arbitrary nested depths/branches return the identical successfully validated instance; different IDs stay separate even for one class. Provider failures are cached and rethrown without another attempt in that build. Track in-progress IDs to detect self/mutual cycles with a useful path. Cycle keys remain failed even when provider code catches an inner cycle error and returns a value. Separate trials, replay, nested builds and independent concurrent builds never share cache/failure/in-progress state; application provider closures can still share their own state explicitly.

Provider frames can request other shared dependencies, but cannot consume any structural child slot. Both provider and module frames expire on adapter return/error. Providers add no suggest calls, params, probability labels, automatic context or metadata. Complete active structural selection/dispatch precedes construction, including all provider calls. No choice ownership is moved from nested modules to resource owners. There is no ancestor provisioning/shadowing, scope hierarchy, global/contextvar cache, provider override system or runtime router.

The package attaches no live cache/context/registry to returned programs; modules hold explicit application-injected references. This does not prove arbitrary trusted application code cannot retain a Build against its authoring rule. Resource cleanup remains application-managed: construction neither closes resources nor adds a mandatory runtime wrapper. An application-owned ExitStack can cover successful/failed builds. Fresh caches do not make real connections/pools serializable; native whole-program/state-only persistence retains normal resource/topology limits.

## Native search, semantic evidence and deployment

Applications write understandable native study.optimize objectives and dspy.Evaluate calls. Optuna owns samplers, storage, trials, history, callbacks, failures/pruning and trial/time limits. The core has no StructuralOptimizer, evaluator/accounting wrapper or custom loop. Baselines are explicit native queued/selected parameter configurations.

The existing DecisionSampler remains a native RandomSampler subclass. It requires an explicitly supplied separate native BaseLM whose supports_decision_requests capability is exactly True. Reject ordinary chat LMs, missing/false capabilities and merely truthy declarations at construction, before any provider request. Native DSPy translates rich Choice into the decision model's typed request/response; the sampler installs no chat adapter and offers no generative fallback or token-probability mapping. A custom decision-model adapter must itself implement DSPy's native decision interface; a capability declaration alone is not proof of its behavior. Registry writes JSON contract/candidate/declared-child metadata under Trial.user_attrs["construction"] before every choice. Evidence contains actual signature name/instructions/fields, canonical candidate IDs/descriptions and available prior selections/trial number. Context holds completed native trial records; TrialHistory defaults to all completed scores; explicit recent windows may retain an older best. Observation inclusion is explicit and automatic per-example trace retrieval is absent. Construction payloads/resources are excluded.

The typed decision-call middleware amendment replaces context= and history= in DecisionSampler outright. middleware=None creates fresh ExcludeEvaluated, ContractContext, ObjectiveContext and TrialHistory defaults; an explicit ordered sequence replaces defaults. TrialHistory(recent=0) or an empty sequence provides an explicit history ablation. Each non-singleton choice creates a fresh Predict with one structured DecisionEvidence input and a rich Choice selection output. DecisionContext exposes detached native completed trials and canonical metadata without live Optuna/build resources. After each stage validate evidence, canonical execution facts, parameter/trial/selections/direction, monotone eligible-ID subsets/direct contracts, original LM and structured input type and the absence of generation/reweighting changes. Native Predict remains responsible for descriptions, criteria overrides, demonstrations and request conversion. No DecisionAdapter specialization or LM transport is added.

ContractContext publishes candidate descriptions as actual choice criteria. ObjectiveContext uses native study direction and explicit optional application metric semantics. TrialHistory includes all completed trials by default, or an explicit recent window and older best, without observation content; TrialObservations explicitly selects observation keys from included records. TaskContext, ContractExamples and ImplementationContext copy explicit JSON, with execution-contract examples distinct from Predict selection demonstrations. ImplementationCode reads the complete class catalog of an explicitly supplied registry, caches static source by class, bounds excerpts and reports missing/truncated source without executing constructors. SummarizeEvidence requires an explicit caller-owned generative LM and supported sections, retains original evidence and records its summary in additional; constructing stages performs no model calls. Core performs no extra evaluation, automatic source discovery, dataset or log retrieval. Supplied examples and observations must be selection-only; the generic core cannot establish dataset provenance for arbitrary trusted callers.

Nonfinite/invalid evidence and oversized final prepared calls fail before inference (default 65536 JSON characters, including instructions, criteria and demonstrations). Rich DSPy Choice probabilities must match exact labels with numeric finite nonnegative positive mass; normalize then draw with NumPy. Invalid evidence fails, without fallback sampling. Original native categorical singletons bypass the sampler by Optuna design; a final middleware-restricted singleton bypasses only the LM. Unrelated native parameters use RandomSampler fallback. Task LM/adapter contexts remain independent; deterministic seeds do not guarantee stable live model evidence.

decision_calls and per-trial decisions diagnostics are application-visible; native objectives can pop/store the latter in native attributes. No live registry/trial/sampler or selected-call record is attached by the package to returned programs; adapters must not retain Build objects. Native execution after materialisation is ordinary DSPy/Python.

FixedTrial reproduces selections with unchanged registry/adapters/inputs, without decision/metric calls. Native behavior ignores unused extra params; active missing/invalid selections fail. Replay reconstructs initialization, not evaluation-mutated state. Deliberately retain/save actual winners using native trusted cloudpickle/import conventions; TypedModule retains its base dependency. State-only JSON normally requires rebuilding topology. Native time limits do not cancel running work; report metric/task/selector costs honestly. No core hard metric reservation framework is restored.

## Scope, migration and quality

Removed: callable factory registration, Build.child(name, Signature, ...), and request-time discovery of structural child choices. The earlier 0.1 optimizer/discovery/replacement/configuration/scope/middleware/scoring/legacy APIs remain deleted. No automatic scanner, generated candidates/source mutation, model training, nested optimization, runtime routing or Flex/GEPA integration.

All eight libraries advance to 0.2.0rc3. All active guides/examples/benchmarks/recipe-local code/tests use class/dependency declarations and explicit adapters. The lazy-dependency lesson adds deterministic named pools, nested choices and explicit lifetime ownership. Existing cookbook portfolios need no resource injection; their ownership, Pydantic Settings/CliApp, independent compatible endpoints, typed reports/logging and application lifecycle remain. Historical evidence remains unchanged and labeled by its original API.

Offline tests use trusted deterministic modules, synthetic data/DummyLM and real native provider-boundary mocks. No live/paid calls, real credentials/dotenv reads, dataset downloads or shared dependency upgrades. Existing unchanged pinned dependencies may be reused read-only for installed-wheel checks; that is distinct from fresh third-party bootstrap.

Retain pinned DSPy Ruff/format/pre-commit conventions and configured typing. G14 is unchanged: >=90% statement and >=85% branch coverage overall; >=85% statement per substantive module, branch measurement/separate thresholds, no weakened exclusions or metric gaming. Full Python 3.12/3.13 suites, docs/doctests, cookbook-local/aggregate discovery, artifact/source/wheel checks and matching CI/local commands are required. Integrate and independently review the final system before declaring completion. No commit/push/tag/publication is authorized.

## Sampler-comparison runner and logging callbacks

For future traced runs, the existing MLflow callback also receives native DSPy
callbacks after autologging. Assign native hierarchical session IDs, unique to
each optimization run, with separate trial/decisions and trial/selection groups
and one final heldout group. Annotate root traces only; nested task components
cannot overwrite the enclosing trace's identity. Detect evaluation roots using
the current native Evaluate program/call identity, and selector roots using the
typed evidence and native decision predictor. Record filterable trace_kind,
dataset_split where applicable, sampler/seed/order/trial and selector parameter
identity without adding those fields to model inputs. Clear grouping state on
evaluation/stage/run completion including errors, preserve caller tracing
context, and leave disabled tracing unchanged. Retain the study/child layout, native
autologging, all trace payloads/scores/reference annotations and prior results;
no wrapper spans, SDK/backend/UI changes or historical backfill.

For explicitly executed study.py runs with enabled MLflow tracing, set native
MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false before the first trace/exporter. Native
autologging attaches article scores after prediction returns; the trace must
already exist. Inspection, disabled MLflow and disabled tracing do not set it.
Do not add metric callbacks, patch exporter internals or claim this reconfigures
an existing exporter. Fresh-process script execution is the supported startup
workflow; custom Python runners set the native flag before their first trace.
Keep existing assessments/results unchanged; the user declined backfill.

The cookbook study.py is an explicit application entrypoint, with typed
settings_file/cache_dir/run inputs and normal native configure_cache visible in
main. Load selected JSON into ComparisonSettings and revalidate execution after
overriding its run flag from the script's --run. Script settings must not accept
ambient environment/dotenv authorization. Inspection performs no cache or data
setup. Execution configures native disk+memory caching once for all studies,
then calls the unchanged execute application function. No cache setup belongs
in the core or generic execute. Preserve the existing optional data_loader hook
for exact frozen cohorts rather than adding a second dataset/optimizer API.

Native LM cache flags pass through independently. Comparison defaults use
task.cache=True, decision.cache=False; explicit booleans are accepted for both.
Plan conditions store those booleans, without a fixed-False schema or misleading
uncached notes. Delete the uncached context, prohibition and client flag rewrites.
The runner never configures/resets/replaces the caller's native global cache.
Native Evaluate/metrics still execute for every trial and actual-winner assessment,
including on LM cache hits; repeated trials retain normal budget accounting and
new article reference annotations. No custom request keys, whole-fitness cache,
module-output cache or wrapper API is introduced. Cache storage/lifetime/key
semantics remain DSPy-owned. Use common policies across compared samplers and do
not treat shared warm-cache wall times as independent sampler speed evidence.

When MLflow tracing is enabled, append a native DSPy evaluation callback after
native autologging. It records the reference answer from the evaluated example
as MLflow expected_answer on the article root trace only. Labels never enter
model inputs or selector evidence; annotations do not create spans or change
scores. Keep exact input/program association and clear evaluation state on
completion/errors. Native DSPy callback failures produce native warnings.
Disabled logging/tracing remains annotation-free and inspection has no clients.
Backfill existing article traces only from exact verified frozen row matches,
without overwriting prior annotations, model calls or changing original spans,
inputs/outputs/run results. Verify repeat application adds no duplicates.

AG News owns a fixed39-configuration portfolio, unchanged across Random,
multivariate/grouped TPE and DecisionSampler. Trials-to-target counts the first
qualifying COMPLETE native trial number plus one, including preceding failed and
pruned attempts. A supplied target stops search at its first hit or the native
trial budget. Without a target, native attempts continue until the budget, an error, or complete
decision-catalog coverage. Random/TPE may repeat; decision middleware excludes
completed architecture IDs. Failed/pruned attempts remain unscored and retryable.
Nonhits remain null; all observed runs remain in attainment denominators.
Best-score-by-trial and separately assessed actual-winner heldout quality are
reported with explicit denominators. Any target and task settings are fixed before
comparison. No optimum enqueue, baseline deduplication or test-driven reselection is added.

Remove wall_seconds, clock arguments, setup/deadline/overrun metrics, LMTracker,
TimedDecisionSampler, Usage and all custom timing/cost/latency accumulation from
this application. No deprecated names, aliases, conversion or schema fallback
are accepted. Native endpoint request timeouts remain transport settings. Native
tracing owns execution durations; it is not duplicated in the runner reports.

RunnerCallback exposes on_run_start, on_trial_start, on_trial_end,
on_assessment_start, on_assessment_end and on_run_end. RunContext identifies the
policy/seed/order with a detached, credential-free public conditions snapshot.
Trial starts precede structural selection; trial ends follow native storage and
include failure/pruning. Result snapshots cannot mutate stored reports. End hooks
unwind in reverse order. Callback errors propagate after a failed checkpoint;
provider-shaped callback exceptions are not recoverable model outages. All
terminal hooks get cleanup opportunities without masking a prior primary error.
No generic event bus, new loop, runtime engine or core API export is introduced.

Optional MLflow setup is in the existing runner. Native DSPy autologging supplies
actual model/module traces, including native decision calls and evaluations.
The evaluation error helper preserves existing DSPy callbacks. One logging
callback owns optimization, trial and assessment MLflow records as direct study
children, records exact
choices as JSON plus typed artifacts, and logs objective/winner/heldout scores
and trial-count summaries. Additional callbacks can log into the active scope.
Sampler/seed/order are parameters on each child, trial_number on trials. Each
child has the same study parentRunId; the study itself has none, including when
a caller-owned run is active. Native scopes remain available through public
creation and activation by existing ID. Cookbook entrypoints explicitly enable StudyArtifactsCallback, which saves plots
and curve CSVs locally and uploads only those generated files when tracking is
enabled. MLflowCallback separately uploads reports and metrics on the parent.
Without a target, RunReport target_percent/reached_target/trials_to_target and
TrialTrace.target_qualifying are null. PolicySummary retains quality/counts but
its target_percent/n_hits/attainment_percent/target median are null. No targetless
attainment rows are emitted. A policy summary cannot mix different target settings.
Plan and campaign use schema4; no conversion/compatibility layer is provided.
Caller-owned tracking URI, DSPy callbacks/usage settings and autolog configuration
are restored. No deprecated external Optuna callback is installed. A Compose
profile supplies an optional persistent local server; it is never automatically
started or pulled by the runner. The Python logging extra uses MLflow3.18.0 and
the shared cachetools7.3.5 compatibility pin directly. All package versions remain
0.2.0rc3, and native DSPy/Optuna/NumPy pins stay fixed.

Default inspection remains free of tracking clients, data/provider access,
credentials and optional-SDK imports. Validate both configured MLflow local-store
behavior and disabled logging through offline native-provider mocks, plus full
G14 checks on both supported interpreters, docs/Compose/artifacts and independent
review. Previous timing/live-smoke receipts stay historical and unchanged. This
amendment authorizes no new live benchmark, dataset/model/image request,
credentials, remote tracking, commit, push, tag or publication.
