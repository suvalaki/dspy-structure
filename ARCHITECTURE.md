## Explicit native decision ensembles

The ensemble submodule supplies an opt-in Predict specialization and a thin
EnsembleDecisionSampler subclass of DecisionSampler. The base sampler accepts an
explicit predictor_factory(Signature)->nativePredict, binds its decision LM and
validates the action contract. Shared middleware prepares context while retaining
the factory-selected predictor type; it no longer selects the ensemble mechanism.
The convenience subclass configures the ensemble predictor through that factory
and inherits the same sampling loop. No ensemble middleware helper remains.
The predictor preflights all presentation permutations and delegates synchronous
dispatch/collection to native dspy.Ensemble. An empty native dispatcher is compiled
once at construction and native-deepcopied per call, avoiding mutable shared
member lists and optimizer-compile instrumentation inside evaluation. Native
async calls remain sequential because upstream has no async forward; no worker
thread/HTTP cancellation guarantees are invented. It calls detached ordinary
native DSPy Predict members sequentially, aligns their
probabilities by stable choice ID and returns native Choice outputs. A separate
aggregation strategy pools probabilities; the Optuna sampler still performs one
seeded draw. The canonical outer predictor/action domain stays unchanged. Only
native member criteria and matching typed evidence catalog order vary; inputs,
descriptions, history and all catalog contents retain their meanings. Arbitrary
application JSON is not rewritten. Native DSPy owns requests/cache/traces; no
adapter/provider/transport specialization or custom logging layer is introduced.
No implicit ensemble is added to the sampler or the running experiments.

The HotpotQA v4 application explicitly constructs EnsembleDecisionSampler from
typed ensemble settings (eight random presentations, mean probabilities, separate
permutation seed7 by default). The192architectures, task prompts, native evaluation
and paired seed-dependent data are unchanged. Its fresh experiment is a separate
condition from preserved v3 single-call records. The user authorized a replacement
35seed campaign after verification, reusing the native task cache.

## HotpotQA native scalar text and structured citations

HotpotQA protocol hotpotqa_complete_architecture_v3 keeps the same192 complete
architecture IDs, nested maps and sampler/exclusion policy. Internal task outputs
use named Citation objects and only their array needs a bounded alias (max8).
Scalar answers/reasoning/facts/subquestions are plain str, preserving native DSPy
handling of numeric-looking JSON strings without a custom parser/coercion. No
scalar min/max character constraints remain; concision is prompt guidance, with
the unchanged native1024-token pilot budget. Native response_format preserves
closed object/field schemas, citation count/type/index constraints and exact root
conversion to official pairs. Wrong references are not repaired or dropped.
Evaluate stays fail-fast and retains the original program error for diagnosis.
Preserve prior protocols/experiments12/13/14 and all AG News records separately.

## Isolated HotpotQA cookbook

The independent HotpotQA package owns 192 pre-existing complete architectures,
nested component adapters, explicit JSON data loading, paired seeded partitions,
official answer/support metrics, typed settings/reports and a native Optuna/DSPy
runner. Decision middleware describes the complete catalog and excludes completed
choices; native Random/TPE may repeat. Application-owned callbacks enable native
MLflow grouping and terminal local artifacts explicitly. No new core optimizer,
transport, cache wrapper or execution engine is added. The initial local pilot is
isolated from frozen AG News experiment11 and does not start a 35-seed campaign.

## Seed-dependent evaluation partitions

Each sampler-seed block loads one reproducible pair of selection/heldout partitions, shared by all policies in that block. The actual data seed combines configured base offset and sampler seed modulo2**32. Plan blocks and schema5 per-seed lineage record actual seed/hashes/IDs. The explicit cached-data script can stratify the eligible selection+heldout pool into fresh train/validation roles without using reserved calibration rows.

## Explicit campaign artifact callbacks

Cookbook experiment construction explicitly enables StudyArtifactsCallback. Existing callback lifecycle gains a typed campaign end stage; StudyArtifactsCallback generates plots and uploads only its newly returned files on the study parent; existing MLflowCallback uploads reports and metrics. Reverse end ordering preserves preparation before upload, with detached snapshots, once-only terminal execution and surfaced errors. The runner owns checkpoints and invokes hooks; it does not generate/upload plots directly.

## Automatic campaign plots and native study grouping

A campaign owns one native MLflow study run. Trials, heldout assessments and optimization summaries are direct children of that study; seed/sampler/order stay parameters. Native trace ownership remains with each stage. Recorded trial incumbents produce aggregate and individual-seed plots at terminal reporting, including explicit missing/partial support. Save these with local reports independently of MLflow, then log campaign reports and plots on the study parent. No model calls or post-hoc reparenting.

## Compact decision context amendment

Separate working candidate metadata from model evidence. Native question criteria carry component descriptions and direct-child contracts once; architecture criteria refer to the full shared architecture/component catalog without repeating its definitions. ImplementationCode emits one source record per class and implementation entries reference it. All canonical IDs, exact replay maps, bound prompts and requested score history remain available. Running experiments retain their frozen original representation.

# Declared structural choices and constructor adapters

The sampler comparison now presents complete architectures as categorical
choices:39 ordinary root variants, each replaying a fixed nested configuration
through its task-owned component registry. All policies keep the same full native
Optuna domain. Default decision middleware removes completed IDs only from the
native DSPy Choice request; Random/TPE retain their native repeat policies. The
full architecture/component catalog stays in shared evidence, including retired
choices referenced by score history. Default history retains all completed
scores; explicit prompt windows cannot restore excluded choices. Restriction is
monotone across middleware stages, the final singleton needs no model request,
and the sequential runner stops after complete catalog coverage. This is a new
experimental condition, with a flat prior and decision-only exclusion.

Version 0.2.0rc3 adds named lazy shared dependencies to the rc2 constructor-adapter API, which replaced rc1 factory registration. The package selects pre-existing implementations, not generated source.

A Registry stores explicit implementation classes, their exact native Signature contracts, stable IDs/descriptions and fixed ordered mappings of direct named dependency contracts. Registration executes no constructor. Canonical IDs default to implementation.__module__ + "." + implementation.__qualname__; explicit IDs override that default. Adapter declarations can name classes or IDs. A class reference resolves immediately to its unique actual registered ID, never auto-enrolling anything. Later registrations do not retarget already normalised references; subsequent references to a multiply registered class are ambiguous.

Each selected implementation has an explicit constructor adapter. An adapter pattern constrains only direct dependencies: omitted slots or the exact declared Signature mean a contract fallback; registered implementation types/IDs mean exact selections. Patterns normalise to canonical IDs and contract wildcards. Dominance is componentwise: an exact constraint is more specific than a wildcard only when no other slot is less specific. A unique maximal matching adapter wins. Incomparable maxima and duplicate normalised patterns are explicit errors; count/order never break ties.

Registry.build starts from a root Signature and native Trial/FixedTrial. Native suggest_categorical chooses the root, then all of its direct children in declaration order. The parent adapter is resolved from those identities, then child selections/dispatch recurse in declaration order. All active selections and adapter resolutions complete before any application adapter or registered constructor executes. Bounded ephemeral private selected-call records defer construction; they are not a public/persistent IR and do not execute inference.

Materialisation invokes the resolved root adapter with explicit root inputs. Build.child(name, **kwargs) invokes an already-selected child adapter with parent-derived inputs. It never reselects, samples or infers a dependency. Thus one parent specialisation can call an amount-based child adapter, while another calls a step/limit adapter for the same execution contract. Each leaf adapter binds its heterogeneous class constructor through ordinary Python. Parent adapter variants share the parent's external input interface; child adapter interfaces may differ completely. No automatic forwarding/filtering or recovery exists.

Unknown child names, repeated requests and unconsumed declared children fail. A failed child attempt cannot be retried under another adapter or silently counted as successful consumption. Successful request consumption does not prove a parent actually uses the result; that remains application wiring, without graph inspection. Explicit aliases reuse a built module. Adapter contexts expire on return/errors. Constructor exceptions propagate and never select a fallback.

Selected results must have exactly the registered implementation class, plus the exact nominal TypedModule/native Predict execution contract. This prevents an adapter silently substituting a different strategy while recording the original ID. These are declaration/interface checks, not semantic correctness proofs. Component and adapter enrollment freeze consistently on first build; adapters remain trusted application code responsible for fresh equivalent initialization and external resources.

Registry.dependency declares a class and canonical logical-instance ID, sharing one collision-checked namespace with components. It has no execution signature or categorical domain. The same adapter decorator enrolls its provider, with no structural child pattern. Build.shared resolves an exact dependency ID or unique dependency type and constructs it only on demand. Multiple names of the same class have independent cache entries. Provider results use ordinary isinstance validation, allowing subclasses. Provider settings are explicit closures/defaults, not caller kwargs or inferred parent state.

Every Registry.build creates fresh private construction state shared by its module/provider frames: a value cache, failure cache and in-progress ID path. Providers may request other shared dependencies. Cycles fail with their path; involved keys remain failed even if a provider catches the cycle. Other provider/binding/type/missing-adapter failures are retained and rethrown without retry. No state crosses trials, replay, nested or independent concurrent builds. Providers get their own expiring Build frame and cannot request structural children. This is construction-time sharing, not ancestor provisioning, a runtime service locator or a new search engine. Structural choices remain nested and all structural selection/dispatch still finishes first.

Resources/configuration are not added to native params, semantic labels or trial metadata. Application modules hold only explicitly injected object references; the package attaches no cache/Build/Registry. Application code must own resource lifetime, including failed-build cleanup, for example through an ExitStack captured by providers. Construction does not close returned resources or make them serializable. Native whole-program persistence retains ordinary resource/class limitations.

The semantic bridge remains a small native Optuna sampler using native DSPy Choice evidence. Before each preselected choice, the registry publishes actual contract/candidate IDs/descriptions and direct child contracts through native trial attributes. A fresh Predict and typed DecisionEvidence form a DecisionCall. Ordered middleware receives that call and a detached DecisionContext with earlier same-trial selections and completed native results. Each stage may edit evidence, signature instructions, question instructions, criteria descriptions and selection demonstrations, or restrict the native output choices to an ordered subset. Guards after every stage preserve nominal execution facts, the monotonically narrowing action set, structured input type and original native decision LM. Native fixed/enqueued choices and original categorical singletons bypass sampler inference by Optuna design. The former context callback and sampler history argument are deleted.

The decision submodule packages deterministic ExcludeEvaluated, ContractContext, ObjectiveContext and TrialHistory defaults plus TaskContext, ContractExamples, TrialObservations, ImplementationContext, ImplementationCode and optional SummarizeEvidence. Applications explicitly compose stage tuples; an empty tuple is an evidence ablation. Application metric semantics, examples, bound prompts and observations remain explicit. ImplementationCode reads only classes in a supplied Registry without construction or package scanning, bounds source and reports availability/truncation. Explicit generative summarization retains raw evidence and adds its summary; it performs no calls during construction. Core performs no evaluations or log queries. State is supplied as a structured typed input, not JSON encoded inside a string. DSPy owns all native request translation, probabilities, caching and tracing; no adapter is modified or subclassed. The sampler requires supports_decision_requests exactly True, validates native probability evidence and makes the same seeded weighted draw. Random/TPE retain identical domains/initialization. Construction arguments are not automatically disclosed, and canonical source alone does not reveal bound constructor variants.

Applications write native study.optimize objectives and dspy.Evaluate calls. Native trial/time limits are boundary checks, not hard cancellation or money caps. Native storage/callbacks/history remain the source of truth. FixedTrial replays structure without selection-model/metric calls, with unchanged declarations/adapters/inputs; actual evaluation-mutated winners must be retained/saved. Returned modules run native DSPy/Python without registry/study/sampler routing. Native cloudpickle/import trust and TypedModule base dependencies remain.

Cookbook libraries own datasets, conversions, portfolios, typed settings and package-local tests; shared support owns generic native evaluation/provenance/reporting and its existing application lifecycle. Historical rc1/0.1 reports remain historical. Flex+GEPA is a distinct source/evolution alternative, not this implementation's target or a basis for performance-superiority claims.

The sampler-comparison cookbook composes this core without changing it. AG News
owns the fixed 39-configuration portfolio. Applications compare attempted trials
to an optional predeclared target and best-score progression, with failed/pruned attempts
counted and heldout assessment of the actual evaluated winner kept separate.
Native studies/trials and a completion callback own the lifecycle; no custom
clocks, sampler timing subclass, latency/usage accumulator or deadline metric is
present. Native DSPy/MLflow traces supply call durations when enabled.

The existing runner exposes six typed callbacks with detached public conditions
and result snapshots: run start/end, trial start/end, and assessment start/end.
Starts run in registration order; ends unwind in reverse so outer logging scopes
remain active for additional callbacks. Native Study/Trial arguments retain
normal trusted callback behavior. Callback errors fail the run and checkpoint;
all run-end hooks get a cleanup opportunity. No dispatcher, execution engine,
policy discovery or logging framework is added.

MLflow setup and native DSPy autologging are normal runner configuration. One
callback records optimization summaries, trials with exact choices/scores,
and separate assessments as direct children of one campaign study. Sampler, seed
and order remain parameters, with trial_number on trials and no seed-level run.
Public MLflow creation and activation by existing ID preserve caller scopes;
explicit parentRunId tags point every child to the study. The study owns automatic
terminal plots, curve CSVs and campaign reports.
Traces are associated with those runs. Colon-bearing Optuna keys are preserved in a JSON choices parameter and
artifacts, not silently renamed for MLflow's Windows parameter-key restriction.
The client is a package extra and the server an optional Compose profile. The
compatible cachetools pin is changed directly in the shared lockfile. Inspection
never initializes tracking/data/providers. Historical timing reports retain their
original schemas; the new typed report API has no timing compatibility layer.

Native trace sessions additionally group future autologged traces without
changing the study/child run layout. The existing MLflow callback annotates root
traces after native DSPy autologging starts them. Optimization identity and
trial number provide unique grouping paths; native selector calls share a
decisions group per trial, evaluated article roots share a selection group per
trial, and final assessment roots share a heldout group per optimization.
Native Evaluate callback identity distinguishes evaluated roots from nested
components; actual selector Predict calls carry typed DecisionEvidence and use
the native decision LM. Role/split and sampler/trial tags support filtering.
Grouping annotates metadata only, without inputs, scores, wrapper spans or new
tracking runs. Evaluation/stage state is discarded at lifecycle completion and
errors. This callback does not rewrite saved traces or assessments.

With MLflow tracing enabled, a small native DSPy evaluation callback adds the
example's reference category as an expected_answer expectation on its article
root trace. It runs after native autologging creates that span, matches the
evaluated program and exact example inputs, and does not alter any prompt,
prediction or metric. Selector and intermediate module traces get no gold label.
State is evaluation-local and discarded on completion/errors. Native DSPy
callback warnings apply to annotation failures. No custom spans, tracing engine
or replacement autologger is added. Existing completed article traces can be
backfilled through the same native MLflow annotation API using verified rows.

Without a target, the native trial budget applies unless an error or complete
decision-catalog coverage stops the run. Random/TPE repeats consume attempts. Target claims are null, not failed attainment;
quality summaries remain available and no attainment rows are emitted. Summaries
reject mixing different target settings within a policy.

LM request caching is DSPy's native behavior. Independent task/decision cache
flags pass through unchanged (task on and decision off by default). The runner
does not configure, replace or clear the global native cache between studies.
Native request keys can reuse expensive shared calls across compositions and
fresh clients; trials still build fresh programs, call Evaluate and compute
their metrics/reference traces. There is no module/whole-objective cache here.
Native configure_cache remains the ordinary backend/storage configuration API.

The cookbook study.py entry script makes that setup explicit: parse typed
settings-file/cache-directory/--run inputs, load ComparisonSettings from the
selected JSON, then visibly call native configure_cache once before execute.
Inspection skips cache/data setup. Script inputs are init/CLI-only, and JSON or
ambient run flags cannot authorize execution. The normal execute callable and
core library remain neutral about cache setup. Python callers may supply the
same existing data_loader argument for an externally frozen cohort.

For explicitly executed studies with MLflow tracing, the script also sets native
MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false before the first trace. Native DSPy metric
autologging attaches feedback after the article returns; synchronous persistence
prevents feedback racing trace creation on fast calls. This is startup setup in
the cookbook application, not a core logger or extra metric callback. MLflow
caches the flag when its exporter initializes; use a fresh script process and
configure ordinary Python callers before their first trace. Inspection and
tracing-disabled runs do not change this setting.
