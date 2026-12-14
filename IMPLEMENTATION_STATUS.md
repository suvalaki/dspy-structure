The user authorized resuming the interrupted experiment on13December2026.
No old worker remained; the same stopped Ollama/MLflow containers were started
without configuration/model/dependency changes. Experiment22 and all23completed
attempts, partial artifacts,215original frozen sources and native cache remain
preserved. Native Optuna had no persisted sampler checkpoint, so the unchanged
failure-logging condition restarted from native trial0 in experiment23 / study
992bfc175e3e4b978571e66fd1cf4500. Controller lives in first-task-trace:
build/hotpotqa-failure-logging-resume-20261213/run_local.py, launcher23280 /
worker33364, started13December10:14Sydney. All215current source/controller
hashes are frozen, with the original215manifest also checked on every model call.
Same35seeds2000..2034, paired200/400splits,64attempts per policy,TPEstartup10,
Llama3.1:8b/Tev32k8random/mean_probability/seed7, taskseed7/max_tokens1024,
native taskcache on/decisioncache off, FirstTaskTrace and ScoreFailure parse0
with modality logging. First trial reproduced41.377694%F1 with zero task HTTP
requests; second trial is active. This restart does NOT adopt the separately
validated conditional-objective amendment. No existing records were changed.
Do not edit active Python sources, restart services, change models/dependencies,
download, backfill, commit or push. Read-only checks/governing reports allowed.

# Conditional-objective reporting amendment (6 December 2026; COMPLETE offline)

Implementation is isolated in conditional-objective, leaving the original
first-task-trace experiment22 and its215 frozen sources/controllers unchanged.
An explicit MLflowCallback objective strategy summarizes already-produced native
evaluation rows. ConditionalObjective defaults to the original-score mean, with
an explicit HotpotQA scale100; a custom reducer receives transient raw examples,
predictions and scores for non-mean reporting. Only handled FailedPrediction rows
are excluded from the conditional cohort; wrong answers and invalid citations
remain. Undefined values are omitted from MLflow metrics with support counts.

Typed evaluation summaries and study reducer/scale descriptors accompany the
ordinary objective; best_* and heldout_* describe the actual retained winner.
Optimizer scores, choices, configured task-failure penalties, native tracing,
cache/model behavior and all historical records are unchanged. README/rst show
explicit construction and a non-mean raw-observation reducer. No live rollout,
pause/relaunch, backfill, service/dependency/SDK changes, credentials or commit.
Both Python3.12/3.13 pass1475tests, including28new tests. Unchanged G14 coverage:
98.81809787626962%statements,95.5592105263158%branches, minimum substantive
module91.66666666666667%, zero excluded lines. API/strict HTML/28doctests,
seven canonical examples, nine package collections, offline benchmarks,
Ruff/format/typing/lock/eight hooks and ten distributions/installed checks pass.
Independent final review passes, including a separate Python3.13 run of all28new
tests. The real git index is unchanged. All215original campaign sources match
their launch hashes. No live inference, service change, restart or historical
metric mutation occurred. The active benchmark has not adopted this amendment.
Receipts: evidence/conditional-objective-quality/quality.json,
build/conditional-objective-artifacts/artifact-results/artifacts.json and
build/conditional-objective/preservation.json.

# Authorized comparison with failure handling/logging (6 December 2026)

User authorized launch. The new study started17:02Sydney from
build/hotpotqa-failure-logging-35/run_local.py, launcher9688 / worker33220,
MLflow experiment22 / study28e4b08a051c45c1a78e0b23755e3980. All215 current
Python sources/controller are frozen. All35 exact paired200/400splits were
recomputed and verified equal to the prior plan; same64attempts perpolicy,
TPEstartup10, taskseed7/max_tokens1024, installed Llama/Tev8 with random seed7
presentations/mean probabilities, native taskcache on/decisioncache off.
Explicit FirstTaskTrace, ScoreFailure(AdapterParseError,0), existing modality
logging callback and terminal artifact generation are enabled. This is a fresh
native trial0 condition, not imported observations or RNG checkpoint restoration.

First trial completed41.377694%answer F1 with zero task HTTP requests (native
cache reuse), eight live native decision calls, and one25-span task audit with
expected_answer/metric. Actual MLflow metrics include failure_count=0,
failure_count.adapter_parse_error=0, failure_rate=0 and per-type rate0, with
empty observed-modality tags. Actual local checkpoint policy descriptor matches
the declared zero-scoring strategy. The next trial was running during validation.
All93 previous records across12..21 verified unchanged after launch; no existing
study records or traces were pooled/backfilled. Source hashes match. Receipt:
build/hotpotqa-failure-logging-35/live-verification.json. No source edits while
active, cloud/model/service/dependency/SDK changes, downloads, credentials,
commit or push. Existing source archives, prior partial results and cache remain.

# Failure-modality logging amendment (6 December 2026)

Extended the existing HotpotQA MLflowCallback only. Trial and heldout records
log evaluated_examples, failure_count, fractional failure_rate and per-type
failure_count/failure_rate keys. Native AdapterParseError uses adapter_parse_error;
other exception identities retain fully qualified labels, or stable SHA256 keys
for names MLflow cannot safely accept, with exact type names in JSON tags.
failure_modalities/failure_types tags describe observed types; raw messages and
per-example records remain in existing JSON artifacts, never tags.

Sampler/seed OptimizationReports and study/policy summaries aggregate total
failures divided by total examples from available EvaluationReports, keeping
selection and heldout separate. No averaging of trial percentages or planned-
but-unobserved data. Healthy observed parse-error rates are explicit zero;
zero observations log counts but omit undefined rates. Fatal errors annotate
only explicitly owned run IDs with unhandled_exception/error_type, while native
pruning is tagged pruned and remains KILLED. Tagging failures preserve the
original application error and unrelated runs remain untouched.

Twelve native SQLite regression cases pass on3.13, including weighted and split/
sampler-isolated totals, absent observations, type-key safety, artifact-only
messages, fatal ownership, tagging failures and pruning. Independent source/test
review passes; docs pass both versions. Ten final package artifacts match source
and installed checks pass. Final unchanged G14 passes on bothPython3.12/3.13:
1447tests each,98.800824%statement/95.5%branch coverage, minimum substantive
module91.666667%, zero excluded lines. Nine package-local collections, strict
API/HTML/28doctests, seven canonical examples, offline benchmarks, Ruff/format/
typing/lock/eight hooks pass; real Git index unchanged. Final receipts:
evidence/failure-modalities-quality/quality.json and
build/failure-modalities-artifacts/artifact-results/artifacts.json.
No evaluation policy, model/cache/request, tracing/core/SDK changes, live calls,
historical backfill, restart, credentials, services, commit or push.

Preservation verification confirms the only runtime source change relative to
the validated ScoreFailure wheels is callbacks.py. All212 archived experiment21
sources and all81 prior records across12..20 remain unchanged; experiment21 is
still FAILED. Receipt: build/failure-modalities/preservation.json. This callback
extension applies to future runs; it does not backfill existing run metrics/tags.

# Explicit task failure scoring complete (6 December 2026)

Implemented ScoreFailure(exceptions=(AdapterParseError,),score=0.0) as an explicit
cookbook evaluation policy. Generic evaluate/execute default to strict None;
study.py supplies the same policy for inspection and execution. Typed policy
description records fully qualified exception names and fractional score.
HandledTask catches matching exceptions only around actual task calls, with no
retry, response repair, SDK/transport/model/core change. Typed FailedPrediction
outcomes retain failures in the denominator. Reports expose failed_examples and
typed per-example index/ID/type/message/score details. MLflow logs numeric counts
and policy parameters; detailed failure records remain JSON artifacts.

The first audited and subsequent examples use the same task boundary. Native
ERROR traces retain their original failure and correct expected_answer; handled
first examples receive their own zero metric without a duplicate task execution.
Unmatched task and metric errors still propagate with original identity. Recovery
clears only the handled root error, so it cannot mask a later fatal error.
Native Evaluate retains max_errors=1 for unhandled errors. Constructor, sampler,
runner annotation/logging and scoring failures are outside the handling boundary.
Matching is by exception type, not an inference about application-code intent.

Final unchanged full G14 passes onPython3.12/3.13:1435tests each,
98.771267%statement /95.185811%branch, minimum substantive module91.666667%,
zero excluded lines. error_policy.py has100%statement coverage. Nine package-local
collections, API docs/strictHTML/28doctests, seven canonical examples, native
offline benchmarks, Ruff/format/typing/lock/eight hooks pass. Real Git index is
unchanged. Ten sdists/from-sdist wheels match source and installed checks pass.
Independent source review and25new offline tests on3.13 pass. Receipts:
evidence/failure-policy-quality/quality.json and
build/failure-policy-artifacts/artifact-results/artifacts.json.

All212 original experiment21 Python sources/controllers were verified and
archived byte-for-byte before implementation in
build/failure-policy/source-before-policy. All81 prior records across12..20
verified unchanged; experiment21 remains FAILED and has not been relaunched.
Its10attempts, native traces, partial artifacts and native task cache remain
preserved. No live model calls, credentials, downloads, service/dependency/model/
SDK changes, commit or push. Preservation receipt: build/failure-policy/preservation.json.

# Experiment21 terminal status (checked6December2026)

The campaign failed at23:40:58Sydney on5December2026; no worker remains and all
native MLflow records are terminal. Decision/seed2000 completed9trials, with
selection answer F1 improving from41.377694% on trial1 to49.755908% on trial6
(all-facts-dual-support). Trial10/all-sent-dual-none returned repetitive prose
and omitted supporting_facts, raising native AdapterParseError. The unchanged
fail-fast evaluator stopped the campaign. Random/TPE and heldout did not run;
these results establish no comparative sampler performance. Audit tracing and
native cache reuse were verified separately at launch. All10attempt records,
native traces, failed report, six partial plot/CSV artifacts and cache remain
preserved. This check made no source/model/service/SDK or experiment changes.

# First-task audit rollout verified (5 December 2026)

Final unchanged G14 passes on bothPython3.12/3.13:1410tests each,
98.754073%statement /95.221843%branch coverage, minimum substantive module
91.666667%, no excluded lines. New first_task_trace.py has100%statement coverage.
All nine package-local collections, strict docs/28doctests, seven canonical
examples, offline benchmarks, Ruff/format/typing/lock/eight hooks pass; real Git
index unchanged. Ten final sdists/from-sdist wheels match source and installed
checks pass. Independent source/test/usage and operational plan review passes.
Receipts: evidence/first-task-trace-final-quality/quality.json and
build/first-task-trace-final-artifacts/artifact-results/artifacts.json.

The original experiment20 worker was cleanly paused after2complete attempts
(3attempts including the interrupted one). Both completed records are unchanged;
the interrupted trial/optimization/study were marked KILLED with explicit
user_requested_first_task_trace_restart reason. All partial plots/CSVs and the
native KeyboardInterrupt report are preserved, as are all212 old Python sources.

The amended35seed/64trial/200selection/400heldout comparison launched21:39Sydney
from build/hotpotqa-first-task-trace-35/run_local.py, launcher33076 / worker41660,
MLflow experiment21 / study17cf76919b844f6fbcc8a4f89555267c. It uses the same
installed Llama/Tev8, paired splits, budgets and native task cache, with explicit
FirstTaskTrace callback. This is fresh native trial0, not RNG checkpoint restore.
First two trials completed at the same41.377694% and44.672906%answer F1 recorded
before pause. First trial issued zero task HTTP requests, proving native cache
reuse. Exactly one task trace per completed trial is present, with native nested
spans, expected_answer and its own metric; decision traces remain separate.
First audit trace tr-d06745c64fdd48d73590a8d2d305e99f has25spans and metric1/3,
which later examples did not overwrite. Current third trial has its first trace
and reference while evaluation is in progress. All81 prior records across12..20
and all212 current frozen sources verified unchanged after launch. Live receipt:
build/hotpotqa-first-task-trace-35/live-verification.json. No further source edits
while active, service/SDK/dependency/model changes or commit/push.

# First-task audit callback (5 December 2026)

Implemented only in the isolated first-task-trace checkout. The cookbook's
explicit FirstTaskTrace callback keeps the original program's first full native
task trace per trial and heldout evaluation, including cached predictor spans.
An observer captures that exact root ID after native autologging; expected_answer
and the first native metric attach only to it. Gold is absent from task inputs.
The first task executes once outside Evaluate and its original Prediction is
fed once through a temporary plain-call replay into sequential native Evaluate.
Remaining tasks execute once under native evaluation trace suppression. The
replay creates no extra module callback/usage frame and preserves LM metadata.
The original selected program remains the winner. No SDK, transport, cache,
decision middleware, global trace flag or core-library changes.

study.py explicitly constructs the callback after MLflowCallback when tracing is
enabled; --no-decision-traces still disables both task and decision traces. A
small typed cookbook evaluation hook composes this callback with the existing
native evaluator. Failed first tasks retain their error trace and reference;
later failures can leave the first trace without metric feedback because native
evaluation returned no complete results. No invented score or stale-ID feedback.

Focused offline tests cover call counts, nested traces, cache reuse, wrong-first/
correct-later feedback isolation, trial/heldout reset, error cleanup, explicit
script setup and usage metadata. Review found and fixed native Module replay
clearing usage; both new regressions independently pass on3.12/3.13. Independent
final source/test review passes with no remaining blockers. Both-version docs/
28doctests pass. Final ten-package sdist/wheel/source/installed checks pass;
the final unchanged full G14 suite subsequently passed in both pinned interpreters.

Original experiment20 and its212 frozen sources/controllers remain untouched.
User authorized clean pause after verification and restart with the callback,
preserving partial scores/records/cache and all earlier experiments. The new
prepared plan retains every split/model/budget setting. Because the old runner
has no sampler checkpoint, restart is explicitly fresh native trial0 using
the same task cache, not an exact RNG-state continuation. No new model run had
started from this checkout at that preparation point; see rollout above.
No services/dependencies/SDK changes or commit.

# UTF-8 launch correction and authorized restart (5 December 2026)

The user explicitly requested the launch fix and restart with identical settings
and reuse of the native cache. No application/library/SDK changes were made.
New explicit build/hotpotqa-llama-ensemble-35-utf8/launch.ps1 sets PYTHONUTF8=1,
PYTHONIOENCODING=utf-8 and invokes python -X utf8 before SDK initialization.
The controller asserts both stream encodings and UTF-8 mode before inference.
A read-only preflight exercised native MLflow's exact run-URL printing path,
including its emojis, successfully under these settings.

The new controller preserves all old controller bytes and reports, uses the
identical paired35splits/settings/budgets/cache directory and starts a fresh
native study from trial0; the old score is not imported as a new observation.
Only experiment/output identity and launch-encoding guards differ. It launched
at21:06Sydney, launcher51012 / worker28028, experiment20 / parent
bcd85eb7ef91440e923af8cc2eb5ff66. All76 prior records across experiments12..19
are unchanged and all212 frozen current Python sources/controllers match.
The earlier41.377694%score and its failed logging records remain preserved in19.
First trial closed FINISHED successfully and reproduced41.377694%answer F1 on
the same200questions. There were zero task HTTP requests for that evaluation:
native disk cache reuse is verified. The eight decision requests remained live.
MLflow printed both Unicode links successfully; trial1 is now RUNNING with191
remaining choices and one scored history entry. Receipt:
build/hotpotqa-llama-ensemble-35-utf8/live-verification.json.

# Llama comparison stopped after first scored trial (checked5December2026)

No worker remains. The local study report is failed with UnicodeEncodeError.
The first Decision architecture top6-raw-dual-redo completed200selection examples
on4December at15:50Sydney, scoring41.377694%answer F1,31%answer EM,
37.974315%supporting F1 and19.722003%joint F1;181/200predictions have valid
citation references. There is one scored attempt of6720planned, no heldout result,
and Random/TPE did not start, so no sampler comparison is available.

Failure occurred after scoring, when native MLflow set_terminated attempted to
print its runner-emoji run URL to the launcher's cp1252 stdout. Cleanup hit the
same UnicodeEncodeError, leaving all three experiment19 records marked RUNNING
although the process exited. Eight Tev and927Llama HTTP responses were recorded,
all200. Local study.json and partial plots/CSVs were written. This read-only check
preserves those records/statuses, all previous experiments, sources and caches.
Explicit UTF-8 process output is the launch-level correction; no library, SDK,
model, budget, split, sampling or scoring change is needed for that error. No
correction or relaunch was performed during this status check.

# Authorized 35-seed Llama ensemble comparison (4 December 2026)

The user explicitly authorized the full comparison after the bounded pilot.
Launched at15:12 Sydney from build/hotpotqa-llama-ensemble-35/run_local.py,
launcher39596 / worker36760, fresh MLflow experiment19 / study
ef4448c29e73464bbf5dcd74a411d121. All35 paired splits were reconstructed and
verified equal to the previous plan. Seeds2000..2034,200selection/400heldout,
64attempts per Random/TPE/Decision, TPEstartup10, taskseed7/max_tokens1024 and
native cache/tracing policies are unchanged. Task model is installed Llama3.1:8b;
Decision uses eight Tev members, random permutations with seed7 and arithmetic
mean probabilities. First eight native Tev calls returned HTTP200. This is an
active run, not completed performance evidence.

All73 prior HotpotQA records across experiments12..18 were verified unchanged,
including stoppedv3, failedQwenv4 and the Llama pilot. Current211, original
HotpotQA205 and original AG News185 frozen source files all match snapshots.
No production sources, dependencies, services, installations or prior results
were changed for launch. Keep Python sources/controllers frozen while active;
governing-doc/report updates and read-only checks remain permitted.

# Local ensemble restart and bounded Llama pilot (4 December 2026)

Independent final review passed after the full offline verification below. The
authorized stop of the original v3 study preserved all27 completed attempts,
partial plots/reports and frozen sources. Its owned interrupted records were
annotated, without changing completed results.

The replacement v4 study (experiment17, parent7bba0245e4d34f998d71c898abd63b55)
verified eight real native Tev predictions, distinct presentation permutations
and arithmetic pooling. It then failed during its first task evaluation:
Qwen2.5:3b exhausted1024tokens with a repeated numeric answer and omitted required
citations, raising AdapterParseError. Zero trials completed. Both workers are
terminal; all original records and failed-run artifacts remain preserved.

The user authorized a separate bounded pilot with installed llama3.1:8b, using
two selection questions and the same failing top6-raw-dual-redo architecture,
unchanged1024-token limit and a maximum of ten task calls. Experiment18 / run
9fb7577e0cc746f28420be697f2e32a1 completed with nine local task requests, zero
decision calls and no truncation/parsing failures. Answer F1 was16.666667%,
supporting F1 was26.666667%, joint F1 was2.380952%, and one of two predictions
had valid citation references. One answer was wrong; the other identified Shihad
with additional wording penalized by official token scoring. This is bounded
execution evidence, not a sampler comparison or full-dataset reliability claim.
Receipts: build/llama-task-pilot/result.json and
build/hotpotqa-ensemble-35/terminal-result.json. No full comparison is running;
the next step awaits the user's choice. No production sources, models, services,
SDK/dependencies or prior experiments were changed by this pilot.

# Native DSPy ensemble reuse and HotpotQA v4 readiness (4 December 2026)

Synchronous member dispatch/collection now reuses native dspy.Ensemble(size=None).
Its empty dispatcher compiles once at construction and native-deepcopies per
forward; prepared native Predict members retain exact IDs and input meanings,
then the existing specialized pool aligns/combines their probabilities. No new
member wrapper, executor, transport, SDK patch or logging layer. Native async
awaits remain sequential. Review found native MLflow's optimizer-compile wrapper
could reset an owning evaluation callback when compile ran inside forward; the
constructor-time lifecycle fixes this without bypassing SDK instrumentation.
The new fresh-process native log_evals=True regression closes its owned run,
alongside standalone/sampler trace tests retaining all member and pooled spans.

The HotpotQA application explicitly constructs EnsembleDecisionSampler from
typed EnsembleSettings(n=8,permutation=random,aggregation=mean_probability,
permutation_seed=7). Native task clients, cache setup, evaluation,192architecture
IDs/maps and task prompt/class code are unchanged; the portfolio differs only
by protocolv3->v4. Default MLflow name is now distinct forv4. Reports include the
explicit ensemble configuration. Workflow tests use explicitn1; newn3tests prove
all four permutation/pooling combinations produce three native predictions,
one prepared context and one weighted Optuna decision without gold leakage.

Current final full G14 PASSES onPython3.12/3.13:1393tests each,98.714202%statement,
95.271454%branch coverage, minimum substantive module91.666667%, zero exclusions.
All9package-local collections, strict HTML/28doctests/7canonical examples, offline
benchmark, API docs, typing/Ruff/format/lock/eight hooks pass. Ten final sdists/
from-sdist wheels match runtime source and installed native-only/ensemble guards
pass outside the checkout. Receipts: evidence/ensemble-live-final-quality and
build/ensemble-live-final-artifacts. Independent final evidence/launch review
subsequently passed.

The user authorized restarting the current comparison with this mechanism after
verification. Prepared-only build/hotpotqa-ensemble-35/plan.json retains exact old
35seeds/200selection/400heldout splits,64trials perpolicy, taskseed7 and installed
local models/cache policy, with8shuffled Tev members/mean probabilities. This
prepared plan was subsequently launched and failed as recorded above; v3 is
stopped. Its source and prior185/205snapshots remain unchanged. Results remain
separate; no commit/push, cloud/credential/download/model/service changes.

# Ensemble sampler construction (4 December 2026)

The user approved a thin interchangeable EnsembleDecisionSampler subclass and
explicit predictor construction. DecisionSampler now accepts predictor_factory:
a non-executing callable from the current native Signature to a fresh native
Predict. It binds the configured decision LM and applies the same full action
guards before inference. Shared middleware prepares context while retaining the
factory-selected concrete predictor type, captured before any stage can mutate
the instance. Restrictions retain the configured predictor class/options.

EnsembleDecisionSampler configures EnsembleDecisionPredictor through that
constructor and inherits the identical native Optuna sampling method. The DSPy
predictor performs member calls/permutation/pooling; the sampler performs one
weighted draw. The former EnsembleDecision middleware helper is deleted entirely,
without an alias or deprecation path. No additional middleware engine, sampling
loop, request transport or logger is added. Four top-level exports/version0.2.0rc3
remain unchanged. This isolated amendment does not change the running study.

Focused115factory/ensemble tests pass on both pinned interpreters; a broader191
core test selection passes, including original invalid-representation TypeError
behavior and an in-place class-change regression. Both native MLflow tracing
integration cases pass: standalone ensemble predictor and new sampler construction
each retain the pooled parent, three native member/LM spans and run association.
Seven canonical lessons/28doctests/strict HTML pass both versions; the updated
offline example demonstrates eight intercepted calls and a real native Optuna/
Registry/Evaluate trial using the sampler subtype. Source/math review reports no
remaining runtime blockers. Full unchanged G14/artifact verification is running
under build/ensemble-sampler-final and build/ensemble-sampler-artifacts.

No active HotpotQA source, previous result, model/service/dependency or SDK change;
no live ensemble run, credentials, download, commit or push. Prior receipts below
describe the earlier implementation and are superseded by the new final gates.

# Native decision presentation ensembles (4 December 2026)

Implemented only in the isolated decision-ensemble checkout/branch, preserving
the inherited pending cookbook/data-split changes as a recorded baseline. The
active hotpotqa-pilot checkout, its205frozenPython/controller hashes, model/service
configuration and all existing experiment records remain unchanged; its worker
is alive. No commit/push or live ensemble study is authorized/performed.

The dspy_structure.ensemble submodule exposes EnsembleDecisionPredictor,
EnsembleDecisionSampler, callable permutation/aggregation protocols,
RandomPermutations, BalancedPermutations, MeanProbability and MeanLogProbability.
The four core top-level exports/version0.2.0rc3 and default sampler are unchanged.
Canonical outer choices stay fixed; detached native Predict members permute only
criteria presentation and matching typed evidence catalog order. Every member
retains the original IDs/descriptions/inputs/history/demonstrations/native LM.
All permutation plans are validated before inference; pooling aligns by stable
ID and the sampler still makes one seeded weighted draw. Native sync/async
requests, caching and traces are reused without SDK/adapter/provider/transport
modification. Shared catalogs retain excluded candidates; arbitrary application
JSON is not rewritten, and the first output question governs overlapping IDs.

Arithmetic pooling averages normalized preferences; geometric pooling uses a
stable mean of log probabilities, with exact zero vetoes and explicit failure
when no common positive support exists. Review caught and resolved premature
normalization underflow: log pooling takes logs before normalization, and the
predictor passes original aligned member evidence into aggregation strategies.
There is no hidden epsilon, summed-logit sharpening or calibrated-confidence
claim. The guide derives permutation-marginal estimation/concentration under
independence, KL barycenter/Jensen identities and exact additive-position
cancellation under equal position exposure, with the relevant limits stated.

Focused validation:96ensemble cases pass on both pinnedPython3.12/3.13. A fresh
offline native MLflow integration additionally passes:1outer ensemble trace,
3memberPredictspans,3LMspans, correct parent relationships/pooled output/source
run linkage. Member HTTP bytes are intercepted and network access blocked;
SQLite tracking is temporary. The fresh process matches ordinary application
autolog setup without inheriting pytest's thread-local DSPy isolation context.
Seven canonical offline lessons,28doctests, strict HTML and3073local links per
interpreter pass. Ten sdists/from-sdist wheels match runtime source payloads;
installed cookbook/native-decision guards and ensemble imports/strategies pass
outside the checkout using pinned third-party dependencies read-only.

Final full unchanged G14 PASSES:1356tests each onPython3.12/3.13,98.709677%
statements/95.246479%branches overall, minimum substantive module91.666667%,
ensemble99.487179%statements and zero excluded lines. Both versions also pass all
nine package-local collections, strict HTML/28doctests/seven canonical examples,
offline benchmark and documented API checks. Ruff/format/types/lock/eight hooks
pass on the final source; scratch staging left the real Git index unchanged.
Ten final sdists/from-sdist wheels match source, including the new native trace
regression in the root sdist; installed native-only guards and ensemble strategy
checks pass outside the checkout. Independent final source/math/evidence review
PASSES with no remaining blockers. Receipts are under build/decision-ensemble-final,
build/decision-ensemble-artifacts and evidence/decision-ensemble-quality/final.
No generated evidence, data, outputs or live settings are staged for commit.

# HotpotQA restarted after computer reboot (4 December 2026)

The user requested resume after a computer restart. No worker survived; the two
existing Ollama/MLflow containers were exited and were started unchanged. Models
retain the recorded digests and Ollama0.40.18. Inspection found exactly3 stale
RUNNING records in experiment16, no metrics and no local study checkpoint: the
first trial had not completed. Its recorded1native decision/140taskHTTP responses
and original source/controller/logs are preserved. The3interrupted records were
annotated computer_restart_before_first_completed_trial and terminated KILLED;
this is explicit interruption accounting, not an invented trial score.

Restarted the identical35seed2000..2034 /64attempts per sampler /200selection and
400heldout plan from trial0 using native DSPy's existing v3disk task cache. No
application source or API changes and no custom result replay/resume machinery.
The new study parent f5b1879262d1444a8ce491bc462d7ae8 remains in experiment16 with
resumes_run_id pointing to the interrupted parent; old records remain separate.
Launcher40404 / worker40172, started10:49Sydney from ignored local controller
build/hotpotqa-35-resume-20261204/run_local.py. New output is
evidence/local-hotpotqa-35-seeds-resume-20261204, leaving the prior folder intact.
All205currentPython sources/controllers and original185sources are frozen. Their
previous204/185hashes matched before launch. The first new native decision
request succeeded with192choices/history0; task inference continues locally.
No model/dependency/service configuration changes, cloud calls, downloads,
credentials, commit or push. Full v3G14/source review remains applicable because
application sources are unchanged. Ignored resume plan and before-record snapshot
record the exact recovery boundary and public settings.

Independent read-only restart review PASSES: old/new settings/partitions/orders
match apart from output/restart provenance; all204old/205new/185original hashes,
controller hash and installed model digests match. The old3records are KILLED
with no metrics, the new parent/worker are RUNNING, and67new HTTP responses
(66task/1decision) succeeded without error. Task cache reuse is observable:
selection question67 was reached with only58new task HTTP responses, fewer than
one fresh response per question. No model reruns were made by the reviewer.

# HotpotQA 35-seed comparison launched (3 December 2026)

The user's "start it" authorized this campaign. Started at21:49Sydney from
build/hotpotqa-35/run_local.py (launcher40064 / worker65572); MLflow experiment16,
study e7a270a623884c258fb65ab6df5cb500. Seeds2000..2034 each own a proportional
bridge/comparison-stratified200selection/400heldout split, reused unchanged across
Random/TPE/Decision. Each sampler receives64native attempted trials over the same
192complete architectures:6720planned attempts /105searches /105heldout assessments.
TPE startup10; no target. Task generation stays seed7/temperature0/1024tokens,
installed Qwen2.5:3b via native Ollama dialect, installed Tev32k native decisions.
Native task caching reuses the v3 disk cache; decision caching is off. Decision
traces and trial scores are enabled; article/task traces are off. The existing
explicit terminal callback produces individual-seed and mean-best-score plots.

Before launch, the missing live facts/cot paths completed on2 selection questions
through4successful native structured-output requests (ExtractedFacts and
ReasonedAnswer). Diagnostic answer F1 was100%, with0valid citation predictions;
this verifies execution, not citation quality or sampler performance, and these
diagnostic scores are not campaign observations. All35 prepared partitions are
disjoint within seed and have distinct selection hashes. See ignored local
build/hotpotqa-35/{plan.json,preflight-result.json,launch.json,campaign-started.json}.

The new study parent and its first Decision optimization/trial are RUNNING; the
first native decision returned HTTP200 with192eligible choices and empty history.
All204Python sources/controller are frozen and checked before wire requests;
the original185sources remain unchanged. Existing experiments12..15 and original
experiment11 are preserved. Services/models/dependencies are unchanged; network
requests are restricted to existing loopback Ollama/MLflow. The existing Qwen
server context setting is unchanged. No cloud calls, downloads, commit or push.
The v3 full unchanged G14/docs/package checks and independent source review already
passed before this launch; only ignored application launch scripts were added.
Independent read-only launch review also PASSES: plan/controller settings match,
the204current/185original hashes and controller launch hash are unchanged, and
experiment16's active trial/optimization are direct study children. Launch
verification recorded the first29HTTP responses successful (1decision/28task),
with the worker alive and no source mismatch; subsequent responses also succeed.

# HotpotQA citation error resolved: v3 live regression (3 December 2026)

The bounded local regression now COMPLETES: experiment15/study
b3d0910e152441fc9923b9fd0912de05, three trials each for Random/TPE/Decision plus
three heldout assessments, all16 native MLflow records FINISHED and direct study
children. Exactly3 decision traces link to the three decision trials; task
tracing remains off. All6 terminal plots/CSV artifacts and study.json are on the
study parent.152 task HTTP responses and3 native decision responses succeeded
locally; no parser, response-truncation or type-mismatch warnings occurred. The
actual native task schema and token field were checked on every wire request;
Tev choice/history progression was192/0,191/1,190/2.

The original failure had an unlimited positional citation list, ambiguous
Title#index rendering and no actual task response schema. V3 uses native DSPy
Predict response_format Pydantic models, closed named Citation objects capped at
8, unambiguous TITLE/SENTENCE evidence, and exact one-way conversion to official
root tuple pairs. No citation is repaired, stripped or dropped using gold.
Only the array needs a named type alias to preserve its bound through DSPy's
own schema-generation path. All scalar text is native str: an intermediate v2
scalar alias caused a valid quoted answer2005 to be decoded as an integer by
DSPy's generic parse_value path. Numeric/JSON-looking strings and nested titles
now remain exact. Verification input uses list[Citation], avoiding a false native
TypeAliasType warning. Empty/whitespace predicted titles remain wrong references,
not invalid gold data; official gold validation stays strict. Native Evaluate
program errors retain their actual exception type and all prior callbacks.

Full fresh validation on Python3.12/3.13:1259tests each, including172 HotpotQA
cases; statement98.67886%, branch95.25140%, minmodule91.66667%, zero exclusions.
Unchanged thresholds, all8hooks/types/lock/9packagecollections, strictHTML and
24doctests/examples/nativebenchmarks, rendered links/downloads andall10source/
sdist/wheel/installed audits pass. Independent review approves v3. Offline Tev
request reconstruction measured19,122initial scoring tokens and20,345 with190
history records, below the existing32,768 context; these are reconstructed counts.

Pilot scores remain diagnostic (only4 selection and4 heldout questions, seed7,
3attempts per sampler, reused as regression rows): Random bestselection8.3333%,
heldout50%; TPE33.4670%/75%; Decision8.3333%/25%. Heldout support F1 values are
7.1429%,23.8095%,33.3333%. Schema correctness does not imply factual correctness
or a sampler performance advantage. No35-seed campaign is started.

All20 native records from failed experiments12/13/14 are verified unchanged.
Original experiment11 remains FINISHED; all185 original source hashes and all204
v3 pilot source hashes match their launch snapshots. Services, dependency pins,
SDK/backend and installed model weights are unchanged. No cloud inference, model
installation, commit or push. Prior failures and their protocols remain preserved
and must not be pooled with v3. Generated data/settings/evidence stay out of any
future code commit. Receipts: build/hotpotqa-citations-v3/pilot-result.json and
verification.json; offline evidence: evidence/hotpotqa-citations-v3-quality/.
# HotpotQA pilot outcome and native provider correction (3 December 2026)

The separate cookbook is implemented; the small live pilot found a task-output
reliability blocker, so no 35-seed campaign was started. Original experiment11
remains FINISHED with all450 searches/17,550 attempts and all185 frozen Python
hashes unchanged. Both pilot controllers verify preservation at actual requests
and terminal cleanup. No SDK/backend/service change, cloud inference, model
weight download, commit or push was performed.

First live attempt (experiment12) used the generic OpenAI chat dialect. Offline
wire inspection proved it sent max_completion_tokens, which this Ollama endpoint
did not enforce; a Qwen response continued until the300-second read timeout.
Preserved the failed run/reports/plots. Corrected only this cookbook: typed
TaskLMSettings.provider explicitly selects native DSPy's existing openai or
ollama dialect. Native Ollama sends max_tokens. No custom transport, response
repair or shared/core behavior change was introduced. Real module/console CLI
numeric values and Boolean validation are regression tested.

The corrected native pilot is experiment13, study119c85c346d44a7e826c55e689c5d3f4.
Seed7,4selection/4heldout,3plannedattempts per policy; order_seed0 puts Decision
first for native-wire validation. Installedqwen2.5:3b andtev1-benchmark-32k:0.8b
ran only onloopback. Every49 observed task HTTP response used max_tokens1024;
three native decision requests succeeded with192/191/190choices and0/1/2history
records. Exactlythree native decision traces link to their trial records; task
traces remain off. All8 observed native records are direct study children, and
all6 automatic partial plots/CSVs plus study.json are uploaded on the parent.

Decision completed3trials, each selection answer F1=8.33333%; its selected winner
had50%heldout answer F1 but0%supporting/joint F1 and0/4validcitation predictions.
Random's first architecture then failed: Qwen repeated citation tuples until
its output cap, ending with an incomplete tuple that native JSONAdapter rejected.
The fail-fast runner marked that attempted trial/campaign FAILED and did not
start TPE. This is an incomplete diagnostic pilot, not a sampler-performance
comparison. It demonstrates the192-choice native decision mechanism, while task
citation fidelity must improve before scaling. Do not pool either pilot with AG
News or claim superiority/convergence. Native4K task context and32K decision
context are separate; task-input nontruncation is not guaranteed by the decision
context audit. The corrected run's read-only server log check showed no matching
input-truncation/context-shift warnings; native response-truncation warnings were
observed and retained.

Final validation:1,184full-suite cases passed per supported Python version on
unchanged core/other cookbooks. After the cookbook corrections, all105current
HotpotQA cases were freshly measured per Python3.12/3.13, with stale package
coverage removed before measurement. Final combined coverage98.68014%statements,
95.29190%branches,minmodule91.66667%,zeroexclusions;clients.py100%. Ruff/format,
types,lock,eight hooks,ninepackagecollections,strictHTML/24doctests,local-link
anddownload audits,canonicalexamples,offlinebenchmarks andall10sdist/wheel/
installedchecks pass. Independent final review approves the implementation and
honest pilot limitation.203pilotPython source hashes remain unchanged at finish.
Generated datasets/settings/reports/logs stay outside any future code commit.
# HotpotQA isolated cookbook (3 December 2026)

Implemented in `codex/hotpotqa-pilot`, copied from the current checkpoint plus the
preserved seed-splitting amendment. The original study-callbacks checkout was not
edited. Read-only verification found its 150-seed study completed naturally:
450/450 searches, 17,550 attempts; all 185 frozen Python source hashes match.

The new package owns 192 prewritten architectures (4 selectors x 3 evidence
representations x 4 answer strategies x 4 verifiers), explicit nested registry
adapters/FixedTrial replay, typed settings/reports, official answer/support/joint
metrics, paired seeded splits, native Optuna ask/tell and DSPy Evaluate. Explicit
application callbacks enable native MLflow direct study children and local/parent
plots. Native task cache configuration is visible in study.py; decision caching
is off. No core API, model/service configuration or dependency version changed.

Offline checks: 1,184 full-suite tests passed per Python 3.12/3.13; the entire
then-final Hotpot family was remeasured (99 tests), followed by all 22 CLI tests
after the numeric CLI correction. Current package collection is 100 tests. Stale
changed-file coverage was purged before fresh measurement; no exclusions or
thresholds changed. Final combined statement coverage is 98.67687%, branch
95.27410%, minimum module 91.66667%, zero exclusions. Ruff/format/types/lock/eight
hooks, nine package collections, 24 strict doctests, HTML/local links, canonical
examples, offline benchmarks and ten sdist/wheel/installed audits pass. Independent
review passes. The CLI correction was prompted by a launch rejected before any
model request; actual installed module/console numeric argument tests now pass.

Explicit pilot data preparation retains the pinned public HotpotQA distractor
Parquet and official-shape JSON with hashes. One invalid gold citation row
(5ae61bfd5542992663a4f261, index 902) is recorded/excluded in a separate 7,404-row
eligible file. The loader itself never filters or repairs input silently.
Offline reconstruction of the installed Tev tokenizer/template measured 18,594
initial scoring tokens for 192 options, below its configured 32,768 context;
near-exhaustion history also fits. These are reconstructed, not runtime token
measurements.

A bounded local pilot is authorized: seed 7, four selection/four heldout questions,
three attempted trials per Random/TPE/Decision, installed Qwen/Tev, fresh MLflow
experiment and decision-only traces. Its sources are frozen at launch. No 35-seed
campaign, commit or push is included. Generated data/settings/evidence remain out
of code commits. Results and limitations will be recorded after the pilot.
# Implementation evidence and acceptance report

## 2026-12-02: authorized150-seed data-varying live study

User explicitly authorized starting the150-seed run after the seeded-data change.
Old30-seed worker had exited failed after14/90 optimization runs because MLflow
REST create_run returned RemoteDisconnected. Its partial report and tracking
states are retained unchanged; no stop, status repair or rerun was performed.
Local MLflow/Ollama were independently healthcheckedhealthy without restart.

New150 seeds1000..1149 usebase0, balanced200/400 per-seed role splits from the
eligible600 cached articles;100 calibration stays reserved. Allthreepolicies
shareonepair perseed, fixedtaskgenerationseed7,39attemptsperpolicy, no target,
native taskcacheon/decisioncacheoff, native decisiontracesonly, installedlocal
Qwen/unchangedTev32k. Independent launchreviewapproved the guardedcontroller;
production1087both-versionG14/package/docs results remain unchanged. No hidden
pilot/model evaluations, cloud routes, downloads or service/dependency changes.

Launch2026-12-02T10:41:53Z (21:41Sydney), launcherPID61496. MLflowexperiment11,
parent 5601d1b77d054743b2c2b9b40ffa465c. Planned450optimizationruns/17550trials/18451records.
Nativeparentgrouping and firstactualdatasplitseed1000/hasheshavebeenverified;
actualreservedIDs are disjoint and localtaskresponsesreturn200. All185 frozen
Python sources retain theirlaunchhashes. Differentrolescanrequireuncached task
calls; existingnativecomponentcache reuse remains active. Explicit artifact
callback generates local/parent plots attermination. No completion claim.

Receipts/settings/plan/controller/logs:build/seeded-150. Outputs:
evidence/local-seeded-150-20261202. Historicalqueriesarepaginated andallprior
recordstates, includingorphanRUNNINGstatesfromtheexitedworker, arepreserved.
No commit/push occurred. Do noteditfrozenPythonfileswhilethisstudyisactive.

## 2026-12-02: seed-dependent train/validation partitions (offline)

The user requested changing data across sampler seeds. The runner now loads one
partition pair per seed block and reuses that exact pair for Random/TPE/Decision.
Actual split seed=(configured data_seed base+sampler seed) modulo2**32; setting
the base to0 makes them identical. Task-generation seed/native caching remain
unchanged. Schema5 replaces the singleton data record with per-sampler-seed
lineage containing effective data seed, exact IDs, disjointness/count validation
and SHA256 hashes; child native MLflow records expose seed and both hashes.
Schema4 decoding is not retained. Existing reports/experiments are untouched.

The ordinary pinned loader now samples with each block's effective seed.
Optional explicit study.py --data-file selects a lazy cached-pool loader that
re-splits eligible selection+heldout rows into balanced, disjoint train/validation
roles per seed. Calibration remains outside that pool. Inspection reads no data
file or cache. Cached role membership can vary across seeds and overlap across
blocks; it does not imply independent source data or new corpus coverage.
Plan split-name fields describe declared official sources; actual memberships
and cached_pool identities are authoritative in per-seed report lineage.

Prepared replacement local launcher:build/seeded-splits/run_local.py, base0,
--data-file, same local endpoint/model/cache guards, and paginated historical
MLflow audit. Its inspection passed without inference/data loading. Root offline
validation against the existing actual600-row eligible pool confirms seeds100
and101 differ, repeated100 exactly reproduces, both balanced200/400/disjoint,
calibration0used and model evaluations0. This is data preparation only.

Validation:1087 tests pass on each pinned Python3.12/3.13,98.90981% statements,
96.40371% branches, minimum substantive-module91.66667%,zero exclusions. All
Ruff/format/types/lock/eight hooks,eight package-local collections,six canonical
lessons,24 strict doctests,both strict HTML/download/link audits,native offline
synthetic benchmark and nine source/sdist/wheel/installed audits pass. Existing
pinned third-party packages reused read-only, not freshly bootstrapped. Independent
review and148focused tests per interpreter cover pairing, lineage, lazy reads,
calibration and native MLflow hashes. The future launcher's5000-record audit cap
was corrected to native pagination and tested without running it.

Evidence:evidence/seeded-splits; scratch/prepared controller:build/seeded-splits.
All180 active experiment10 source hashes and dependency versions are unchanged.
No new150-seed run, live inference, download, service change, restart, credentials,
existing-record edits, commit or push occurred for this implementation request.
The current30-seed campaign retains its original fixed-data protocol.

## 2026-12-02: explicitly enabled study-artifact callbacks

The user required plot logging to be enabled at experiment construction and
conditionally authorized commit/push once this was implemented. Changes are
isolated in study-callbacks; the live30-seed experiment10 retains its180 frozen
Python sources. No live model call, experiment mutation or service change.

Cookbook study.main and native settings CLI now explicitly call execute with
callbacks=(StudyArtifactsCallback(),). Raw execute(callbacks=()) never generates
or uploads plots. The existing small callback API adds typed CampaignContext
and on_campaign_end; terminal hooks run once in reverse order with detached
snapshots while the native study scope is active. StudyArtifactsCallback lazily
generates the six local plot/curve files and uses native MLflow to upload only
those freshly returned paths. Omitted callbacks cannot upload stale/foreign
files left by overwrite. MLflowCallback separately owns native report/metric
logging on the parent; no direct plot/log helper remains in the runner.

All end hooks get an opportunity after a failure. The original application or
callback error survives later hook/cleanup errors with notes, and cleanup-only
errors correct local failed checkpoints and native parent status/tags without
hook replay. Report completion manifests upload last after other reports. A
manifest already uploaded before a later cleanup error remains the pre-cleanup
callback snapshot; final native parent status/tags are authoritative. This limit
is documented rather than adding post-hoc artifact replay or a new framework.

Validation:1057 tests pass on each Python3.12/3.13,98.92884% statement and96.45477%
branch coverage, minimum substantive-module91.66667%,zero exclusions. All typing,
Ruff/format, lock,8 hooks,8 package-local collections,6 canonical lessons,23
strict doctests,both HTML/download/link audits,native offline benchmark and9
source/sdist/wheel/installed audits pass. An initial format check caught spacing
in the settings test helper; it was formatted and all static checks rerun. Both
full interpreter suites completed successfully; passed tests were not repeated.
Existing pinned third-party libraries were reused read-only, not bootstrapped.
Independent reviews and native offlineSQLite tests cover ordering, partial/error
artifacts, stale-output isolation, caller state and cleanup truthfulness.

Evidence/scratch:evidence/study-callbacks and build/study-callbacks. Code-only
staging excludes all generated reports, plot images, caches, live settings and
logs. All180 running-source hashes and locked package versions are unchanged.

## 2026-12-02: authorized30-seed grouped local study

The user authorized a new30-seed study after the automatic-artifact amendment.
Previous experiment9 was verified complete (15 runs/585 trials) with no worker
remaining. The reviewed new controller runs distinct seeds100..129,90 native
policy/seed runs and3510 attempted trials, with39 attempts per Random/TPE/Decision,
no target. Data remain frozen200 selection/400 heldout with100 calibration reserved.
Installed Qwen2.5:3b and original-weight Tev32k alias, native task cache on/decision
cache off, decision traces only and shared visible study.py cache setup remain.
No model downloads, cloud routes, credential reads or service/dependency changes.

Launch2026-12-02T08:24:09Z (19:24 Sydney), launcherPID59828. MLflowexperiment10,
study b79e9bd3912c4fa89cc571b6897574e8. Live native records verify a single study
parent with directly grouped children. Terminal plotting/artifact upload uses the
tested production runner; expect3691 total records on full completion. Local
outputs:evidence/local-compact-thirty-seeds-20261202; controller/settings/plan/
preflight/source/launch/runtime receipts:build/thirty-seed-study. All180 Python
sources (including untracked source and controller) are frozen and verified.

Unchanged production code passed1042tests on both Python versions, all G14/docs/
package checks and independent review. The adapted controller/settings received
a separate independent launch approval. Prior experiments6/7/8/9 are snapshotted
for preservation. No completion or performance claim, commit or push.

## 2026-12-02: automatic study plots and native parent grouping

Implemented in the attached study-artifacts worktree, preserving the complete
pending baseline. The user explicitly replaced future flat MLflow logging with
one study parent per campaign. Every optimization summary, selection trial and
heldout assessment is a direct child via native parentRunId; sampler/seed/order
remain parameters and no seed-level run is introduced. The required callback
study_run_id has no legacy flat-mode fallback. Native creation and activation by
existing ID preserve caller scopes and keep the study itself unparented. Native
DSPy autologging, stage trace/session/reference ownership and core APIs are
unchanged. Prior experiments and the live compact-study sources are untouched.

At terminal success or failure, recorded incumbents produce aggregate and
individual-seed PNG/SVG plots plus curves.csv and aggregate_curves.csv under the
local output/plots directory. This runs with MLflow disabled too. Enabled MLflow
owns the same files on the study parent alongside plan/campaign JSON and the
four existing report CSVs. A failed scope can receive partial artifacts through
native explicit client methods without reopening it; original failures survive
secondary artifact errors. No plot triggers evaluation or model requests.

Plots handle actual dynamic budgets/seeds, failed/pruned attempted trials,
null incumbents, zero scored results and partial/early-stopped runs. Missing
attempts are not extended; aggregate CSVs expose planned/available/scored seed
counts, and shading is min-max rather than a confidence interval. Duplicate
sampler/seed cohorts are rejected. Figures use native unregistered Agg objects,
retain caller Matplotlib state and clear on encoder failures. Inspect mode never
imports plotting/tracking or loads data. All existing181 locked package versions
remain identical; already-pinned Matplotlib3.11.2 is now a direct cookbook
requirement for always-on local plots. Existing package versions stay0.2.0rc3.

Validation:1042 tests pass on Python3.12 and3.13 (including27 native offline
MLflow cases and7 plotting cases);99.27178% statement and96.73367% branch coverage,
minimum substantive-module91.66667%,zero exclusions. Ruff/format/types/unchanged
lock/eight hooks, eight local cookbook collections,6 canonical lessons,23 strict
doctests,both strict HTML builds,2777 local links/anchors per build, source-download
checks,native offline synthetic benchmark and all9 source/sdist/wheel/installed
package audits pass. Existing pinned third-party packages were reused read-only,
not freshly bootstrapped. Independent production reviews found no blocker and
visual checks covered single-seed and partial plots. One focused campaign test
expected only the previous files; it was migrated to require the six new plot
artifacts, then passed in the final complete suite.

Concise evidence:evidence/study-artifacts; scratch logs/tools:build/study-artifacts.
Read-only preservation check confirms all176 compact-study source hashes remain
at their launch values. No live inference, existing-record reparenting, service
changes, downloads, credentials, environment upgrades, commit or push occurred.
This applies to future campaigns; existing records retain their original layout.

## 2026-12-02: authorized compact local campaign and previous-study plots

User authorized the compact-context experiment, then requested stopping the
previous study and attaching its plots as a study-level MLflow artifact. Read-only
verification found the original experiment8 already complete:15 runs/585 trials,
worker exited, no stop or rerun required. Native MLflow now has one study-summary
run18ccc03f3b6c49f4aab4648e5f282c9d in experiment8 containing aggregate mean
incumbent curves, min-max seed bands (not confidence intervals), five individual
seed panels, PNG/SVGs, exact CSV data, summary and source report provenance.
All615 original records retain exact status/params/metrics/tags. No model reruns
were used for these plots. Decision's no-repeat policy is explicit in figures.

The new compact-context campaign is RUNNING in MLflowexperiment9, launched
2026-12-02T07:13:45Z (18:13 Sydney), launcherPID43708. Controller:
build/compact-study/run_local.py; settings, plan, launch, preflight and source
receipts are in that folder. Outputs:evidence/local-compact-five-seeds-20261202.
Five seeds37/47/57/67/77,39 native attempts per Random/TPE/Decision,200 frozen
selection and400 heldout rows,no target,100 calibration untouched; installed
Qwen2.5:3b and unchanged Tev32k alias, native task cache on/decision cache off,
decision traces and trial scores only. Shared native cache setup remains visible
in study.py. All local-only routes, original model digests/tensor metadata,
frozen data hashes, full catalogs and compact actual requests are guarded.

Unchanged production source already passed full1025tests on both interpreters,
all quality/docs/package gates and independent review. A separate independent
read-only controller/settings review approved launch. At launch176 Python files
(including the controller) were frozen. Do not edit those sources while it runs.
No new model downloads, cloud routes, dependency/service changes, credentials,
commit or push. Existing experiments6/7/8 (1543 records including the new summary)
are snapshotted for post-run preservation. No completion or new performance claim.

## 2026-12-02: compact decision evidence (offline, isolated amendment)

Implemented only in the attached compact-decision-context worktree, preserving
all pending baseline changes. The live five-seed campaign remains on its original
frozen decision-middleware sources and original context condition. No restart,
new inference, experiment mutation, service/dependency change, commit or push.

DecisionCall now owns active CandidateDescription records separately from
DecisionEvidence. Native ContractContext criteria carry supplied descriptions
and direct-child contracts once. AG News omits only its generated redundant
outer architecture descriptions: the unchanged full39 architecture map and all15
authored component/bound-prompt definitions provide that information. Unique
application-authored criteria remain supported. IDs, nested replay maps, task
prompts, initialization, complete requested score history and observations are
unchanged. The deleted evidence.candidates field is rejected, including unchecked
model_copy injection; there is no compatibility alias.

ImplementationCode supplies one typed ImplementationSource per qualified class
in evidence.sources. Per-ID implementation entries retain bound settings and
reference their shared source_ref;15 variants reuse7 class definitions. Source
availability/truncation and conflicts remain explicit, and snapshots remain
detached. Explicit SummarizeEvidence sections can include implementations plus
sources (and architectures), without changing defaults or adding hidden calls.
Native DSPy adapters, transport, probabilities, tracing and caching are unchanged.

Offline native-transport interception with socket connections blocked reproduced
the frozen initial and late payloads. Exact options/order, maps, task/objective/
contract/history/observations and per-ID prompts/source contents were compared:
initial39 options,0 scores:52,712 ->28,723 characters (45.51% reduction);
late2 options,37 scores:58,691 ->53,601 characters (8.67% reduction).
These are JSON-character measurements, not token, latency or performance claims.
The larger late payload still contains the requested full empirical history and
feedback. Each available source body and bound prompt occurs once. Reproduction
scratch JSON/helper stays in build/compact-context; concise hashes/measurements
and review/quality evidence are in evidence/compact-context.

Validation:1,025 tests pass on each of pinned Python3.12 and3.13,99.37124%
statement and96.81698% branch coverage, minimum substantive-module91.66667%,
zero excluded lines. Ruff/format, typing, unchanged lockfile, all8 pre-commit
hooks, all8 cookbook-local collections, native offline synthetic benchmark,
6 canonical fresh-process lessons,23 strict doctests, both strict HTML builds,
2,775 local links/anchors per build, downloaded-source equality and all9
source/sdist/wheel/installed-distribution audits pass. Existing pinned third-party
packages were reused read-only; this is not fresh dependency bootstrapping.
The real Git index was unchanged. Independent implementation review found no
blockers. Read-only hash verification confirms all175 live-study Python files
remain identical to their launch snapshot. Versions/pins remain unchanged.

## 2026-12-02: five-seed decision-only-trace campaign

The user authorized five local seeds and chose decision traces plus trial scores
only. Native MLflowSettings.log_traces_from_eval is now explicit (defaultTrue);
log_traces=True/log_traces_from_eval=False disables native Evaluate tracing while
retaining decision calls and the runner's metrics/configuration callback. The
reference-answer callback is not loaded in that mode, and a native-configuration
guard prevents grouping an unrelated caller span during disabled evaluation.

Offline validation:1011tests on each of Python3.12.14/3.13.18; 99.36726% statement
and96.77419% branch coverage, minimum substantive-module91.66667%, zero exclusions.
All normal docs/doctests/examples/collection/type/style/lock/hooks and nine
source/wheel/sdist/installed checks pass. An inherited scratch guard expected the
previous scratch folder name; its assertion was corrected and only that failed
installed check plus existing package payload audits were rerun. Independent
source/controller reviews found no blocker.

Read-only installed-model preflight found original Tev context8192 inadequate:
offline reconstructed initial/late prompts need12628/17916 tokens including
scoring allowance. A native context-only alias tev1-benchmark-32k:0.8b uses32768
with exactly the same installed tensor metadata and FROM blob; original tag's
digest and8192 parameter remain unchanged. No weights were downloaded, model
upgraded or container restarted. Installed GGUF/PPLX single-token labels support
the39 choices, and prepared native bodies remain below64KiB. Token counts are
offline reconstructions; actual inference is separately captured by native traces.

The campaign is RUNNING from this checkout through the explicit study.py cache
setup and guarded local controller. Five seeds37/47/57/67/77 each run Random,
native TPE and decision-only-exclusion over39 complete architectures, frozen
200selection/400heldout rows, no target, all history, code and aggregate feedback.
The100 calibration rows are reserved and untouched. Shared native task caching is
enabled and decision response caching disabled. MLflow experiment8 is separate
from all earlier experiments. Expect615 flat records if all15 runs complete.

Controller, settings, source/launch/model/token receipts and logs:
build/five-seed-architecture/. New results:
evidence/local-architecture-five-seeds-20261202/. Setup validation evidence:
evidence/five-seed-setup/. Python sources are now frozen during execution;
no completion or performance-advantage claim has been made. No commit/push.

## 2026-12-02: complete architecture choices and exclusion middleware

The sampler comparison now selects one of39 complete architectures, rather
than making separate root/child sampler decisions. Task-owned architecture IDs
map explicitly to the original nested parameter sets. Ordinary registered root
variants replay that component registry through native FixedTrial, preserving
the exact original program classes, constructors, task calls and initialization.
There is no optimizer, enumeration engine, generated source or runtime wrapper.

ArchitectureContext supplies all39 bindings. ImplementationContext supplies the
complete unique authored component/prompt catalog, and optional ImplementationCode
supplies the original component registry's source with nominal contract IDs.
Descriptions of retired and historical choices remain available. Default history
now retains all completed scores; explicit windows/zero remain evidence ablations.

ExcludeEvaluated is a default deterministic middleware. It reads all native
completed trials and restricts the actual rich Choice question, independently
of any prompt-history window. DecisionCall.restrict_choices preserves the native
LM and ordered subsets. Per-stage guards reject expansion, reintroduction,
duplicates and reordering. The native Optuna categorical domain remains fixed.
One remaining option needs no model request; an empty set raises the new
ChoicesExhaustedError before model/application execution. No alias is retained.
Failed/pruned trials have no completed score and remain eligible. Native forced
or original-singleton suggestions bypass sampler inference, and exclusion is
sequential rather than a concurrent reservation. Its unit is the registered
choice; full-program exclusion requires complete-architecture candidates.

Random/TPE retain native repeat sampling over the same39 complete IDs; only
Decision excludes completed architectures. This changes both the old hierarchical
prior and the decision policy, so it is a separate protocol, not pooled historical
performance evidence. The runner stops after39 unique completed architectures
without an extra failed exhaustion trial; target attainment takes precedence.
Schema4 reports/plans preserve native flat params separately from exact nested
configurations and identify granularity/exclusion. MLflow logs these conditions
and each selected configuration through its existing callback. Native task and
decision tracing, reference answers, sessions, caching and heldout evaluation of
the actual winner remain unchanged.

Progressive middleware/nested/semantic examples and the synthetic benchmark use
explicit finite complete-architecture choices. The earlier component-level BoolQ
experiment remains separately labeled with its explicit middleware composition.

Final frozen-source offline validation:

- Python3.12.14 and3.13.18: 1008 tests each; 99.36604% statements, 96.75676%
  branches, minimum substantive-module statements91.66667%, zero excluded lines.
- New core tests cover shrinking native requests, immutable Optuna distributions,
  history beyond20, storage resume, failed/pruned eligibility, final singleton,
  exhaustion, malformed subsets and attempts to restore evaluated choices.
- A39-trial cookbook test covers every architecture with full source/history and
  aggregate observations. Maximum native JSON request was52,958 characters,
  within the unchanged65,536-character prepared-call bound. This does not prove
  fit in the installed live model's token context; no live model was called.
- All eight cookbook collections, strict HTML/23 doctests, six canonical lessons,
  synthetic native/mock benchmarks, Ruff/format/types/offline lock/eight hooks,
  nine sdist/wheel source audits and installed/native-client checks pass.
- Rendered local links/downloaded source checks pass. Independent core/cookbook
  reviews found no blockers. The real Git index and frozen validated sources are
  unchanged. A shared-driver fixture was migrated to retain its required direct
  reference while leaving two choices for default no-repeat proposals; no
  production exclusion was disabled to preserve its former repeated behavior.
- Read-only verification preserves all202 pilot trace payloads/assessments and
  all15 run records, with zero native info writes. The older benchmark's170
  frozen source hashes remain unchanged. No experiments were rerun or changed.

Evidence: evidence/architecture-choices/{quality,artifacts,installed,docs,isolation}.json;
commands/logs: build/architecture-choices/. Existing third-party installations
were reused read-only; no dependency/service changes, credentials, live requests,
commit or push occurred. Earlier pending trace-grouping changes are preserved.

## 2026-12-02: existing pilot trace grouping

On the user's subsequent explicit request, all202 saved traces in the completed
middleware pilot (experiment7) now have the same native session/role metadata as
future traced runs: nine selection groups and three heldout groups, each with
16 article traces, plus three separate native decision groups containing3/3/4
traces. Public mlflow.search_sessions verifies all15 exact memberships.

This was a one-off amendment through pinned MLflow3.18's native existing-ID
trace-info ingestion, after a consistent SQLite online backup and isolated
offline rehearsal on actual saved article/decision payloads. Each write copied
fresh original info, added only grouping metadata/tags, sent no spans and an
empty outgoing assessment list, and checked the same trace ID and full returned
content. This native merge also advances internal payload generations and queues
rollup rebuilding; it is not a general public metadata-patch API.

All2372 pilot span rows, all508319 assessment rows, all1468 run rows and their
metrics/parameters/tags, all other256578 trace-info rows and other experiments'
trace metadata/tags have identical before/after database fingerprints. Full
public representations of all202 pilot traces differ only by intended grouping
metadata/tags. A verification pass skips all202 with zero additional writes.
Independent review verified every mapping and the native merge's preservation
semantics. No model calls, assessment backfill, service/SDK/backend changes,
commit or push occurred. The unchanged code quality gates below still apply;
this amendment changes operational metadata and documentation only.

Evidence: evidence/trace-groups/existing-pilot.json. Exact mapping, original
snapshots and receipts remain local under build/trace-groups/saved-pilot/.
Consistent backup: /mlflow/backups/pilot-session-grouping-20261202T035117Z/mlflow.db
in the existing persistent Docker volume.

## 2026-12-02: native MLflow trace sessions

Future traced comparison runs now group actual decision-model calls separately
from selection/dev evaluation batches and final heldout/test evaluation. The
existing MLflowCallback also receives native DSPy callbacks after autologging;
it annotates active root traces with public update_current_trace session IDs,
role/split and sampler/trial tags, plus optimization_run_id metadata. Native
Evaluate call/program identity identifies evaluated roots. Native selector
Predict calls require typed DecisionEvidence and a native decision LM. Nested
spans and unrelated roots cannot overwrite the enclosing trace identity.

Session paths are unique to each optimization, with trial-N/decisions and
trial-N/selection leaves and one final heldout leaf. Grouping state clears on
evaluation/stage/run completion and errors. Caller context and callbacks are
restored. Flat MLflow runs, scores, references, probabilities, task/decision
inputs and native autologging are unchanged. No wrapper spans, logger, core
API, SDK/backend/UI/service change, dependency change or model rerun was added.

The initial callback amendment affected future traces only. Its read-only
baseline verified all912 prior campaign
records, all15 pilot records, all9 pilot scores/choice maps and the old170 source
hashes remain unchanged after the already-authorized interruption. No historical
assessment, trace payload or experiment was modified by that callback amendment.
The subsequent pilot-only metadata grouping request is recorded above.

Final offline validation against frozen final sources:

- Python3.12.14 and3.13.18: 974 tests each; 99.38289% statements, 96.65738%
  branches, minimum substantive-module statements91.66667%, zero excluded lines.
- Native SQLite integration retrieves exactly nine two-article evaluation
  sessions and two two-decision sessions through public mlflow.search_sessions,
  verifying exact membership, native metadata, root-only classification,
  reference answers, probabilities and caller session restoration. Disabled
  tracing creates no grouped traces; failure/lifecycle tests clear retained state.
- All14 MLflow integration/callback tests and four focused independent reviewer
  cases pass. Independent source review found no blocking issues.
- Ruff/format/types/offline lock/eight hooks, all eight cookbook collections,
  strict HTML and23 doctests, six canonical lessons and the offline benchmark
  pass on both interpreters. The real Git index is unchanged.
- Nine sdist/wheel source audits and installed cookbook/native-client checks pass
  using existing pinned third-party dependencies read-only, without new bootstrap.

Results: evidence/trace-groups/{quality,artifacts,installed,docs,isolation}.json;
commands/logs: build/trace-groups/. Existing generated output remains local.
No live inference, backfill, commit or push was performed for this amendment.

## 2026-12-02: typed decision-call middleware

Implemented in the isolated decision-middleware worktree. The benchmark's
native-trace-metrics checkout remains unchanged; no live model, service,
experiment, assessment, dependency, credential, Git commit or push was involved.

DecisionSampler replaces context= and history= outright with ordered typed
middleware. Each choice owns a fresh native Predict and structured
DecisionEvidence; detached DecisionContext snapshots expose optimizer facts.
Validation before the first stage and after every stage protects the native LM,
nominal contract, eligible IDs/direct dependencies, decision identity and exact
input/output types. Invalid/nonfinite evidence, missing question wording and
oversized preparation stop before later summarization or native inference.
DSPy's DecisionAdapter, transport, probabilities, caching and tracing are reused.
Top-level exports and all package versions/pins remain unchanged at 0.2.0rc3.

The core decision submodule packages ContractContext, ObjectiveContext,
TrialHistory, TaskContext, ContractExamples, TrialObservations,
ImplementationContext, ImplementationCode and optional SummarizeEvidence.
ImplementationCode reads eligible registered class definitions without
construction, caches static source and reports missing/truncated text. Authored
bound variants compose with source in either order. Summarization requires an
explicit caller-owned generative LM and retains original evidence. There is no
automatic log query, dataset load, hidden evaluation or new pipeline engine.

BoolQ and the AG News comparison use the new interface. AG News explicitly
supplies metric semantics, task/architecture descriptions and actual bound
prompts, with typed opt-in selection examples, observations, mistakes and code.
Native plans record the ordered middleware and evidence settings. Bounded
feedback reuses existing selection metric calls and shares the score's exact
label normalization; its collector is cleared before heldout assessment. The
39 configurations, initialization, native caches, evaluation and MLflow remain.
Changed preparation is a new experimental condition, not a rewrite of old runs.

Final offline checks against frozen final sources, reusing pinned third-party
installations read-only:

- Python 3.12.14 and 3.13.18: 972 tests each. Statement coverage 99.37411%,
  branch coverage 96.60057%, minimum substantive module statements 91.66667%;
  zero excluded lines and unchanged independent coverage thresholds.
- Ruff lint/format, configured typing, offline lock check and all eight hooks
  pass. Hooks used an isolated index; the real Git index is unchanged.
- All eight cookbook-local collections, strict Sphinx HTML, 23 doctests, all
  six canonical lessons and the native offline synthetic benchmark pass on
  both interpreters. Rendered local links/anchors and downloadable sources pass.
- Nine sdists/wheels match current runtime sources. Installed cookbook checks,
  native-only guard and an additional installed middleware/source/build/replay
  exercise pass outside the checkout with sockets blocked. This reuses existing
  third-party dependencies; it is not a fresh dependency bootstrap.
- Independent source review and 119 focused reviewer tests pass after fixing
  NaN serialization, bounds/question validation before optional summary calls,
  and feedback normalization. Core regressions pass on both Python versions.

The initial concurrent pre-freeze broad run passed 963 tests but overlapped
source and regression-test amendments; its per-module coverage gate failed.
A package audit also detected source changes during its first
build. Both gates were rerun after freezing sources and passed without changing
thresholds, exclusions or artifact checks. Upstream Optuna experimental and
SQLAlchemy deprecation warnings remain; no compatibility implementation is kept.

Concise results are in evidence/decision-middleware/{quality,artifacts,installed,
docs,isolation}.json. Commands/logs and the additional installed exercise are
under build/decision-middleware/. External link checking was not run. The user
subsequently authorized a code/documentation checkpoint; generated validation
outputs remain local and are excluded from that checkpoint. The active campaign
continues using its frozen earlier sources, without this new middleware.

## 2026-11-30: future native MLflow trace metric startup fix

Implemented only in the isolated native-trace-metrics worktree. The live
reference-answer-traces study's 170 frozen Python hashes remain unchanged.
The user declined backfill: no existing trace, assessment or run was changed,
and no model was rerun or service restarted.

The explicit cookbook study script sets native
MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false before the first trace, only for an
explicitly executed run with MLflow tracing enabled. Native DSPy autologging
still records article feedback; no additional logger/metric callback or SDK,
backend, dependency, Compose or core change was added. This is startup setup:
MLflow caches the flag when its exporter initializes. Use a fresh script process;
custom Python callers set the native flag before their first trace. Inspection
and MLflow-disabled/tracing-disabled runs leave the environment setting alone.

Regression: a fresh offline subprocess runs the actual script against native
Evaluate/autolog/SQLite with all sockets blocked and ambient async=true. All 60
fast article traces receive exactly one correct metric; aggregate accuracy stays
100%. Eight focused tests pass. Independent source and final evidence review
found no issues; all 170 live Python hashes were independently rechecked.

Final checks, using existing pinned third-party environments read-only:

- Python 3.12 and 3.13: 893 tests each; 99.40755% statements, 96.63462% branches,
  minimum substantive-module statements 91.66667%, zero excluded lines.
- Ruff/format/types/lock and all eight hooks pass; the real Git index is unchanged.
  The initial whitespace gate caught an extra blank line at PLAN.md EOF; after
  correcting that document, only the affected static gates were rerun and passed.
- Strict API/docs, 21 doctests, five canonical lessons and native offline benchmark
  pass on both interpreters. Each rendered site has 33 pages and 2330 verified
  local links/anchors, no broken links, and exact downloadable source payloads.
- Nine sdists/wheels match runtime sources; own-wheel cookbook checks and native
  decision-only guards pass outside the checkout. No new dependency bootstrap.
- Concise records: evidence/native-trace-metrics/{quality,isolation,artifacts,docs}.json;
  commands/logs: build/native-trace-metrics/. External link checking was not run.

No backfill, live inference, dataset request, credential read, experiment mutation,
upgrade, staging of the real index, commit or push was performed for this fix.

## 2026-11-30: explicit cookbook cache setup and larger local study started

Added the ordinary cookbook study.py application script. Its typed script
settings select a JSON ComparisonSettings file and native cache directory, with
an explicit --run required regardless of JSON run=true or ambient RUN values.
Inspection/list/help configure no cache and load no task data. Execution visibly
calls native dspy.configure_cache(memory=True,disk=True,disk_cache_dir=...) once,
then the unchanged execute function. Generic execute and the four-export core
remain cache-neutral. No custom cache/key/module/score layer or optimizer facade
was introduced. Public docs show both LM cache booleans, the script source and
its native setup, plus frozen data_loader injection for the exact cohort.

Five meaningful offline tests cover inspection gating, ambient/JSON execution
isolation, validation-before-resources, real native disk+memory setup under
pytest's temporary directory with explicit close, full mocked-provider campaign
execution and CLI help. Focused typing/style passed. An initial full check caught
one signature formatting issue; formatting was corrected and the complete final
gates rerun against the final source, without relaxing any rule. Final G14 passes
on Python3.12/3.13:890tests each,242comparison-local cases,99.43820%statement and
96.78457%branch, minmodule91.66667%, zero exclusions. Ruff/format/typing/lock/eight
hooks (real index unchanged), API/strict HTML/21doctests, five canonical lessons/
native offline benchmark,33pages/2330local links+anchors per version with no
broken targets, source/Compose/Dockerfile downloads all pass. Nine sdists/wheels
match final runtime source; installed module/CLI/guard checks and installed
study--help outside checkout with sockets blocked pass. Existing pinned native
third-party dependencies were reused read-only, not freshly bootstrapped;
external link checking was intentionally offline. Independent final source,
launcher, G14/artifact and frozen-preparation review passes without findings.

On the user's explicit resume instruction, launched the larger study at19:51
Sydney time through that same cookbook main with an application-owned frozen
data_loader. Protocol:200balanced selection articles,400balanced heldout articles,
39native attempted trials per sampler/seed, seeds7/17/27, Random/TPE/DecisionSampler,
no target and no deduplication. Task cache on, decision cache off, one fresh
campaign-specific native disk/memory namespace shared across all nine searches.
The100independent calibration rows remain reserved and were not evaluated; prior
trace analysis established behavioral variety but is not a power calculation.
All700frozen row hashes remain unchanged, and170Pythonfiles are snapshotted.

Preflight verified the same installed local qwen2.5:3b/tev1:0.8b weight digests,
exact task/decision origins, frozen plan/data/source hashes and healthy local
MLflow. The controller permits only loopback5000/11434 sockets (connect and
connect_ex) and exact native inference paths/model IDs, with no dataset/price/
catalog requests or credential/dotenv sources. It asserts the imported script
comes from this worktree. An initial preparation shell lacked PYTHONPATH and
resolved the old editable package; validation rejected it before any resource or
model call. Preparation and launch were rerun with explicit worktree imports and
the source assertion, using the tested implementation.

Active process session91625, PythonPIDs54972/54912, MLflowexperiment4:
AG News sampler comparison -200 selection -400 heldout -native cache.
Output evidence/local-ag-news-deeper-cached-budget39; frozen settings/plan/data
reference/source snapshot evidence/explicit-study-preparation; launch logs and
request guard receipt build/explicit-study. At initial inspection25article traces
had25expected_answer references, all native provider responses were HTTP200,
and no failed trial was present. This is an active first trial, not a completed
comparison or performance advantage. Previous experiment run/status/params/
metrics/tags are snapshotted for preservation. No service/image change, cloud
inference, downloads, dependency upgrade, staging, commit or push performed.

## 2026-11-30: native DSPy cache settings pass through; model runs remain held

Completed the user's choice to use DSPy's provided request cache with ordinary
LM settings. ComparisonSettings defaults task.cache=True/decision.cache=False
and accepts either boolean independently. The existing native LM builders receive
the values unchanged. Typed plan conditions record the actual requested flags.
Deleted the cache prohibition, fixed-False plan schema, `_uncached` context and
import, and forced task/decision client flag mutations outright, without aliases.
The runner never configures, clears or replaces the caller's native global cache;
ordinary dspy.configure_cache remains the backend/directory configuration API.
No custom keys, module/subtree cache, stored-objective cache or new API was added.

Native evaluation, metrics, fresh program construction, actual-winner heldout,
trial counting and root reference annotations continue on cached responses.
Offline tests cover every native CLI/plan/client boolean combination, preservation
of caller-disabled cache and sentinel entries, shared evidence reuse across two
different native trial compositions, reuse across fresh studies/clients/programs
when only the proposal seed changes, and cache misses when the task-generation
seed changes. Real local MLflow integration retains root references on cached
calls. Tests use isolated native memory-only caches and blocked real provider/
dataset/dotenv I/O; the user's disk cache is not used by those tests.

Full offline G14 passes on Python3.12/3.13:885tests each,237comparison-local cases.
Coverage99.46507%statement/96.92557%branch on both, minimum substantive module
91.66667%, zero excluded lines and unchanged thresholds. Ruff/format/typing/lock,
all eight hooks (real index unchanged), strict docs/API/21doctests per version,
five lessons/native offline benchmark and rendered local-link/source downloads
pass. All nine sdists/wheels match current runtime source; installed module/CLI
and native guard checks pass outside checkout with existing pinned third-party
dependencies reused read-only, not fresh bootstrap. External links were not
checked offline. Full quality orchestration exits0 for this amendment. Evidence:
evidence/native-cache-pass and build/native-cache-pass.

Refreshed the prepared larger-data configuration under
evidence/deeper-sampler-native-cache-preparation with task cache on/decision off,
new destination names and the tested168Pythonsource hashes. The same immutable
700balanced/disjoint rows are referenced by verified hashes; no resampling or
outcomes informed this update. Earlier uncached preparations/results remain
unchanged and honestly labeled. The new execution state is still on_hold_by_user,
requires explicit resume, records zero live model calls and no queued restart.
Original stopped benchmark/source/experiments are preserved. No model/service
request, dependency upgrade, credential/dotenv read, staging, commit or push was
performed for this implementation. Independent final source/G14/profile review
passes with no actionable findings. Reviewer reconciled both raw coverage totals,
package hashes,168tested source hashes, original166source hashes and all three
unchanged partition hashes. The held execution state was verified explicitly.

## 2026-11-30: larger data prepared; live execution held for cache design

On explicit user request, stopped the original20/40-row benchmark. Its original
Python process IDs are no longer running. Preserved148completed MLflow trials,
their choices/scores, and the three completed first-seed searches. Closed only
its two still-running owned records as KILLED with an explanatory tag. Separate
interruption.json in its original output records the stop; completed runs and
the historical campaign checkpoint were not rewritten. The user subsequently
explicitly requested no further model run start until caching is sorted.

Prepared the new profile offline under evidence/deeper-sampler-preparation:
200selection articles(50/class),400heldout(100/class),100independent calibration
articles(25/class). All700rows match the existing pinned Arrow source, all
normalized inputs/IDs are distinct across partitions, and prior72pilot/selection/
heldout inputs are excluded. Settings retain39native attempts, seeds7/17/27,
TPEstartup5/history20/no target, the fixed39portfolio and identical task/decision
fingerprints. Class balance, IDs, row digests, source snapshot and six predeclared
calibration anchors are frozen. No dataset download, model call or new MLflow
experiment was made during preparation. Independent review passes. Larger data
improves score resolution to0.5pp/0.25pp, without a statistical-power guarantee.
Full volume would be70200selection+3600heldout article evaluations, each1–3task
calls; three sampler seeds remain exploratory.

A read-only audit of existing first-seed MLflow traces found31distinct visited
configurations,10prediction vectors and5/20articles with disagreement across
2340article traces/117trials. No repeat-response variation was observed for the
same configuration on those20articles. Thus tied scores did not imply identical
behavior. This audit made zero model requests.

An offline native DSPy cache probe, with all live sockets blocked and native
transport replaced only by the existing trusted provider fixture, shows mocked
provider calls2(first evidence/classifier),1(different classifier/shared evidence),
0(repeat original composition with fresh client/program),2(changed task seed).
Native request caching therefore already supports the expensive partial reuse.
Prepared data, existing audit and probe receipts are in the new evidence folder.
No production source/API/cache policy was changed; all168Pythonsource hashes still
match the preceding874-test G14 validation. Future execution stays ON HOLD until
the cache policy is agreed and implemented; no automatic restart is scheduled.

## 2026-11-30: native reference answers and verified backfill

Future-run implementation lives in the isolated managed worktree
C:/Users/david/.codex/worktrees/reference-answer-traces/dspy-structure on
codex/reference-answer-traces. The active benchmark's original checkout was not
edited: all166frozenPythonhashes remain exact, and the same process IDs48672/50648
continue receiving local HTTP200responses. The worktree copied the prior pending
code/config/docs changes; no preceding work was reset or discarded.

Added ReferenceAnswerCallback through native DSPy evaluation hooks, registered
only after native MLflow autologging when tracing is enabled. Exact evaluation
parent callID/program identity and context/question associate a bounded devset
queue with each article root span. Native expected_answer annotations carry the
reference category, CODE devset source and optional exact exampleID. Gold labels
never become task/selector inputs or intermediate notes targets. State clears on
evaluation completion/errors, and annotation failures follow native DSPy callback
warnings. Native autologging, flat trial layout, scores, core APIs, dependency
pins, SDK/backend and the deployed UI remain unchanged.

Backfill used only native MLflow expectation APIs, exact article inputs and72
rows read directly from existing pinned local Arrow files. Frozen20selection/
40heldout hashes and12pilot-row fingerprint were verified. Only terminal article
root traces from the three intended experiments were eligible; selector traces
were excluded and unknown/mismatched articles would fail. The first finite plan
added3262annotations (72pilot,387oldtarget,2803currentbudget). A catch-up plan
through2026-11-30 18:13:01 Sydney time verified all3262existing annotations were
skipped and added123new current-budget traces, exactly3385total. Journals have
unique assessment/trace IDs; refreshed IDs are disjoint from the original set.
All3385original trace payload hashes and completed-run snapshots were preserved.
Network guard allowed only local MLflow port5000; model ports were blocked, with
zero backfill model requests. No model rerun, benchmark interruption, experiment
restart or service/container change occurred. Later traces created by the still
running original process retain its original callback setup and are outside this
finite backfill cutoff. New processes in this worktree use the added callback.

Full offline validation:874tests pass on each Python3.12/3.13 interpreter;
226comparison-local cases collect independently. Coverage is99.40569%statement,
96.64537%branch, minimum substantive module91.66667%, zeroexcludedlines; the new
callback module has100%statement coverage. API/strict HTML/21doctests per version,
five canonical lessons/native offline benchmark,33rendered pages/2326local links
per version, downloaded callback/source/Compose/Dockerfile byte checks all pass.
Nine sdists/wheels match source and installed-wheel checks pass outside checkout
using existing pinned third-party dependencies read-only, not fresh bootstrap.
External link checking was intentionally not run offline.

The initial static orchestration attempt used a temporary index that included a
growing operational journal and uv selected an empty isolated environment. It
failed; it is not reported as a successful process. Static checks were rerun with
outputs excluded and the existing pinned environment selected explicitly. All
Ruff/format/typing/lock/eight hooks pass; real index unchanged. Both full interpreter
futures completed their own gates successfully; quality.json reconciles them
with the corrected static rerun. No product test/style/config thresholds changed.

Independent final source/G14/ops review passes with no actionable findings.
Reviewer independently reconciled both coverage totals, artifact hashes, all
journals/set differences, idempotency/preservation receipts, and both the new168
and original166source snapshots. Evidence is under evidence/reference-answers;
operational scripts, logs and the code-only integration patch are under
build/reference-answers. Source/data/output reports are uncommitted; no staging,
commit, push, cloud inference, downloads, credentials/dotenv reads or dependency
upgrades were performed for this task.

## 2026-11-30: optional target and flat MLflow amendment

Implemented the user's forward-only replacement of mandatory target stopping and
hierarchical MLflow records. Execution accepts target_percent=None and consumes
the native attempted-trial budget (default39) unless the configured error policy
stops it. Repeated configurations, failures and pruning still count. A supplied
target retains first-hit early stopping. Targetless run/trial claims are null,
quality summaries remain available, attainment rows are omitted, and policy
summaries reject mixed target settings. Plan/campaign schema is3, with no fallback.

MLflow records for trials, assessments and optimization summaries are flat.
Sampler/seed/order are parameters, plus trial_number for trial records. Public
create_run followed by activation of the existing ID preserves native active
scopes for traces and additional callbacks without adding parentRunId tags.
Caller-owned runs and error cleanup are preserved. Core APIs, dependencies,
lockfile, backend, SDK and the deployed upstream UI backport are unchanged.

Validation in evidence/optional-target-flat-mlflow and its scratch build folder:
865 offline tests pass on Python3.12 and3.13;217 comparison-local cases collect
independently. Both interpreters measure99.39854% statement and96.59091% branch
coverage, minimum substantive-module statement91.66667%, with zero excluded lines
and unchanged thresholds. Ruff/format/ty/lock/eight hooks pass; real index unchanged.
API docs, strict HTML,21doctests, five canonical lessons and native offline
benchmark checks pass. Rendered checks cover33pages and2323local links/anchors
per interpreter plus matching source/Compose/Dockerfile downloads. Nine sdists
and wheels match current source; installed module/console/native-only guard
checks pass outside the checkout with network/dotenv blocked. These installed
checks reuse existing pinned third-party dependencies read-only, not a fresh
dependency bootstrap. Compose config validates with an explicit empty env file.
Independent source review and17 targeted checks found no actionable issues.
Final independent G14 reconciliation also passes: coverage was recalculated,
all nine wheel/sdist hashes checked, and the frozen166source hashes verified.

Preserved the old55% campaign without relabelling it: six searches completed
and hit70% on their first trial; the seventh search was interrupted during
heldout. Its two still-running owned MLflow records were marked KILLED with the
protocol-change reason. Completed records, historical campaign/plan and outputs
were not rewritten; interruption.json records the changed protocol separately.

The newly authorized local campaign was launched at14:42 Sydney time, with
39 native attempts per sampler and seeds7/17/27 (351 planned trials), no target,
20selection/40heldout rows and the prepared fixed models/settings. New frozen
settings/plan/source hashes: evidence/local-ag-news-budget39-preparation.
New output: evidence/local-ag-news-budget39. MLflow experiment3 is separate from
the preserved earlier experiments and uses flat records. Preflight verifies the
same cached dataset hashes/revision and installed local Qwen/Tev weight digests;
request guards allow only loopback Ollama/MLflow and exact native endpoints.
This campaign is RUNNING, not completed or evidence of sampler superiority.
The healthy existing MLflow container/volume were left unchanged. No cloud
inference, downloads, credentials/dotenv reads, staging, commit or push performed.
All outputs remain uncommitted as requested.

## 2026-11-30: authorized upstream MLflow chat UI fix deployed

Applied the explicitly requested UI-only fix27909 to the local Docker service.
The image builds the pinned MLflow3.18 release frontend with only the two exact
upstream parser/test files overlaid, runs all36 upstream rendering tests, and
copies only the successful production static build into the exact previous
official runtime image. No Python/backend install, SDK change, custom logging
callback or span processor was added; native DSPy autologging is unchanged.

The original service stayed live until its replacement was tested. A SQLite-safe
database/artifact backup is retained locally. Reusing the same Compose project/
named volume preserves all71 table contents,2 experiments,10 runs and16 artifact
hashes. All1,315 backend Python hashes and91 package versions match; all146
validated application Python sources are unchanged. The host SDK remains3.18.0.
The local service is healthy and remains available on its previous loopback port.

Verified in the user's existing Edge window: after hard-refreshing the original
recorded trace, its model span renders System/User/Assistant in Pretty mode and
shows the original assistant JSON. Stored records are unchanged; no re-logging,
model call or benchmark execution was needed. A cropped proof is retained.

Both Python3.12/3.13 again pass all849 offline cases and unchanged coverage gates
(99.3620% statements/96.3934% branches/minimum91.6667%, zero exclusions). All eight
hooks, Ruff/format/types/lock, strict HTML,21doctests, API/examples/discovery and
the synthetic CI smoke pass. Source/Compose/Dockerfile download links validate.
Independent source review found no actionable issue. The container's36 upstream
tests and successful production build cover the changed frontend. Build-only
dependencies were downloaded in isolation; Python dependency pins/versions and
the backend/SDK were not upgraded. No credentials/dotenv, dataset, model call,
new commit/push or publication was involved. See
[UI backport evidence](evidence/mlflow-ui-fix/README.md).

## 2026-11-30: authorized MLflow service and independent local pilot

The user explicitly requested a local MLflow Docker service and approved an
independent local pilot before the full sampler comparison. Pulled the pinned
MLflow3.18.0 image and started the existing opt-in Compose service. Health/UI
return successfully; the UI binds127.0.0.1:5000 and metadata/artifacts persist in
the named volume. The service remains running for viewing experiments.

Installed qwen2.5:3b task and tev1:0.8b native decision models completed six fixed
configurations on twelve balanced cached AG News train articles, independent
from the candidate twenty selection/forty heldout comparison rows. Both direct
recipes scored7/12; both evidence and both reviewed recipes scored6/12. All144
task and3 native decision requests in the successful attempt returned HTTP200.
The native decision check selected/built a program without an evaluated trial
or scored history. MLflow stores exact choices, all six scores and native task/
decision traces; seven current child runs finished. All inference stayed local.

The recorded calibration rule yields55% as a candidate engineering target. One
answer is8.33points on this pilot; six of39 configurations and only two observed
scores provide limited variation. This establishes no sampler advantage or
statistical power, and target reachability on the separate comparison rows is
unverified. A typed three-seed/20-trial/20-selection/40-heldout comparison plan is
prepared, with five TPE startup trials and fresh samplers. It has not been run.

The initial attempt failed before classification because MLflow printed Unicode
to redirected Windows cp1252 output. Its three native requests and failed owned
runs are preserved; Python UTF-8 mode resolved the environment issue on rerun.
Across attempts,150 local inference requests occurred. All146 validated Python
sources remain unchanged. No model/dataset download, dependency/version/API
change, credential/dotenv read, cloud inference, commit or push occurred. The
explicitly authorized new Docker image pull/start and live local pilot supersede
earlier offline-only limits for these actions alone. See
[pilot evidence](evidence/local-ag-news-pilot-utf8/README.md).

## 2026-11-30: trial-count runner and MLflow lifecycle logging

Replaced the active sampler-comparison timing protocol outright. Custom clocks,
wall-time limits, latency/usage/cost accounting and timing report fields are
deleted, without aliases, deprecation or compatibility readers. Reports count
all native attempted trials through the first target, retain null nonhits and
best scores by trial, and assess the actual selected winner separately. AG News's
39 configurations, identical native sampler choices and initialization remain.

Six typed runner hooks support one ordinary MLflow callback. Starts run in order;
ends unwind in reverse so extra application metrics stay in their logging scope.
Native DSPy autologging captures task and decision traces under trial runs, while
the callback records objective scores, exact choices and winner/heldout outcomes.
Evaluation preserves existing tracing callbacks. Callback failures stop the run,
cleanup preserves primary errors, and pending traces flush before restoring the
caller's logging configuration. No optimizer or tracking framework was added.

MLflow3.18.0 is the cookbook's optional SDK extra; the required compatible
cachetools7.3.5 lock pin is unconditional. No alternate old pin is retained.
DSPy3.5.0/Optuna5.1.0/NumPy2.5.5 and all nine rc3 package versions are unchanged.
The opt-in Compose profile uses a pinned official image, persistent SQLite/
artifacts and a loopback-only UI port. Config validation used an explicit empty
environment file; no image pull or service start was performed.

Both Python3.12.14 and3.13.18 pass all **849 offline tests**, including201
sampler-comparison cases. Python3.13 treats ResourceWarning as an error. Coverage
is **3,115/3,135 statements (99.3620%)**, **588/610 branches (96.3934%)**,
minimum substantive module **91.6667%**, with zero excluded lines and unchanged
thresholds. Package-local collections total621 plus228 root cases. Real local
MLflow tests verify scores, choices, task/native-decision trace linkage, extra
callback metric scopes, caller restoration and error cleanup with mocked models.

Ruff/format, configured typing, offline lock check and all eight hooks pass.
Strict HTML,21 doctests, API checks, five canonical lessons and the synthetic CI
benchmark smoke pass on both interpreters. Each site has33 pages,2,322 checked
local links, nine source-matching Python downloads and matching Compose content.
Nine source/wheel pairs match runtime source; guarded installed cookbook checks,
all39 comparison constructions and the native-only client guard pass. Installed
checks reuse the locked third-party environment read-only, not fresh bootstrapping.
Independent final review found no remaining actionable issues after fixing two
callback-error cases. Expected upstream warnings remain visible.

Historical evidence and preceding core source are preserved; the real Git index
is unchanged. No new live model/dataset/credential/remote-tracking request, cloud
inference, container startup, commit/push/tag/publication or remote CI occurred.
Compose runtime and real sampler efficiency remain untested by this amendment.
See [runner-callback evidence](evidence/runner-callbacks/README.md).

## 2026-11-30: explicitly authorized live local smoke passed

After the native-only correction, the user explicitly authorized local Ollama
inspection and a bounded live execution smoke, then explicitly requested pulling
tev1:0.8b. Earlier offline-only restrictions remain historical for the preceding
amendment; this authorization covers these completed local actions, not a full
benchmark, additional downloads, cloud inference, upgrades or commit/push.

Ollama0.40.18 required no image update for the native API. The existing local
qwen2.5:3b task model and downloaded tev1:0.8b native decision model completed one
trial each for Random, TPE and DecisionSampler, with two authored selection
snippets and one distinct assessment snippet. All21 local inference requests
returned HTTP200:18 task requests and3 native System One requests. All9 final
categories were valid. The decision sampler selected and constructed a root and
two nested children from actual native probability evidence.

The smoke took69.37seconds after the download. Decision selector work8.60seconds
was included in its21.53seconds of search time; these uncontrolled single-run
timings establish no comparative advantage. TPE remained in startup, semantic
history was empty, and only the sampled evidence/classification branch was
exercised. No dataset download or real benchmark campaign occurred.

The driver restricted inference endpoints/model IDs and rejected nonlocal socket
connections. An incidental SDK public-metadata refresh was blocked and used the
bundled snapshot; no remote inference occurred. No cloud model, real credential/
dotenv read, source/version/dependency/image change, commit/push or remote CI was
used. Active runtime/test/example/script files match the preceding835-test
offline snapshot. See [live smoke evidence](evidence/live-local-smoke/README.md)
for exact reports, identities, request counts, controls and limits.

## 2026-11-30: native decision-model contract correction

Corrected the core contract and active cookbook configuration after the user
identified that chat-generated probability numbers had been accepted alongside
native decision distributions. Earlier tests explicitly allowed that chat route;
their passing results did not establish the intended native-only contract.
Historical artifacts/outcomes below remain unchanged and are labelled in active
guides. No native decision-model efficiency result is claimed from those runs.

DecisionSampler now requires a DSPy BaseLM whose supports_decision_requests is
exactly True, rejects chat/non-True capabilities before requests, and uses native
DSPy Choice translation without a local chat-adapter context. Malformed native
evidence fails without fallback. Separate DecisionLMSettings/build_decision_lm
use the pinned System One dialect with explicit service origins and raw model
IDs; task settings/builders remain chat. Generation controls, chat-selector
configuration/catalog helpers and corresponding acceptance tests were removed.
Decision execution requires an explicit nonplaceholder model. Native HTTP
408/504 follow the declared provider-failure policy; malformed response errors
propagate. Active examples, reports and docs describe this separation.

Both Python 3.12.14 and 3.13.18 pass **835 offline tests**; 3.13 treats
ResourceWarning as an error. Coverage is **3,099/3,114 statements (99.5183%)**,
**567/584 branches (97.0890%)**, minimum substantive module **91.6667%**,
with zero excluded lines and unchanged thresholds. Root collection is 228 and
eight cookbook-local collections total 607, matching aggregate execution.
The seven expected native Optuna experimental warnings remain visible.

Ruff lint/format, configured typing, offline lock validation and all eight hooks
pass. Strict HTML, all 21 doctests, API documentation checks, five canonical
lessons and the synthetic benchmark smoke pass on both interpreters. Each site
has 33 pages, 1,486 checked local links and nine source-matching Python downloads.
Nine rc3 source/wheel pairs were rebuilt and matched against runtime source;
guarded installed cookbook checks, all 39 comparison constructions and the
installed native-only sampler guard pass outside the checkout. Installed checks
reuse unchanged pinned third-party packages read-only, not a fresh bootstrap.

Independent integrated review found and resolved timeout classification, stale
package metadata and stale recipe README commands; final review found no
remaining actionable issues. One initial large-file hook exited without a
diagnostic; its identical isolated rerun and the full hook rerun passed without
changing limits. An initial sdist-to-wheel build hit Windows path length; shorter
scratch extraction paths resolved it without application/source changes.
See [native-decision evidence](evidence/native-decision-only/README.md).

All preceding unstaged sampler-comparison work is preserved. Versions remain
0.2.0rc3; no dependency upgrade, live model/service call, credential/real dotenv
read, dataset/catalog/pricing request, commit/push/tag/publication or remote CI
run occurred. Local Ollama installation compatibility and real sampler
performance remain untested. The user's real Git index was preserved.

## 2026-11-30: AG News sampler-comparison cookbook — offline verified

The new additive application is implemented on clean committed base16f802e.
Existing core APIs/eight versions remain0.2.0rc3; one new workspace distribution
uses the same prerelease. AG News owns a separate fixed39-configuration portfolio
without changing its basic five-configuration recipe. Native Random/grouped
multivariate TPE/DecisionSampler share fixed data/task settings and paired seed
blocks. Typed plans/reports include decision/setup overhead through native
completion, nullable unknown usage/cost, failed work/late targets/overruns,
all-run attainment and separate actual-winner heldout assessment.

Default inspection creates no clients or external data. Both Python3.12.14 and
Python3.13.18 pass 869 offline tests, including 183 local experiment tests and
46 new task-portfolio tests. Coverage is 99.6193% statements /97.5% branches,
minimum substantive module91.6667%, with zero excluded lines across 54 measured
runtime files. Native HTTP-boundary tests cover setup/selector/evaluation timing,
inclusive and late targets, callback bookkeeping overruns, native failures/retries,
nullable usage/cost, paired initialization/caches and heldout isolation. Offline
accounting tests establish no semantic search-efficiency or wall-clock advantage.

Strict fresh HTML builds and 21 doctest blocks pass on both interpreters; each
site passes 2,312 local target/anchor checks across 33 HTML pages, with eight
downloadable sources matching. All five progressive lessons and the matching
offline benchmark smoke command pass on both. Cookbook-local collection totals
645 tests in eight packages, plus 224 root cases. Ruff/format (146 files),
configured typing and unchanged coverage thresholds pass. All eight pre-commit
hooks use a temporary index; the real index remains empty. Final independent
review and artifact reconciliation found no remaining required work; its earlier
deadline-label finding was fixed and directly tested before the full suite.

Four affected distributions were rebuilt through sdists; five unchanged rc3
archive pairs were reused and rechecked against current source bytes. All nine
runtime payloads match source and versions remain 0.2.0rc3. Installed module/console
help and inspection plus all 39 FixedTrial constructions pass outside the checkout
with network/dotenv/model-client creation blocked. Installed checks reuse the
unchanged pinned third-party installation read-only; they are not a fresh
third-party bootstrap. The reusable installed-cookbook checker also includes the
new application; all seven runnable cookbook module/console/default inspections
and task-reference/39-comparison constructions pass outside the checkout.
See [sampler-comparison evidence](evidence/sampler-comparison/README.md)
for commands, reports, hashes, review and scope qualifications.

No live pilot/model call, credential/dotenv read, dataset/catalog/pricing request,
paid experiment, dependency upgrade or remote CI run occurred. Target reachability,
score spread, sample sizes and real provider costs/response stability remain for
a future separately authorized pilot. This new work is intentionally unstaged and
uncommitted on main at16f802e; commit/push/tag/publication is not authorized.
Earlier checkpoint and delivery evidence below remains historical and unchanged.

## Subsequent delivery authorization

After completing the rc3 implementation and learning-route checks, the user
explicitly authorized committing and pushing the complete combined checkpoint.
Earlier sections and evidence preserve their measured pre-commit state; they are
not claims about subsequent Git delivery. The release remains 0.2.0rc3. No tag or
package/release publication is requested. Staged review, sensitive-data scan,
commit hooks, remote-ref verification and triggered CI are reported in the
delivery chat and GitHub check records, without rewriting historical results.

## 2026-11-29: constructor/dependency learning progression — documentation only

Reorganized the existing learning route without runtime/API/example-source,
metadata/lock or version changes. The current version remains 0.2.0rc3. Readers
start with a no-settings leaf, then explicit constants/closures/root arguments,
selected child injection, parent-derived values and heterogeneous adapter
specialisation. Named lazy resources, multiple same-type instances and explicit
application ownership follow. The native objective/winner/replay workflow comes
after construction; semantic sampling is optional and cookbook apps are separate.
README/landing/EXAMPLES follow that order. Detailed rules moved to reference
anchors and short source excerpts replaced full registry dumps.

Both Python3.12.14 and Python3.13.18 pass fresh strict HTML over 26 sources,
20 executable doctest blocks, all five fresh-process lessons, the four-export/
23-parameter API check and the guarded README example. Each rendered site passes
1,402 local target/anchor checks across 32 HTML pages; all five downloadable
lessons match source. No external network link checker was run. Ruff/format
(132 files), configured ty and all eight hooks pass. Hooks used a temporary
index; the real index is unchanged. Independent readability/technical review
found no actionable issues.

All 121 protected source/metadata/governing hashes match the pre-edit baseline.
The unchanged 640-test/library-coverage/wheel campaign was not repeated for this
documentation-only request; earlier results below retain their original measured
meaning. See [focused documentation evidence](evidence/docs-progression/README.md)
for exact commands, results and limitations. No live model/database call,
credential/dotenv read, dataset download, dependency upgrade, commit/push/tag or
publication occurred; previous authorized work and historical evidence remain.

## 2026-11-29: 0.2.0rc3 named lazy shared dependencies

The user-authorized extension is implemented on the preserved unstaged rc2 tree.
Registry.dependency(Type, id=...) declares named ordinary-class targets; the same
Registry.adapter enrolls Build-only providers. Build.shared(type_or_id) memoizes
isinstance-validated values by canonical ID for one build. Multiple names of one
type stay distinct; unique dependency-type shorthand honors explicit IDs, with
global component/dependency collision and kind checks. All eight manifests,
internal pins, lock and rebuilt/installed project versions are 0.2.0rc3.

Structural choices remain nested and complete before construction. Providers run
only on demand, may request other shared targets and cannot consume structural
child slots. Private build-local values/failures/cycle paths never live on the
Registry or in automatic trial metadata. Errors are memoized without retry;
cycles fail with their path, including when provider code catches an inner cycle.
Both provider/module frames expire. Trials/replay/nested and independent
concurrent builds get separate caches. No root argument injection, ancestor
scopes, hoisting, provider overrides, global/contextvar store or runtime wrapper
was added. All factory/legacy structural removals remain enforced.

Provider settings, cleanup and serialization limitations remain application-owned.
The commented lesson uses fake pools and an explicit ExitStack to keep resources
open through inference and close them on successful/failed builds. New caches do
not promise fresh application-owned external instances or portable real pools.

| Gate | Actual rc3 evidence |
|---|---|
| G01 | Eight offline sdists/rebuilt wheels match all 47 final runtime Python files; installed rc3 project wheels pass outside-checkout module/console inspection and fifteen recipe references. An installed native probe verifies lazy identity/fresh replay/no extra choices and 169 unique applicable requirement edges with transitive local/http2 extras. Unchanged pinned dependencies are reused read-only, not fresh bootstrapping. |
| G02–G04 | Named same-type instances, exact/default IDs/kinds/ambiguity/collisions/freezing, lazy zero/one calls, sibling/grandchild identity, nested/concurrent/replay cache isolation, chains/cycles/caught failures, wrong types/missing adapters/binding failures, expiry and provider child prohibition have direct tests. Existing structural specificity/contracts/once-only selection remain covered. |
| G05–G09 | Native Random/TPE/semantic portfolios, trials/storage/Evaluate/costs/limits remain unchanged. A real native provider-boundary semantic test verifies no resource ID/value/configuration in automatic decision evidence or trial attrs and no extra selector call. |
| G10 | Fresh FixedTrial caches and native serializable-fixture save/load preserve intended aliasing. Actual winner retention and ordinary resource lifetime/persistence limits are explicit; no automatic close or resource-manager guarantee. |
| G11 | Both interpreters: five fresh-process lessons; four exports/23 documented parameters; strict HTML over 26 sources and all 17 doctest blocks pass with no warnings/failures. |
| G12 | Eleven exhaustive architectures and all sixty seeded policy/params/scores/cost rows match rc2. Ten mock runs, thirty metric calls per run, forty selector calls = forty mocked HTTP requests. Mechanics only; no live superiority claim. |
| G13 | 416 package-local cookbook cases on both interpreters match aggregate discovery. Existing explicit settings/endpoints/reports/portfolios need no resource refactor. Final independent source/artifact/evidence review found no actionable findings or remaining required work. |
| G14 | Python3.12.14: **640 passed, 85.94s**. Python3.13.18: **640 passed, 77.51s**, ResourceWarning errors. Both: **2,343/2,354 statements = 99.5327%**, **419/430 branches = 97.4419%**; minimum module statements **91.6667%**, 47 implementation files, zero excluded lines. Ruff/format (132 files), configured ty, lock/whitespace and all eight hooks pass with unchanged thresholds/exclusions. |

Fresh [dependency evidence](evidence/dependencies/README.md) retains exact commands,
both full measurements/JUnit/docs, artifact/installed checks, local collection,
benchmark equivalence and hooks. Forty-four dependency cases were added. The sole
core coverage miss remains the native ineligible-selection defensive guard, which
native trials reject first; no forced internal states or exclusions improve the
measurement. Historical rc2/rc1 reports below and prior evidence were preserved.

DSPy3.5.0/Optuna5.1.0/NumPy2.5.5/GEPA0.1.4 remain unchanged. Fresh third-party
bootstrapping remains a separate unverified environment check under the reviewed
bounded G01/G14 qualification. No live/paid calls, real dotenv/credential reads,
dataset downloads, dependency upgrades, untrusted generated code or remote CI
occurred. HEAD remains 126e1dc4e7069167070e3b064ff957b8b17c5847 on main. No real
index staging, commit/push/tag/publication occurred.

The final reviewer independently reconciled all 47 runtime bytes and 139 current
source files included in sdists, both full measurements, docs/hooks, all 169
active requirement edges with extras, and benchmark equivalence. Bounded G01/G14
are satisfied; fresh third-party bootstrapping remains an explicitly separate
unverified environment check. Final Git: main at the HEAD above, empty index,
79 modified tracked paths, 71 tracked deletions, 17 untracked entries. See
[final review](evidence/dependencies/final-review.md) and
[Git state](evidence/dependencies/git-state.json).

## 2026-11-29: 0.2.0rc2 declared dependencies and constructor adapters

The next user-authorized breaking replacement is implemented on top of the
preceding unstaged rc1 work; nothing was reset to HEAD. All eight workspace
versions/internal pins/lock and rebuilt/installed artifacts are `0.2.0rc2`.
HEAD remains `126e1dc4e7069167070e3b064ff957b8b17c5847`. No real-index staging,
commit, push, tag or publication occurred.

`Registry.register(Signature, ImplementationClass, children=...)` now declares
pre-existing class identities and fixed direct nominal dependencies.
`Registry.adapter(type_or_id, children=pattern)` supplies explicit constructors.
Default IDs use module + qualified name; type references resolve immediately to
actual canonical registered IDs, honoring explicit overrides. Unknown/ambiguous
types and ID/pattern collisions fail without automatic enrollment.

Contract fallbacks and exact implementation specialisations use componentwise
specificity; incomparable matching maxima fail regardless of enrollment order or
number of exact slots. Native trials choose parent, all direct child roots,
resolve its adapter, then recurse. Complete active selection/dispatch precedes
all application adapter/constructor calls. `Build.child(name, **kwargs)`
materialises an already-selected child once. All declared children must be
successfully consumed; unknown/repeated requests, caught failed-child attempts,
wrong exact return class/contract and invalid references fail explicitly.
Constructor/binding exceptions never retry fallback adapters.

The old factory registration and repeated child Signature argument are removed,
without compatibility overloads. Parent adapter variants share external parent
inputs while deriving completely different child argument shapes. The commented
Before/After lesson demonstrates Add/Subtract/FancyShift, explicit/default IDs,
type/string equivalence and native optimization/replay. No constructor recovery,
overlays, automatic argument filtering, graph scanner, persistent IR, execution
engine or extra adapter optimization variable exists. Private bounded selected
call records are discarded after native module construction.

| Gate | Actual evidence |
|---|---|
| G01 | Eight sdists/rebuilt wheels with exact final Python source bytes, no removed modules/stale pins; all eight rc2 project wheels installed/inspected outside checkout with network/dotenv blocked. Native pins and 173 applicable dependency requirements verified using unchanged dependencies read-only. Fresh third-party bootstrap remains a separate unverified environment check, not a failed current gate. |
| G02–G04 | Direct declarations/immutable snapshots, canonical IDs/ambiguity/collisions, partial fallback/exact dominance/incomparable errors, all-selection-before-constructors, heterogeneous parent-derived inputs, child once/unconsumed/caught failures/context expiry and strict return checks have positive/negative tests. |
| G05–G07 | Native Random/TPE/semantic portfolios/IDs/paths/initialization and native Trial/storage/history/observations verified. Jev/generative Choice provider boundaries mocked; separate BaseLM required; all probability/context failure paths and history ablation pass. |
| G08–G10 | Native Evaluate objectives, actual cost/failure observations, bounded selection, native replay/serialization/deployment and subsequent native prompt optimization pass. Actual evaluated winners remain distinct from initialization replay. |
| G11 | Four fresh-process lessons and API checks (four exports/twenty parameters) pass on both interpreters. Strict HTML: 24 sources, no warnings. Fourteen doctest blocks pass on both. All active factory consumers/docs/tooling are migrated. |
| G12 | Eleven exhaustive architectures and sixty seeded policy/seed/params/score rows exactly match the prior rc1 synthetic smoke. Ten runs, thirty metric calls per run, forty selector calls = forty mocked HTTP responses. This is mechanics/initialization evidence, not live model superiority. |
| G13 | 416 cookbook-local cases on both interpreters match aggregate discovery; root adds 173 core/native and seven historical-preservation cases. Cookbook settings/endpoints/reports/native lifecycle remain coherent. Final independent source/artifact/G14 review found no actionable findings or remaining required work. |
| G14 | Python3.12.14: **596 passed, 92.63s**. Python3.13.18: **596 passed, 83.11s**, ResourceWarning errors. Both: **2,277/2,288 statements = 99.5192%**, **397/408 branches = 97.3039%**; minimum module statements **91.6667%**, zero excluded lines. Ruff/format (130 files), configured ty, all eight hooks, lock and whitespace checks pass with unchanged thresholds/exclusions. |

Fresh reports and exact commands are in
[evidence/adapters](evidence/adapters/README.md): both full coverage JSON/gates,
JUnit/doctest/HTML evidence, package collection, archive/source audit, installed
wheel/dependency checks, mock benchmark/equivalence and pre-commit results.
Core remains four modules/four exports (628 lines including docstrings/comments).
No old API, factory shims or inference-time live registry/trial/sampler is attached
by this package. Builders are replaced by explicit constructor adapters; these
remain trusted application code, not behavioral proofs or sandboxes.

Installed-new-wheel validation reuses unchanged DSPy3.5.0/Optuna5.1.0/NumPy2.5.5
(and transitive GEPA0.1.4) through an explicit read-only dependency path. No fresh
third-party bootstrap or uv pip check success is claimed. No live/paid calls,
real credentials/dotenv reads, dataset downloads, shared dependency upgrades,
untrusted generated code execution or remote CI occurred. Historical tracked
artifacts and prior rc1 evidence/outcomes were not rewritten.

Final independent review reconciled all 47 measured implementation files, zero
coverage exclusions, all eight wheel payloads/hashes, benchmark equivalence,
documentation, package discovery and hooks. The qualified read-only dependency
reuse satisfies bounded G01; fresh third-party bootstrap is a separate unverified
environment check, not an unmet acceptance gate. Final Git state is `main` at the
HEAD above, empty real index, 79 modified tracked paths, 71 tracked deletions and
12 untracked entries; see [final review](evidence/adapters/final-review.md) and
[Git state](evidence/adapters/git-state.json).

### Subsequent obsolete API/runtime audit

The explicit post-implementation audit found no retained rc1 factory registration,
child-Signature overload, old structural runtime or compatibility shim. Core,
active consumers/docs/CI and all eight packaged/installed payloads were inspected.
Three isolated source/installed executable probes reject seven removed call
shapes, establish fifteen removed modules are nonimportable and twenty-three old
exports absent, and preserve supported fallback/specialisation behavior. All
47 runtime files and original archive hashes still match current source exactly.
An independent read-only consumer review found no actionable remnants.

Focused core/native/semantic suites passed 130 cases each on Python 3.12/3.13;
Ruff lint/format pass. No package/consumer/test source change was needed, so the
full G14/docs/build campaign was not repeated. Only audit evidence/status was
added; version and Git state above remain unchanged. Historical/removal references
and unrelated cookbook catalog/native facilities remain intentionally. See
[audit scope, exact outcomes and commands](evidence/adapters/post-implementation-audit.md).

## Earlier rc1 validation — historical checkpoint, not current API

The sections below retain the preceding replacement's actual results and earlier
0.1 history. They do not describe the current factory-free adapter API or rc2
validation numbers.

## 2026-11-29: 0.2.0rc1 breaking explicit-construction replacement

The user-authorized replacement is implemented in the current checkout, based on
HEAD `126e1dc4e7069167070e3b064ff957b8b17c5847`. All eight workspace libraries and
their internal pins/lock now declare `0.2.0rc1`. Nothing from this replacement
has been staged in the real index, committed, pushed, tagged or published.

The public API is `Registry`, `Build`, `TypedModule` and `DecisionSampler`.
Root signatures and explicit builders construct pre-existing strategies before
inference. Parents derive child inputs in ordinary Python; each selected builder
maps those inputs to its own heterogeneous class constructor. Runtime validation
checks exact selected declarations and the synchronous construction interface,
without graph scanning or claims of behavioral proof. Native Optuna owns
objectives/studies/trials/storage/sampling/replay values and DSPy owns evaluation
and execution. The semantic bridge reads native attributes/history through one
small JSON context callback.

Deleted the old optimizer, placeholders, automatic graph discovery/replacement,
state-copy/alias rewriting, constructor overlays/scopes, default/decorator
registry, source inference/legacy warnings, middleware/scoring/budget/session
frameworks and compatibility schemas. No aliases/shims remain. Core source is
four modules/476 lines including docstrings/comments, versus nineteen/4,222 at
the checkpoint. Progressive examples, all cookbook libraries/local tests, root
synthetic benchmark, docs, quality tooling and governing documents use the new
system. Historical measured reports and source snapshots are unchanged and
explicitly described as evidence for their original 0.1 implementation.

| Gate | Status and actual evidence |
|---|---|
| G01 | Offline source/wheel builds, eight new installed versions, exact payload/source bytes and 173 applicable dependency constraints verified. Fresh third-party bootstrap is qualified below. |
| G02–G04 | Explicit/lazy/frozen nominal portfolios; recursive conditional paths; inactive factories; fresh initialization; heterogeneous and parent-derived constructor mappings; expired contexts and contract/generic/conflict failures tested. |
| G05 | Native Random/TPE objectives use identical registered IDs/arguments; native storage/callbacks/FixedTrial exercised. |
| G06–G07 | Native Jev and generative Choice provider boundaries mocked; independent task/decision LMs, validated probability mass/labels, history/observations/context callback and ablation/failure tests pass. |
| G08–G09 | Real native Evaluate and native trial caps, explicit metric/task/selector observations and failure accounting tested. Core hard metric reservations were deliberately removed under the amendment; native limits do not promise hard cancellation or monetary caps. |
| G10 | Native replay, retained actual evaluated winner, fresh-process serialization and subsequent native DSPy optimization tested. Replay recreates initialization rather than evaluation-mutated state. |
| G11 | Four fresh-process lessons, four-export/eighteen-parameter API check, strict HTML and fourteen doctest blocks pass on both supported interpreters; breaking removals documented. |
| G12 | Offline mock smoke: eleven exhaustive references, ten runs/sixty trials across two seeds/five modes, thirty metric calls per run, forty selector requests = forty mocked HTTP responses. No performance-superiority claim. |
| G13 | All seven cookbook-local collections match 409 aggregate cases on both interpreters; root adds 130 core/native and seven historical-preservation cases. Settings/CliApp/endpoints/typed reports remain application-owned; independent review found and verified fixes for missing selector-LM fallback and hybrid nominal conflicts. |
| G14 | Both complete suites pass **546 tests**, no skips/failures. Both cover **2,059/2,070 statements = 99.4686%**, **351/362 branches = 96.9613%**; minimum module statements **91.6667%**. Ruff lint/format, configured ty, all eight pre-commit hooks, lock and whitespace checks pass. No thresholds/exclusions weakened. |

Final runs: Python 3.12.14, 82.12 seconds; Python 3.13.18, 73.28 seconds
(ResourceWarning treated as error). Strict fresh HTML has 23 Sphinx sources and
no Sphinx warnings. Full machine-readable coverage/gates/JUnit, doctest outputs,
package collection, archive/source audit, installed-wheel/dependency verification
and the new synthetic mock output are retained in
[evidence/replacement](evidence/replacement/README.md), with exact commands and
uncovered-path review. Local/CI operations match; local paths/data files preserve
existing environments and historical evidence. Local hooks used a temporary Git
index and verified the real index hash was unchanged.

**Environment qualification:** no fully fresh third-party dependency bootstrap
is claimed. Offline cache lacks several required native wheels, so that install
could not resolve without downloads. All eight new project wheels were installed
in an ignored isolated environment; their inspection/reference/console checks
passed outside the checkout with network/dotenv blocked, using the unchanged
pinned native dependency installation read-only through an explicit .pth path.
The runtime metadata checker validates all applicable requirements. uv pip check
does not include that external pool and is not claimed passing. Repeat a clean
dependency bootstrap in CI/a provisioned environment. Short temporary extraction
paths resolved Windows sdist-to-wheel path failures without source changes.

No live/paid model calls, real credentials/dotenv reads, dataset downloads,
dependency/environment upgrades, untrusted generated code execution or remote CI
run were performed. Builders/resources remain trusted application responsibilities;
TypedModule retains the extension base dependency. No implementation blocker
remains; the clean dependency bootstrap qualification above remains external.

## Historical 0.1 evidence — not current API or replacement validation

All sections below record the earlier implementation and its accepted scope at
that time. Current supported behavior and gates are the 0.2 documents and the
replacement report above. Historical success counts are not claims about 0.2.

## 2026-11-29: remote CI exposed a cache-dependent test fixture

For commit `b3ca2f9`, the remote Python docs workflow succeeded, but Quality failed
two decision-context tests on Python 3.13 (1,190 passed); fail-fast cancelled 3.12.
Both jobs passed package-local collection first. The tests patched
`Recipe.load_splits` but called the legacy runner with a task-name string, which
bypassed the patch and reached the real Hugging Face loader. A populated local
dataset cache hid that defect; clean CI's offline guard rejected it.

Corrected the test to pass an explicit recipe and extended the existing autouse
guard to reject any unmocked dataset load, regardless of cache state. The guard
reproduced both failures before the call correction. Both supported interpreters
then passed all 140 decision-package tests. LM provider boundaries remain mocked;
no runtime/constructor behavior, coverage threshold/exclusion or historical
artifact changed. No live/paid model calls or real dotenv reads occurred.
[CI fixture evidence](evidence/ci-offline-fixture-fix/README.md) distinguishes
the observed remote failure from local correction checks. The fix's automatic
remote workflows are verified after pushing; no manual deployment is requested.

## 2026-11-29: canonical cookbook layout follow-up readiness

The baseline checkpoint `ce305d01c2bd3082376b5d97ef7f680a656d411d` was committed,
pushed to `origin/main` and verified remotely before this follow-up began.
Removed the ten current `examples/cookbook` forwarding files and updated current
README/cookbook references to the real package imports and entry points. Historical
snapshots (including their original `examples/cookbook` paths), reports and
accurate history are preserved. The root synthetic benchmark and all core/runtime
and constructor behavior remain unchanged.

Verified the canonical `dspy_structure_cookbook.summarize` CLI, then regenerated
ten comparison and forty strategy rows from existing reports with socket/URL and
dotenv access blocked, writing to ignored build output. Strict HTML and all
362 doctests pass. The package-test migration below is included after its tested
handoff; both aggregate suites pass 1,192 tests with unchanged coverage gates.
The follow-up credential/offline audit found no real credentials or unmocked
provider calls; the final staged set is rescanned before commit. No real dotenv
read, live/paid model call, benchmark relocation or constructor refactor occurred.
See [layout cleanup evidence](evidence/cookbook-layout-cleanup/README.md).

## 2026-11-29: cookbook package test ownership and aggregate CI discovery

Each of the seven independently packaged cookbook libraries now owns its
component tests, local pytest configuration and pinned test dependency group.
Root pytest explicitly collects all seven suites alongside 767 unchanged core
cases and seven repository-wide historical preservation checks under
`tests/integration/`. Shared tests use local deterministic support instead of
importing core test modules; recipe suites require no sibling recipe test code.
The uv lock records test groups only, and CI verifies package-local collection
before the aggregate coverage run. README/development instructions describe both
ordinary commands; no custom test runner or runtime dependency was introduced.

All seven package-local runs pass (418 cases), exactly matching their aggregate
case set. Python 3.12.14 and 3.13.18 each pass **1,192 offline tests** with
**98.9145% statements / 96.6011% branches**, identical to the baseline coverage
totals; the lowest module statement result is 91.7808%. The five extra cases
relative to 1,187 are documented splits (+3) and two shared synthetic-contract
checks. Prior test-function case counts are retained except for those documented
splits; no duplicates or skips were introduced and no gate was relaxed.
Ruff/formatting/types, all eight hooks (including new files),
lock/diff checks, strict HTML, **362 doctests**, six canonical examples and the
unchanged synthetic CI benchmark pass. No core/cookbook runtime source,
historical hashes, experiment methodology or constructor semantics changed.
No live/paid model calls or real dotenv reads occurred. No staging, commit or
push was performed by this test-ownership task. Evidence, exact commands,
count reconciliation and resolved local tooling issues are recorded in
[cookbook test ownership evidence](evidence/cookbook-test-ownership/README.md).

## 2026-11-29: combined cookbook/API learning checkpoint readiness

The user authorized committing and pushing the completed cookbook refactor and
ordinary-example/learning-guide changes as a recoverable checkpoint before any
constructor-configuration review. Both implementation chats are completed/idle.
No core source or constructor behavior changed. Initial staging was empty;
reviewed task files only are included, with no unrelated changes identified.

Current combined-state checks pass: **1,187 offline tests** on Python 3.12,
**98.9145% statement / 96.6011% branch coverage**, all per-module floors, strict
HTML and **362 executable documentation tests**, six canonical CLI examples,
24-export/102-parameter API checks, Ruff/formatting/types/lock checks and all eight
pre-commit hooks. The valid earlier Python 3.13, package-build and clean installed
evidence is retained for unchanged core/cookbook source.

Readiness fixed a portability defect in the new historical preservation check:
36 existing text artifacts have original Windows CRLF checkout bytes but LF Git
blobs. Both exact fingerprints are now retained and verified; all original
hashes, historical files and 35 source snapshots are unchanged. The 23 targeted
independence tests pass. No threshold, exclusion or runtime behavior changed.

An independent credential audit of all 156 initially staged files found no real
credentials. Final readiness records are also scanned before commit. The real
dotenv file remains ignored and untracked, and its contents were not read.
Executed tests/examples use deterministic or intercepted provider boundaries;
no live/paid model calls were run. Existing historical paid/local reports are
preserved, not rerun. See [checkpoint readiness and safeguards](evidence/checkpoint-2026-11-29/README.md)
for current reports and the distinction between pre-commit readiness and the
subsequent actual Git commit/push verification.

## 2026-11-29: independent cookbook libraries and explicit experiment driver

Completed F01–F07 from GOAL.md. Each of the five task libraries now owns its
pinned dataset, strict Pydantic row schemas, conversion/metrics and native
CliApp settings/entry point. Shared code retains generic partitioning/provenance,
native evaluation, coherent Pydantic Settings configuration and OpenAI-compatible
DSPy LM construction. Task and selector model/endpoint/credentials/generation
are independent; environment and noninterpolating dotenv loading require explicit
opt-in and stay disabled on inspection/help/list paths.

The small ExperimentDriver exposes configure/select/finalize/assess/replay phases,
native sampler strategies, detached lifecycle callbacks, typed schema-1
progress/failure/complete reports and standard logging. Native Optuna/DSPy retain
scheduling, sampling, metric budgeting, evaluation and execution. Artifact locks,
atomic JSON/CSV replacement, explicit overwrite, fresh studies, frozen portfolio
reconstruction and scoped cache/context cleanup define repeated-run behavior.
No core optimizer source, portfolios, sample-size defaults, objective or reference
ordering changed. Optional Ollama weight verification remains explicit; the new
generic LM15 route is not claimed equivalent to historical LiteLLM generations.

Both Python 3.12.14 and 3.13.18 pass **1,187 offline tests** with legacy warnings
as errors (also ResourceWarning errors on 3.13). Coverage now measures the core
and all seven cookbook packages: **98.9145% statements / 96.6011% branches**,
with all 62 nonempty modules above **91.7808% statement coverage**. The mandatory
90/85/85 floors and zero exclusions are unchanged. DSPy's pinned Ruff settings
were compared directly; lint, formatting, expanded scoped typing and all eight
pre-commit hooks pass. Both strict HTML builds and **293 documentation tests per
interpreter** pass, as do the 24-export/102-parameter API audit, six canonical CLI
examples and existing 14-run/11-architecture offline benchmark smoke.

All eight distributions build as sdists and rebuilt wheels; sixteen archives
match current package source bytes. A fresh noneditable install passes dependency
checks and six module/console help/default-inspection paths outside the checkout,
plus all five list CLIs and fifteen reference graphs, under guards denying
network/dotenv reads and global environment mutation. Native provider-boundary
tests verify custom task/selector endpoints and credentials without live calls.

Preserved 35 pre-refactor source blobs and verified 66 historical evidence files,
including all prior cookbook/decision reports. Exact historical dataset
partition/provenance parity has executable regressions. No live/paid calls,
dataset/model downloads, commit, push or deployment occurred. MLflow is documented
as optional ecosystem tracking; custom optimizer autologging was not tested.

Intermediate integration/test and Windows hook-environment failures are retained
and explained alongside the successful final runs. The hook workaround scoped
Git environment settings and a temporary index, restored process settings and
verified that the real staging index was unchanged. No unresolved blockers remain
for this offline refactor. See [the complete evidence and gate matrix](evidence/cookbook-refactor/README.md)
for actual commands, reports, preservation hashes and live-validation limits.

## 2026-11-29: 0.1.0rc2 and GitHub Pages Python documentation

Added `.github/workflows/docs.yml` to check API documentation coverage, execute
offline examples, build strict Sphinx HTML and publish it with native GitHub
Pages actions. Relevant main-branch pushes, published releases (including
prereleases) and manual dispatch trigger the workflow. Release builds check out
the released tag. Immutable action pins, separate build/deploy jobs, minimal
deployment permissions and an HTML-only artifact were independently reviewed.
No personal publishing token or live model credentials are required.

GitHub initially rejected Pages setup for the private repository under its
account plan. The owner then made the repository public. Verified that change,
enabled workflow-based Pages with HTTPS, and configured the `github-pages`
environment to allow main branches and v* tags. The documentation address is
<https://suvalaki.github.io/dspy-structure/>. README and maintenance instructions
describe automatic publication and manual deployment.

All eight versions/internal pins are `0.1.0rc2`; runtime dependencies, core source
and historical experiment evidence remain unchanged. Serial sdist-to-wheel
builds, a fresh noneditable cookbook-extra install, all fifteen reference graphs
and installed module/console dry runs pass. A separate audit verified all sixteen
archives, including source bytes, entry points, portable metadata and absence
of credential/cache payloads.

Both supported interpreters pass **1,034 tests**, mandatory coverage gates and
**275 documentation tests**, with strict HTML builds, API checks, canonical CLI
examples, Ruff, formatting and types passing. The first concurrent Python 3.13
run hit one existing 30-second example subprocess timeout (1,033 passed); its
transcript/JUnit are preserved. A full standalone rerun passed without changing
timeouts, tests, implementation or exclusions. See
[RC2 evidence](evidence/releases/v0.1.0rc2/README.md) for commands and results;
the release validation asset also records the actual remote workflow checks.

## 2026-11-28: 0.1.0rc1 release candidate

Aligned all eight distribution versions and exact internal dependency pins at
`0.1.0rc1`, regenerated the workspace lock, and added versioned release notes.
Core runtime dependencies, implementations and historical experiment snapshots
remain unchanged. Publication targets the existing private GitHub repository.

All eight source distributions and their rebuilt wheels passed a separate
archive audit: matching source bytes, portable dependency metadata, correct
versions/entry points and no credential files or caches. The initial concurrent
`uv build --all-packages` failed while producing six recipe wheels on Windows;
serial `uv build --package NAME` succeeded for every sdist-to-wheel build without
source changes. Release builds use those serial results.

A fresh noneditable environment installed all eight release wheels using the
core cookbook extra, with no workspace source overrides. Dependency checks pass.
Outside the checkout, all five recipe module/console commands and fifteen
reference graphs passed, along with the decision module/console dry runs, under
guards forbidding network and dotenv access. No live model calls were needed.

The RC passes **1,034 tests on each of Python 3.12.14 and 3.13.18**, with legacy
API warnings treated as errors and ResourceWarning errors on 3.13. Coverage is
**98.3837% statements / 96.6102% branches**; every substantive module clears its
required floor. Both strict HTML builds and **275 documentation tests per
interpreter** pass. Ruff, formatting, types, 24-export/102-parameter API coverage
and six canonical CLI examples pass. Versioned validation reports are retained
in [release evidence](evidence/releases/v0.1.0rc1/README.md). Wheels, sdists, HTML
docs and checksums accompany the GitHub prerelease; the annotated release tag
identifies its complete workspace source.

## 2026-11-27: dependent recipe libraries and live OpenRouter decisions

Added independently buildable shared support plus six cookbook projects under
`cookbook/`, each with its own pyproject, installed module and console entry
point. Recipes depend on the core/shared libraries through a single locked uv
workspace; root core runtime dependencies and all core source files are unchanged.
The first five portfolios/data/runner were moved into real packages, with legacy
`examples.cookbook.*` command wrappers. Exact old sources, dependency files,
environment and ten original report hashes are preserved under
`evidence/cookbook/source-snapshot`. Git attributes preserve content-addressed
historical bytes across Windows/Linux line endings; normal code rules remain.

All eight wheels (core/shared/six recipes) built and target-installed. Every
original task's installed module, console and all three reference graphs work
outside the checkout. The current decision wheel was rebuilt after the final
configuration fix; its installed provider/runner source hashes match the current
files. Its actual module/console also run outside the checkout under guards
forbidding dotenv reads and network. See `package-smoke.json` and
`wheel-smoke.json` under `evidence/cookbook`.

The user clarified structural selection around fixed Hugging Face model weights.
The new BoolQ project serves official
`Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M` through local Docker Ollama. Its underlying
GGUF SHA256 is verified against pinned HF revision
`7dabda4d13d513e3e842b20f0d435c732f172cbe`; metadata records both blob and Ollama
manifest digests. An independent native DSPy LM15 OpenAI-compatible client uses
the supplied OpenRouter key for `openai/gpt-4.1-mini`. A real rich-Choice provider
spike established parsed probability evidence before structural optimization.
Its illustrative input figures are explicitly not quality evidence.

The existing DecisionSampler is supplied unchanged to a native Optuna study via
the shared runner's optional sampler argument. Native Optuna still owns trial
lifecycle and suggestions. Middleware supplies task/objective/label semantics,
bounded public selection demonstrations, exact eligible strategy mechanics,
current native structure/selections, descriptions/bounded source and compact
completed-trial history. A no-history ablation retains the other enrichment.
No held-out examples/scores enter selector context, no factories are probed and
no hidden metrics/providers run in enrichment. The task LM never receives gold.
Reports retain actual normalized distributions, sampled IDs and final contexts.

Two pinned-upstream configuration issues were resolved without changing the
core library or model client. DSPy's LiteLLM capability lookup omits LM.api_base,
so unknown HF tags initially probed inactive port 11434. A read-only stack sample
identified that path; the incomplete control attempt was stopped and archived
under ignored `.cookbook-cache/capability-origin-spike`, before held-out or
semantic sampling. The application now scopes the standard OLLAMA_API_BASE to
its explicit origin. Actual native-import checking then exposed LiteLLM DEV's
automatic dotenv discovery. Scoping standard LITELLM_MODE=PRODUCTION keeps key
loading explicit. Both settings restore on success/errors; neither copies the
key to environment. Fresh-process tests use synthetic dotenv data plus a DEV
sensitivity control, and a real capability spike proves unchanged credentials
and restored environment. No installed upstream code was modified.

The first completed four-policy comparison is retained with exact measured
sources/hashes under `evidence/cookbook-decision/pre-env-isolation`. The final
guarded verification reused the same fixed portfolio/model/rows/budget/objective;
it is not independent statistical replication or held-out tuning. Both completed
comparisons selected direct programs at **75% held-out accuracy** with no gain
over direct. Final evidence comprises **32 trials, 256 selection metric calls,
256 separate held-out metric calls and 920 logical task calls**, including cache
hits. Full-context sampling made **10 selector invocations**, no-history **9**;
all four replays passed and selector counts stayed unchanged during assessment
and reconstruction. Final selector estimate: **US$0.0196604** from reported tokens
and catalog rates. Both completed comparisons plus compatibility spike total
approximately **US$0.039458**, excluding unreported usage/fees, not an invoice.

Actual nested traces demonstrate weighted selection of a lower-probability
alternative and how zero probability prevents exploration. After a 62.5%
reviewed-program selection score, full-context root probability for reviewed
fell from 20% to 5%; no training or numerical policy update was introduced.
These traces do not establish causal attribution or a general history advantage.
The new guide documents all outcomes, setup corrections, cache dependence,
generative calibration/stochasticity, small-sample limits and separate costs.

Added **115 decision-context/runtime cases**, plus eight package/shared-runner
regressions beyond the previous 911-test cookbook suite. Full **1,034-test suites
pass on Python 3.12.14 and 3.13.18**, with legacy warnings as errors on both and
ResourceWarning as an error on 3.13. Core coverage remains
**1887/1918 statements = 98.3837%; 798/826 branches = 96.6102%**, with unchanged
coverage rules/floors. All 24 public exports/102 parameters, both 275-check
doctest builds, Ruff (123 files), scoped ty and original canonical CLI checks
pass. Strict HTML succeeds on both interpreters, including the new live-results
page and downloads; all eight applicable pre-commit hooks and Git whitespace
checks pass. No test/coverage/lint exclusion or threshold was loosened.

The final audit validates all row scores, matching protocols/budgets, captured
selection-only context, completed history, actual probability/draw/parameter
correspondence, source hashes and selector-free assessment/replay. Artifact
inspection confirms the supplied key is absent from repository artifacts and
the .env remains ignored. No commit, push, public deployment or remote CI run
is claimed for this follow-up.

| Follow-up gate | Result | Authoritative evidence |
|---|---|---|
| R01 dependent libraries | PASS | Seven project manifests plus core; `evidence/cookbook/package-smoke.json` and `wheel-smoke.json`: wheel builds/install, outside-CWD modules/consoles/reference materialization and current installed source hashes |
| R02 fixed task/separate selector | PASS | Pinned HF blob/manifest in new environment record, actual native OpenRouter provider spike, guarded capability spike and credential/artifact checks |
| R03 middleware context | PASS | TaskContext/CompactHistory implementations, 115 focused regressions, actual captured contexts and selection-only audit against real sampled rows |
| R04 actual sampler | PASS | Native study injection, per-trial real probability distributions and draws matched to active params; unchanged selector counts during held-out/replay |
| R05 measurements/ablation | PASS | Four final complete matched reports, CSV and acceptance-audit.json; earlier completed comparison/source retained, no quality advantage asserted |
| R06 quality/preservation/docs | PASS | Both 1,034-test suites/coverage gates, both 275-check doctest and strict HTML builds, API/canonical CLI/Ruff/ty/pre-commit checks and original-byte historical evidence |

## 2026-11-27: real-data structural optimization cookbook

User-authorized cookbook work adds five real Hugging Face tasks: SST-2, AG News,
BoolQ, GSM8K and SQuAD. Each has direct/decomposed/reviewed roots and registered
lower-level alternatives, using native predictors, TypedModule contracts and
isolated registries. No core optimizer code changed. Optional pinned datasets
and LiteLLM dependencies support the explicitly invoked local runner; imports,
materialization, documentation tests and the normal test suite remain offline.

Data loading pins repository revisions, records exact seeded split/row identities
and content hashes, excludes gold from model inputs, deduplicates inputs across
partitions and additionally separates SQuAD contexts. Selection uses eight rows,
eight native Optuna trials (including three reference configurations) and a
64-metric-call cap. Sixteen held-out rows assess each fixed reference and the
selected program only after selection. Test scores never choose another winner.
Failed predictions retain zero scores; replay checks fresh materialization
without model calls and matching native module topology.

The local GPU container is separately named dspy-cookbook-ollama and bound to
127.0.0.1:11435, preserving the existing service. It uses the existing Ollama
model volume, RTX 2070 SUPER (8 GB), pinned image digest, Ollama 0.40.18 and
downloaded qwen2.5:3b. Environment/model/source fingerprints are retained in
`evidence/cookbook/environment.json`. No cloud or paid provider was invoked.

An initial native LM15/OpenAI-compatible run exceeded the intended generation
bound and later stopped with service exit 255 (not flagged as OOM). Its reports
were archived under ignored `.cookbook-cache/interrupted-lm15` and excluded from
the final comparison. The corrected standard DSPy LiteLLM `ollama_chat` route
was verified with a real 32-token bound check (`token-bound-spike.json`). Final
protocol: temperature 0, seed 7, 256 output tokens, 4096 context, no HTTP retries,
120-second timeout and native JSONAdapter. These conditions were frozen before
the final experiments; no held-out prompt/portfolio tuning was performed.

All **ten final runs are complete**, covering both TPE and Random for all five
tasks: **80 trials, 640 selection metric calls, 628 held-out metric calls and
2,416 logical LM calls** (including cache hits). Twelve held-out predictions
failed before a metric could run and retained zero scores. All ten selected
architectures passed fresh, model-free reconstruction and native-topology checks.
Raw trial/row reports, generated comparison/strategy CSVs, logs and the completed
protocol/budget/score/source audit are under `evidence/cookbook`.

Neither policy improved held-out quality over the direct baseline in this
one-seed, 8-selection/16-held-out demonstration. Fixed references did sometimes
help: BoolQ evidence-first accuracy rose from 62.5% to 75%, while GSM8K's fixed
reviewed reference rose from 18.75% to 25%. These are diagnostic assessments,
not retrospectively selected winners. GSM8K search raised development quality
from 0% to 50% (TPE) or 37.5% (Random), but both selected programs scored 18.75%
held-out while requiring three or two calls instead of one. Other tasks selected
the direct program. Direct was enqueued first, so tie retention is not a learned
cost preference. See `docs/cookbook/results.rst` for the complete interpretation,
fixed-reference comparisons, token-repeat/truncation failures, cache effects,
correlated strategies and small-sample/pretraining limits. No positive research
claim, cold-run speed advantage or held-out retuning is asserted.

Added **144 offline regression cases**: pinned data conversion/metrics, split
isolation, native DummyLM dataflow for all architectures, independent child
choices, native Random/TPE runner integration, budget/phase accounting, failure
checkpoints, local model guard, cache/call reporting and summary completeness.
Full suites pass **911 tests on Python 3.12.14 and 3.13.18**; legacy warnings are
errors on both, and ResourceWarning is an error on 3.13. Coverage passes at
**1887/1918 statements = 98.3837% and 798/826 branches = 96.6102%**, with unchanged
rules/exclusions; every substantive source module remains above its 85% floor.
Ruff lint/format, scoped ty and all 24 public exports/102 documented parameters
pass. Strict Sphinx HTML and **275 executable documentation checks pass on both
interpreters**. All applicable pre-commit hooks and Git whitespace checks pass.
All six original canonical CLIs also pass without legacy API use. CI already
runs the expanded offline suites and strict docs; it never invokes live cookbook
inference. Current cookbook work has not been committed/pushed or run in remote CI.

The final file-integrity check found a null-filled status file and copied
pre-commit transcript. Restored the status from the verified temporary-index
snapshot and transcript from completed hook output, then checked text integrity
and refreshed the acceptance record. No source or measurement report was affected.

### Cookbook acceptance audit

| Gate | Result | Inspected authoritative evidence |
|---|---|---|
| C01 data | PASS | Five pinned repositories in `examples/cookbook/data.py`; each report's split/row identities and hashes; 79 conversion/metric/isolation regressions |
| C02 hierarchies | PASS | Five recipe modules, three root alternatives each, registered child portfolios, 34 native DummyLM classification/reasoning regressions and executable reference maps |
| C03 native local optimization | PASS | `examples/cookbook/run.py`, downloaded local model digest/container/GPU metadata, real token-bound spike, actual native Random/TPE trial logs and budget integration tests |
| C04 measurements | PASS | Ten complete reports, `comparison.csv`, `strategies.csv` and `acceptance-audit.json`; audited all per-row scores, failures, matching protocols, data separation, budgets and replay flags |
| C05 cookbook | PASS | Setup/API overview, five task guides, methodology and measured-results page; strict HTML includes downloadable raw reports and tables |
| C06 quality/evidence | PASS | Both 911-test suites, unchanged coverage gates, both 275-check doctest builds, strict HTML, public API checks, canonical examples, Ruff, ty, pre-commit and final whitespace/integrity audit |

Reproduction commands are in `docs/cookbook/index.rst`; they use a fresh output
directory and explicitly opt into local inference. Tables regenerate with
`python -m examples.cookbook.summarize`. Optional call-penalty scoring is tested
and documented but no nonzero-penalty live experiment is claimed. The cookbook
uses native modules and existing structural APIs throughout; deferred optimizer
features, mutation, prompt training and custom execution/search engines remain
outside scope.

## 2026-11-27: scoped setup helpers alongside configure

Added `constructor_defaults` and `registry_scope` using standard context managers
and ContextVar tokens. Constructor defaults apply only to explicit configure
calls; nested keywords merge, positional arguments inherit unless supplied, and
local values take precedence. Each module captures metadata for later use. Native
constructors, existing modules, decorators and inference are not intercepted.
Registry scopes yield a fresh isolated registry or a supplied ComponentRegistry;
get_default_registry, omitted decorator targets and newly created optimizers use
that context-local target. Explicit targets win. Exiting restores prior defaults
including exceptions, without clearing entries or altering captured optimizers
or their frozen portfolios. Cached imports still do not rerun decorators.

Added **38 additional cases** beyond the 729-test occurrence baseline, covering
nesting, invalid entry/exception restoration, local overrides, retained references,
independent/copied contexts, async task inheritance/isolation, thread isolation,
deferred decorator application, no implicit construction, compilation/replay
outside scopes, native persistence and untouched DSPy settings. Full suites pass
**767 tests on Python 3.12.14 and 3.13.18**, with legacy warnings as errors on both
and ResourceWarning as an error on 3.13. Coverage gates pass at
**1886/1918 statements = 98.3316%** and **797/826 branches = 96.4891%**, with no
floor or exclusion changes.

Strict HTML and **268 executable documentation checks** pass, plus all **six
canonical CLI examples** on each interpreter. API checks cover **24 exports /
102 parameters**. The ordinary-module occurrence example now demonstrates both
scopes, captures limits 2/4, and compiles/replays after exit. A noneditable install
and isolated real native optimization after scope exit also passes. Ruff,
formatting, scoped ty, applicable pre-commit and whitespace checks pass. Updated
README, parameter/API references, composition guide, example and machine-readable
evidence document the scope semantics. Changes remain local; no new commit, push,
remote CI run or paid/live model request is claimed for this follow-up.

## 2026-11-27: per-occurrence constructors with automatic discovery

Added public `configure(module, init_args=None, init_kwargs=None)`, returning the
same ordinary native DSPy instance. Two instances with one nominal signature and
the same registered IDs can now supply different constructor settings without
ModuleChoice. Local keywords override decorator defaults; omitted positional
arguments retain defaults and supplied sequences replace them. Decorators accept
valid incomplete constructor bindings, allowing required values to be supplied
at occurrences. Low-level explicit class registration retains its zero-argument
factory rule. Configurable targets include native module classes and nested
standard partials; opaque factories/prototypes still work without overrides.

Resolver-local bound ComponentSpecs validate every eligible constructor before
sampling that occurrence, without constructing inactive candidates or changing
the registry. Selected roots retain local metadata for later optimization. Nested
children keep their own settings; no parent arguments are guessed or inherited.
Aliases, independent instances, shared implementation IDs with separate settings,
fixed/opaque boundaries, supported containers and native copy/save/load remain
covered. Configuration payloads are excluded from every structural/context walk,
but physical native-copy isolation still validates them. A no-provider spike also
verified that native program copying accepts configured DSPy LM state.

Study identity is now schema 5, with private SHA256 digests for active source
occurrence settings. Exact builtin values/container ordering/cycles contribute;
opaque resources contribute nominal types without getters/repr/serialization.
Opaque state, noncyclic payload sharing, implementation changes and settings
created inside factories remain caller-managed stability/study_identity duties.
Raw configuration values are not stored in identity or added to semantic context.
Older study identities reject explicitly; native DSPy artifacts retain their
normal serialization contract.

Full suites pass **729 tests on Python 3.12.14 and 3.13.18**, with legacy warnings
treated as errors on both and ResourceWarning as an error on 3.13. Coverage gates
pass at **1859/1891 statements = 98.3078%** and **795/824 branches = 96.4806%**,
with unchanged floors/exclusions. Strict HTML and **259 executable documentation
checks** pass; all **six canonical CLIs** pass on both interpreters. API checks
cover **22 exports / 99 parameters**. The new occurrence example selects one
registered ID twice with limits **2 and 4**, separate instances and exact replay;
its retained four-trial run uses 12 metric calls and scores 100. The 14-run offline
benchmark was refreshed at 280 trials / 1,400 metric calls with no overshoot.
Noneditable installed-package execution also passes. Evidence is retained under
evidence/. No paid/live provider requests, commit, push or remote CI execution
are claimed for this local follow-up.

## 2026-11-27: constructor configuration on register

Added explicit `@register(init_args=(), init_kwargs=None, ...)` binding using
standard functools.partial. Configured factories retain the existing no-argument
registry/resolver interface, instantiate only selected candidates and return
ordinary native TypedModule objects. The decorator returns the original class;
manual construction, native callbacks and defaults remain unchanged. Unconfigured
registration still stores the class itself and rejects missing required arguments.
Shared validation checks inspectable native initializer/allocator signatures
without calling constructors or forward. Invalid containers, nonstring keyword
keys, missing/duplicate/unknown arguments fail before registration; diagnostics do
not include bound configuration values. No new dependency or resolver engine was
introduced, and the low-level factory/prototype APIs remain supported.

Argument containers are captured shallowly, retaining value references exactly as
ordinary partial factories do. Values must remain stable for optimization/replay;
per-instance mutable dependencies still use explicit factories. Distinct configured
variants need distinct IDs. There is no parent-argument inference, runtime wiring,
dependency-injection container, configuration search or automatic configuration
hashing. Existing study_identity/code/factory compatibility obligations apply.
Opt-in semantic description/source middleware unwraps partial targets to preserve
implementation metadata without formatting/executing bound arguments. Source can
still naturally contain literal application configuration, as documented.

Added **42 regression/integration cases**: 30 binding/registration cases, 9 native
integration cases and 3 middleware cases. They exercise required positional and
keyword-only constructors, inherited/new allocation paths, empty/default/native
callbacks, unchanged class identity, lazy/inactive construction, outer snapshots
and reference semantics, multiple registrations of one class, default/isolated
registries, three configured nested levels, flat versus hierarchical branches,
Random/TPE evaluation, exact replay, frozen portfolios and native copy/save/load.
Full suites pass **642 tests on Python 3.12.14 and 3.13.18**, with LegacyAPIWarning
as an error on both and ResourceWarning as an error on 3.13.

Coverage gates pass on both interpreters at **1721/1752 statements = 98.2306%**
and **732/760 branches = 96.3158%**, with every module above its floor and no
threshold/exclusion changes. Strict fresh HTML, **249 executable documentation
checks** on each interpreter, all five canonical CLI examples on each interpreter,
Ruff lint/format, scoped ty and applicable pre-commit hooks pass. API drift checks
now cover **21 exports / 96 parameters**. Updated README, executable composition
guide, API/parameter reference and example explain constructor binding and limits.
The decorator CLI now binds a required normalization setting and still completes
4 trials / 12 metric calls with score 100. Refreshed noneditable installation plus
isolated configured-decorator execution also passes; evidence remains in evidence/.
No live or paid model calls were made. These changes are local; no new commit,
push or remote CI execution is claimed for this follow-up.

## 2026-11-27: final goal acceptance

All milestones M0–M6 and mandatory gates G01–G14 are satisfied for the current
TypedModule/decorator API, preserved explicit controls and warning-backed legacy
migration. The acceptance matrix below links the current evidence. The complete
offline suites pass 600 tests on each supported interpreter, and the statement,
branch and per-module coverage gates remain unchanged and passing. No mandatory
feature is left as a stub; deferred functionality remains outside the package.

Final clean, noneditable installation used
`UV_PROJECT_ENVIRONMENT=.pre-commit-cache/final-install uv sync --locked --no-editable`.
An isolated `python -I` smoke run imported the installed site-packages copy,
registered typed alternatives, compiled/evaluated a native predictor and executed
the winning module with LegacyAPIWarning as an error. Neither legacy contract
adapter nor source inference was loaded. Pins remain DSPy 3.5.0, Optuna 5.1.0 and
NumPy 2.5.5; see [final install transcript](evidence/final-install.txt).

Refreshed the documented two-seed, 20-evaluation offline benchmark against the
final code, also prohibiting deprecated APIs. All 14 runs reached the synthetic
optimum 100: 280 search evaluations, 1,400 metric calls, 11 exhaustive reference
architectures and 288 mocked decision calls. Every run stayed within its metric
limit. JSON, CSV and console output are retained in `evidence/benchmark.*`.
Uniform mocked evidence measures mechanics, not live semantic quality.

Final publication uses the existing `main` branch in
`https://github.com/suvalaki/dspy-structure`; GitHub CLI verified PRIVATE visibility
and no divergence before committing. The connected GitHub app returned 404 for
this private repository, so the authenticated CLI supplies repository operations.
Live/paid provider calls remain unexecuted and optional. LAN documentation access
still requires an administrator-managed Windows firewall exception; this is
separate from the fully passing package acceptance gates.

## 2026-11-27: formal legacy deprecation and canonical API migration

Native predictor signatures and `TypedModule[Signature]` are the canonical
contracts. Composite signature attributes, parent/return Annotated contracts and
successful restricted source inference now emit actionable `LegacyAPIWarning`
warnings, with removal planned for the next breaking release. No release version
or calendar removal date is invented. Invalid/conflicting legacy contracts still
fail validation, and failed inference raises `ContractError` without claiming a
successful compatibility use. `StaticInferenceError` remains a warning-backed
explicit-import alias, omitted from canonical exports and wildcard imports.

Moved legacy declarations behind `legacy_contracts.py` and lazy source-inference
loading. A fresh-process regression verifies canonical nested compilation never
imports the annotation parser, legacy adapters or static recognizer. The generic
base/decorator API gained no flags or runtime wrappers. Native predictor and
ModuleChoice signatures, explicit registries/factories/prototypes, fixed/atomic
boundaries, pure resolution, scoring/middleware and native Optuna hooks remain
supported. Study identity remains schema 4; warning-only compatibility changes do
not change choices or deployment serialization.

Compiler session operations now use private implementations. Old sampler
bind/unbind/register/clear_trial/get_diagnostics methods and DecisionContext.core
warn and delegate. Registry state-helper imports also warn; applications should
use supported native/registry/resolution operations rather than private helpers.
The resolver.DecisionSpec import warns and returns the same record from the
supported neutral `dspy_structure.decisions` location. Warnings identify the
application filename/line, including importlib-mediated aliases; a regression
caught and fixed double-skipping of importlib frames in warning provenance.

Migrated ordinary examples and fixtures to TypedModule, removed legacy recipes
from the main guides, and added `docs/guides/migration.rst` with replacement maps,
intentional warning checks and canonical examples. Updated reference exports,
README, architecture/specification and maintenance instructions. Sphinx and the
fresh-process canonical CLI checker treat LegacyAPIWarning as an error; only
compatibility cases explicitly assert expected warnings. CI uses the same policy.

Added **34 regression/integration cases** beyond the 566-test review baseline.
Final full suites pass **600 tests on Python 3.12.14 and 3.13.18**, both with legacy
warnings as errors; Python 3.13 additionally treats ResourceWarning as an error.
Both coverage gates pass at **1698/1730 statements = 98.1503%** and
**719/748 branches = 96.1230%**, with all per-module floors satisfied and no
threshold/exclusion changes. Coverage starts before pytest imports the custom
warning category (`python -m coverage run -m pytest ...`); starting pytest-cov
after that import had left import-time statements unmeasured, so local/CI commands
were corrected rather than weakening the gates. Interpreter runs use separate
coverage data files locally.

Strict fresh HTML and **246 executable documentation checks** pass, with doctests
and all **five canonical CLI examples** verified on both interpreters. API drift
checks cover **21 public exports / 94 parameters**. Ruff lint/format, scoped ty,
applicable pre-commit hooks and staged whitespace checks pass. Refreshed JSON,
JUnit, CLI and documentation logs are retained in `evidence/`. The existing native
Optuna group ExperimentalWarning remains visible. No live/paid provider calls,
remote CI runs, commit or push are claimed. Mandatory G01–G14 remain satisfied.

## 2026-11-27: reviewed API-boundary fixes and refactoring

Implemented the requested review follow-up while preserving the normal native
TypedModule/decorator workflow and explicit ModuleChoice restrictions/sharing.
New `fixed(module, descend=True)` returns the same module and keeps its own
implementation while allowing nested choices; `descend=False` keeps the subtree
atomic. Marking unresolved placeholders is rejected. This supports same-signature
native predictors inside registered wrappers without blanket suppression of
intentional recursive decomposition. New `resolve_program` performs exact native
FixedTrial materialization without a scorer, dataset or study.

Moved physical-state inspection and native-copy validation into `module_state.py`.
Exact scalar classification rejects mutable subclasses/shared Enum state, while
known standard immutable regex/range/Decimal state is supported. Application
dictionary/slot getters are not invoked by inspection, and unchanged fields are
not reassigned during resolution. Aliases, tuples and explicit sharing remain
covered. Native copying and selected factories still use trusted Python protocols;
there is no custom graph copier. Original student state must remain copyable even
when some original child implementations will later be discarded.

Added restricted `annotations.py`, shared declaration merging and boundary-aware
contract analysis. Unrelated annotation calls, custom subscriptions/operators,
custom inferred call paths and contradictory off-traversal delegate declarations
now fail or are skipped without executing application annotation expressions.
Only active contracts require inference; discarded interiors are pruned while
late alias annotations remain consistent. Active frontier lookup/state is checked
before native copying. One compilation-local original analysis is reused for
choice detection, identity and trials; copies and newly selected branches are
still analyzed separately. Instrumented regressions assert these actual counts.

Selected candidates are installed into the real copied graph before nested
semantic decisions. Context therefore includes newly introduced children and
fixed siblings across native attribute/list/dict/tuple locations. Stable advanced
DecisionSpec metadata moved to `decisions.py`, with compatibility reexport from
resolver and runtime-resolvable ContextEnvironment hints. Built-in bounded history
copies only the selected window/best records; custom history queries retain their
read-only copy semantics. Sampler bind/cleanup is scoped by a private context
manager, preserving existing lower-level methods.

An optimizer now retains its portfolio after first study binding, so later global
imports/clear do not change its replay or historical-winner restoration. New
optimizers still validate current registrations against resumed studies. Internal
winner replay uses the frozen snapshot, and scorer subclasses retain their own
cost estimator. Validation-only compilation is supported. Study identity schema
4 records frontier contracts and fixed policies; older identities reject rather
than silently change meaning. No new public session/configuration framework or
execution IR was introduced.

Added **90 regression/integration cases** since the 476-test baseline. The full
suite passes **566 tests on Python 3.12.14 and 3.13.18**; the latter treats
ResourceWarning as an error. Native downstream BootstrapFewShot and whole-program
saving are tested on a fixed-predictor typed wrapper. Coverage on both is
**1581/1606 statements = 98.4433%** and **689/710 branches = 97.0423%**; every
substantive module exceeds its floor, with no threshold/exclusion changes.
Remaining misses are defensive storage/alias/error paths, protocol/overload exits
and prior unreachable annotation carriers; critical reviewed failures have direct
regressions. Strict fresh HTML and **248 executable documentation checks** pass,
including both supported interpreters. API checks cover **20 exports and 93
parameters**. Ruff lint/format, expanded scoped ty and all applicable pre-commit
hooks pass. New API-layer guidance,
README, quickstart, persistence and parameter references document the supported
high-level, explicit and extension interfaces and compatibility changes.

Refreshed machine-readable test/coverage reports and executable-example evidence
remain in `evidence/`. The document-review run still completes 12 trials/60 metric
calls and scores 100; the decorated example completes 4 trials/12 calls and scores
100. Both explicitly enqueue reference architectures and make no live requests.
The existing native Optuna group experimental warning remains visible. No paid
provider requests or remote CI execution are claimed. G01–G14 remain satisfied.

## Document-review application: hierarchical and flat composite alternatives

Added `examples/document_review.py` with the requested ReviewDocument →
ExtractFacts(ParseDocument, Summarize) / AssessRules(CheckIndividualRule,
CombineResults) hierarchy. Fourteen concrete decorated implementations provide
two alternatives for each of seven exact nominal signatures. `ExtractFactsFlat`
implements ExtractionSignature directly without parser/summarizer submodules;
the existing resolver removes their inactive decisions. Batch assessment offers
the same topology change for its checker/combiner subtree. Repeated runtime rule
checks reuse one selected checker instance. No package implementation changed.

The runnable application includes native TPE/Random study setup, package-registry
selection, whole-program metric and five independently written gold examples,
bounded compilation, exact replay, portfolio/configuration display, native trees,
trial history and the winning prediction. Tasks are deterministic lexical text
policies and need no LM. Hierarchical versus flat extraction references have
seven versus five active parameters; flattening both composites leaves three.
Two complete reference trials are explicitly enqueued before further native
search so both requested shapes appear. Equal correctness does not prefer fewer
modules; no cost or complexity objective is asserted.

Actual retained TPE run (`--budget 12 --seed 7`) completed **12 trials / 60 metric
calls**, with both reference shapes scoring **100**. JSON/log are retained in
`evidence/document-review-example.*`. The new guide documents the exact tree,
all portfolios, optimizer setup, conditional parameter maps and executed TPE and
Random smoke runs. README and documentation navigation link the guide.

Added **18 tests**, passing independently on both interpreters, covering all
portfolios, actual native topology, hierarchy/flat/batch replay, root alternatives,
original-state isolation, no provider calls, meaningful degradation from weaker
parser/summary/rule/combiner alternatives, native samplers and CLI execution.
Independent review found no blocking contract, data or documentation defect.
The full suite now has **476 passing tests on Python 3.12.14 and 3.13.18**; the
3.13 run treats ResourceWarning as an error. Coverage gates remain **98.3949%
statements / 96.8635% branches** with unchanged floors/exclusions. Strict HTML
and **224 documentation checks** pass (doctests on both interpreters), as do
API drift, Ruff lint/format, scoped ty and all applicable pre-commit hooks.
No live/paid requests were made.

## Latest user amendment: decorator registration and package defaults

Added public `@register` / `@register(id=..., description=..., metadata=...,
registry=...)` for concrete TypedModule classes, plus `get_default_registry()`.
The decorator infers the exact generic contract and returns the same class;
it does not construct modules, execute forward or wrap native behavior. Bare
decoration derives the implementation ID from the module plus qualified class
name. Explicit stable IDs are supported. Normal Python imports execute opt-in
decorators; there is no codebase scan or implicit subclass enrollment.

`StructuralOptimizer(registry=None)` now defaults to the package's process-local
ComponentRegistry. Explicit registries remain isolated and are never merged.
Each compilation still freezes its initial snapshot. `ComponentRegistry.clear()`
supports an explicit reset between independent sessions without invalidating
already captured snapshots or compiled programs. Replay/resumption uses current
registrations and rejects incompatible portfolios; clearing does not rerun cached
imports. Duplicate IDs remain errors, including reloaded/re-executed declarations.
This user amendment supersedes the earlier no-global-registration requirement.

New negative tests exposed a pinned DSPy metaclass introspection gap: class call
signatures can be variadic while native initializers require arguments. Factory
registration now also binds native module-class `__new__` and `__init__` signatures
without executing them. Direct/inherited required initializers and required
allocators fail at registration. Existing non-module/uninspectable callable
behavior is preserved, and configured factories remain the supported route for
required constructor arguments.

Added 37 test cases covering decoration, generic validation, metadata freezing,
default IDs, duplicates, lifecycle, unchanged classes/callbacks, no eager work,
Optuna-free fresh imports, default nested Random/TPE/semantic search, exact replay,
strict explicit-registry isolation and mid-evaluation registration preserving
the active snapshot. Same/fresh-process native save/load does not rerun decorators
when classes are serialized by value; inference needs no search objects.

Added `examples/decorated.py`, a six-class, three-contract portfolio with nested
conditional choices and no registry builder. Actual fresh-process run with budget
4/seed 7 replayed both branches (alpha/beta), used four trials/12 metric calls and
scored 100 with its explicitly enqueued reference architecture. This demonstrates
mechanics rather than search superiority. README, quickstart, composition guide,
API/parameter references and documentation lifecycle isolation are updated. The
public API drift checker now handles exported functions as well as classes.

Validation on Python **3.12.14 and 3.13.18**: **458 pytest tests pass** on each
(3.13 treats ResourceWarning as an error). Coverage is **1226/1246 statements =
98.3949%** and **525/542 branches = 96.8635%** on both; every module passes its
floor. Registry statements have 100% coverage; remaining overload exit branches
are typing-only, with existing defensive/protocol paths otherwise unchanged.
No exclusions or thresholds were changed. Strict fresh HTML builds and **224
executable documentation checks** pass; doctests pass on both interpreters.
API checks cover **18 exports and 87 parameters**. Ruff lint/format and scoped ty
and all applicable pre-commit hooks pass. Refreshed reports and decorated-example
JSON/log are retained in `evidence/`.
No paid/live requests or remote CI execution are claimed; the existing native
Optuna group experimental warning remains visible. G01–G14 remain satisfied.

## Latest user amendment: TypedModule and multilevel alternatives

Implemented public `TypedModule[Signature]` as a thin native DSPy module generic.
Standard `get_original_bases`, `get_origin` and `get_args` inspection resolves
concrete nominal contracts from class definitions, inherited generic bindings,
type-variable rebinding and compatible diamonds. No metaclass, attribute hook,
signature synthesis, forward probing or instance `__orig_class__` recovery is
used. Native execution, callbacks, copying and serialization remain inherited.
Unbound/invalid/conflicting generic contracts fail explicitly; other declaration
channels must agree. A selected typed factory's declaration must match its
registered contract, including through the manual lower-level API.

The existing discovery prepass and resolver now consume generic contracts.
Every active nested level in supported attributes/lists/dictionaries/tuples can
select its registered alternatives; selected roots are fulfilled once while
their children remain discoverable. Unregistered contracts stay fixed. Review
found and fixed eligible typed/native modules hidden inside unsupported custom
holders escaping selection: these now raise TypeError before scoring. No global
implementation scanning, new engine or deferred feature was introduced. Study
identity schema 3 remains appropriate because it already records the established
nominal contracts, independent of their declaration syntax.

Added 26 generic/native compatibility cases and 30 multilevel integration cases.
They validate three active choice levels, both extraction implementations and
tokenization branches, inactive factories, aliases/independence, native Random
and TPE, real DSPy decision adapters with offline provider mocking, exact replay,
prototype isolation, contract conflicts and no-work unbound-generic preflight.
Native whole-program and state-only save/load pass. Fresh-process deployment
loads the saved three-level graph while blocking Optuna, optimizer, sampler and
test-module imports. Typed subclasses retain the normal deployment dependency
on the `TypedModule` base package. Registry/choice/typed imports remain Optuna-free.

Added `examples/typed_nested.py`: `Pipeline` contains interchangeable
`Impl1`/`Impl2` for `ExtractionSignature`; their native/typed descendants introduce
additional conditional choices. Actual offline run with budget 4 and seed 7
replayed both branches, ran four trials/12 metric calls and scored 100 with the
explicitly enqueued reference architecture. This is a mechanics demonstration,
not a search-performance claim. README, quickstart, guides, API and parameter
references use/document the generic interface while retaining prior declarations
and manual ModuleChoice. API drift checks now inspect inherited constructors
when native class signatures are variadic.

Validation on Python **3.12.14 and 3.13.18**: **421 pytest tests pass** on each;
the 3.13 run treats ResourceWarning as an error. **1197/1217 statements = 98.3566%**
and **513/528 branches = 97.1591%** on both interpreters; every substantive module
passes its floor and `typed_module.py` has 100% statements/branches. Thresholds
and exclusions are unchanged. Strict fresh Sphinx HTML builds and **198 executable
documentation checks** pass; doctests pass on both interpreters. Drift checks
cover **16 public exports and 82 parameters**. Ruff lint/format and scoped ty,
now including the generic helper, and all applicable pre-commit hooks pass.
Refreshed reports remain in `evidence/`,
including `typed-nested-example.json` and standard pydoc output. No paid/live
provider request or remote CI execution is claimed. The existing Optuna group
experimental warning remains visible. G01–G14 remain satisfied.

Delivered v0.1.0 on 2026-11-26. **G01–G14 pass** on the local Windows environments described below. No required implementation remains stubbed. Live requests, live research results and remote GitHub Actions execution are not claimed. The initial baseline is retained in Git commit `03de528`; the typed-discovery and Python-documentation update below records the current local implementation and refreshed evidence.

## User amendment: typed discovery and robust Python documentation

### Subsequent restricted static-inference update

The user explicitly requested restricted static inference and an error when an
automatic program cannot be determined. Added `static_inference.py` and public
`StaticInferenceError(path, reason)`. Automatic compile/replay now requires a
nominal contract for every native-discoverable module. Native signatures,
class-level occurrence declarations and `Annotated[dspy.Prediction, Signature]`
forward return annotations take precedence. Undeclared composites must have
inspectable source proving an unchanged direct delegated return or one assigned
delegated result returned unchanged. Named keyword inputs must match the exact
delegate fields; a sole unchanged kwargs mapping is also supported. No model,
forward method, property or dynamic delegate lookup is executed for inference.

Branches, loops, output rewrites, changed inputs, defaults, positional delegation,
decorators, async/dynamic methods, unavailable source and conflicting input
annotations fail explicitly with module location, reason and declaration/manual
mode recovery. Inference cycles also fail. Signature properties are inspected
statically rather than invoked. Inherited return annotations resolve in the
declaring class namespace. There is no runtime probing, source execution,
replacement evaluator or new execution representation.

An inferred source wrapper may itself become a registered choice, including at
`root`; conditional nested identities follow that root. Selected candidate roots
use the contract asserted by registration and are not re-inferred/reselected;
their children are analyzed normally before scoring. Initial student ambiguity
fails before study creation, factory invocation, selector calls or metric work.
Ambiguity in a selected factory's child fails that native trial before scoring,
with zero metric calls; inactive factories remain uninstantiated.

Manual `auto_discover=False` retains explicit-only behavior. The legacy optimizer
test suite explicitly selects that mode, while new dedicated tests cover strict
automatic behavior. The paired example now declares a distinct, unregistered
outer PairContract so its shared child choices retain their intended structure.
Study identity schema 3 records all established contracts, including fixed
unregistered ones; incompatible older schemas fail rather than migrate silently.

Validation: **365 pytest tests pass on Python 3.12.14 and 3.13.18**; strict Sphinx
HTML builds and **177 executable documentation checks** pass. API drift checks
cover 15 public exports and 78 parameters. Statement coverage is **1136/1156 =
98.2699%**, branch coverage **483/496 = 97.3790%**; every module remains above the
required floor, with no threshold/exclusion changes. New direct tests cover
accepted syntax, error cases, source availability, annotations, properties,
aliases/cycles, root choices/replay, native samplers, precompiled prototypes and
no-forward/no-provider/no-scorer preflight. Ruff lint/format, scoped ty (including
the static matcher) and pre-commit pass. Existing Optuna's experimental group
warning remains visible. Reports under evidence/ are refreshed for this update;
the earlier typed-discovery report below describes its historical baseline.

Final review also rejects custom module attribute lookup/state descriptors before
native traversal or copying in automatic compile and replay. Regressions assert
those application hooks are never invoked, rather than merely checking the final
exception. Supported source-backed wrappers and pinned native DSPy lookup continue
to pass. The original student's forward is not probed to infer its contract.

Remaining uncovered lines are defensive source/AST validation, annotation carrier
function bodies and previously documented protocol/TYPE_CHECKING/guard paths;
critical rejection paths have direct tests. No live provider call was made. The
validation results were recorded before committing and publishing this update.

The user clarified after initial delivery that ordinary DSPy programs must be the primary input and ModuleChoice is a lower-level API. The user explicitly selected native signatures plus explicitly typed composite contracts. This supersedes the placeholder-only baseline; explicit acquisition of a fixed registry remains unchanged.

Implemented `discovery.py`, default `StructuralOptimizer(auto_discover=True)`, and integration with the existing resolver/reconstruction lifecycle. Native `Predict.signature` and composite `signature` attributes use exact class identity. Class-level `Annotated[dspy.Module, Signature]` declarations express external composite contracts. A prepass merges alias contracts before replacement; contradictory contracts fail. Unrelated unresolved typing-only annotations do not block discovery. Selected candidate roots are already fulfilled while their ordinary typed children can introduce conditional choices. Native ChainOfThought discards the original nominal contract when extending its internal signature, so a containing attribute annotation is required to replace the whole composite under that original contract. No guessing from schemas or internal predictors is introduced.

`auto_discover=False` preserves fully manual placeholder control. Unregistered contracts remain fixed; the original source module is not implicitly added to the registered portfolio. Discovery mode and discovered source contracts are recorded in study identity schema 2. Old schema-1 studies reject resumption explicitly; unchanged architecture can be rebuilt in a new study or replayed from trusted params before binding a study. No automatic migration or external factory fingerprinting is claimed.

Added `examples/automatic.py`, which contains ordinary native predictors throughout the student and selected hierarchy. Actual run selected staged → plus_one, scored 100, and returned 21 for input 10 without provider requests. New regressions cover automatic native/typed/root/container/conditional choices, later alias annotations, selected-root termination, recursive bounds, preserved prototype state, exact nominal matching, schema compatibility, manual opt-out and real semantic provider-boundary integration. Review found and fixed typed choices being skipped inside plain tuples and unsupported tuple subclasses escaping explicit failure.

Added Sphinx 9.1.1, MyST 5.2.0 and Furo 2025.12.19 in a separate pinned `docs` extra. The generated site has searchable guides, API indexes and source links; all 14 public exports and 76 public parameters are checked against runtime signatures/docstrings. Guides cover ordinary and explicit composition, hierarchical choices, sharing, restrictions, Random/TPE configuration, semantic mock/live setup, history/context ablations, custom middleware, scoring, all budgets, replay, native save/load, SQLite resume and troubleshooting. Public docstrings now include Google-style arguments, returns, errors and relevant defaults/attributes. Standard `pydoc`/`help` can discover lazy exports through `__dir__` without changing normal lazy-import behavior.

Validation for this update:

- **282 pytest tests pass on both Python 3.12.14 and 3.13.18**, including resource-warning-as-error execution on 3.13. No core skips/xfails. The existing native Optuna group experimental warning remains visible.
- **943/958 statements = 98.4342%; 376/384 branches = 97.9167%**. Each module exceeds the 85% statement floor; new discovery.py has 93.9759% statements. Separate coverage checks pass on both interpreters with no exclusions/threshold changes. Refreshed machine-readable reports remain in evidence/.
- Strict fresh HTML documentation build passes without Sphinx warnings. **163 executable documentation checks pass on both interpreters**, including setup/cleanup; provider requests are mocked or excluded from executable live snippets. Search index, API index and source links were checked in 27 generated HTML pages.
- API/parameter drift checker, Ruff lint/format, scoped ty (now including discovery), standard pydoc export rendering and pre-commit pass. CI installs the docs extra, runs API coverage plus strict HTML/doctest builds, and uploads generated docs alongside quality evidence. No public docs hosting is configured.

Reproduction from the repository root:

```sh
uv sync --locked --extra dev --extra docs
uv run --locked --extra docs sphinx-build -W --keep-going -E -b html docs docs/_build/html
uv run --locked --extra docs sphinx-build -W --keep-going -E -b doctest docs docs/_build/doctest
uv run --locked --extra dev --extra docs python scripts/check_docs.py
uv run --locked --extra dev --extra docs pytest -q --cov=dspy_structure --cov-branch --cov-report=term-missing --cov-report=json:evidence/coverage.json
uv run --locked --extra dev --extra docs python scripts/check_coverage.py evidence/coverage.json
uv run python -m examples.automatic
uv run python -m pydoc dspy_structure.StructuralOptimizer
```

Open `docs/_build/html/index.html` locally. Documentation evidence is retained in `evidence/docs-html.txt`, `docs-doctest.txt`, `docs-doctest-python313.txt` and `docs-api.txt`. The original baseline milestone narrative below is historical; current numerical evidence is in this update and the refreshed reports.

Documentation readability follow-up: reformatted quickstart, all six guides and README examples with separated definitions/steps, vertical configuration arguments and expanded dictionaries. Added spacing between shell commands. Formatting preserved parsed Python syntax trees and every doctest's expected output/options. Strict HTML and all 163 executable documentation checks pass; the public API/parameter regression and Ruff checks also pass. Rebuilt local HTML and refreshed documentation evidence. No runtime code changed in this follow-up.

## Baseline and upstream audit

Extracted the six supplied design files into the existing empty `dspy-structure` Git repository. Read all five governing documents in full before implementation. No existing implementation or unrelated user changes were present. Used the parallel ownership requested in AGENTS/PLAN; integration and independent review were completed locally. This report records implementation validation before the initial GitHub publication.

Tested dependency pins: DSPy **3.5.0**, Optuna **5.1.0**, NumPy **2.5.5**, uv **0.13.10**. Full locked dependencies are in [uv.lock](uv.lock). Both Python **3.12.14** and **3.13.18** run the complete offline suite; supported Python range is 3.12–3.13. See [versions](evidence/versions.txt) and [secondary versions](evidence/versions-python313.txt).

Audited DSPy release tag `3.5.0`, commit `4e9db7a83e71e4c36315a2402ae7ffd0c6493404` (annotated tag object `c1c498fae08a331fd2057c1d68869d7ca2f94056`). Retained CONTRIBUTING, pyproject, pre-commit and relevant CI files in [evidence/upstream](evidence/upstream). The release process assigns wheel versions; tagged pyproject reads 3.4.1, while the installed wheel reports 3.5.0 and exposes native rich Choice. Source: [immutable release revision](https://github.com/stanfordnlp/dspy/tree/4e9db7a83e71e4c36315a2402ae7ffd0c6493404).

Copied exact Ruff selection, ignores, formatting, Python 3.10 Ruff target and applicable per-file conventions. Adapted paths and first-party identity; omitted irrelevant vendor/release settings. Added the required format hook. Pinned upstream Ruff 0.15.0, hooks v5.0.0 and ty 0.0.89; package-level pre-commit is 4.7.0. Coverage inherits **none** of upstream's broad exclusions. Scoped typing covers registry, budget and scoring, with upstream's three strict rules; dynamic DSPy signatures are outside that claim. CI uses these same commands/tools on Python 3.12 and 3.13 and uploads evidence.

## Milestone execution

| Milestone | Result | Executed evidence |
|---|---|---|
| M0 upstream validation | Passed | Retained `test_upstream_*` tests: native copy/traversal/serialization, Evaluate/errors/threads, Jev and generative HTTP adapters, Optuna hook order/storage/FixedTrial. Composition 4, evaluation 5 and decision 3 spikes passed before their workstream implementation; Optuna integration spike 5 passed before compile integration validation. |
| M1 composition | Passed | Initial 46 registry/resolver/native tests, later expanded to 71 composition/persistence checks after independent review; nominal identity, copy isolation, lazy factories, root/nested/container resolution, sharing, bounded recursion and exact replay. |
| M2 evaluation/compile | Passed | Initial 50 budget/scoring tests; 61 optimizer/upstream Optuna tests after integration. Real Random/TPE, enqueued optimum, native errors, SQLite resume, variable reservations, stopping, no-choice path and winner state. |
| M3 semantic/context | Passed | 38 targeted tests: both real native adapter routes with provider-HTTP mocks, 300 weighted draws, malformed evidence, history/context, middleware immutability, isolation and session teardown. |
| M4 persistence | Passed | Native full-program save/load in fresh process with Optuna/extension imports forbidden, selector-free inference, JSON state load after replay, real BootstrapFewShot on eligible uncompiled result, precompiled demos/flags. |
| M5 examples/benchmark | Passed | 7 example/harness tests; actual CLI output in `evidence/example.json`; measured 14-run benchmark in JSON/CSV with exhaustive reference and context ablations. |
| M6 review/quality | Passed | Full 234-test suites on both interpreters, separate coverage gates, Ruff lint/format, scoped ty, pre-commit and clean installation. Findings below have direct regressions. |

## Current acceptance matrix

| Gate | Result | Evidence |
|---|---|---|
| G01 install/imports | PASS | Final locked noneditable installation and isolated execution in [final install transcript](evidence/final-install.txt); [3.13 install](evidence/python313-sync.txt), `test_public_api.py` subprocess proves registry/choice imports do not load Optuna. |
| G02 registration | PASS | Registry, registration and default-registry tests: exact nominal classes, decorators, explicit isolation, duplicate IDs, frozen optimizer portfolios, fresh instances, optimized prototypes and unsafe-copy errors. |
| G03 native resolution | PASS | Resolver, typed integration and document-review tests: root/direct/container choices, every nested typed level, hierarchical/flat alternatives, branch IDs, inactive factories, bounds and hidden-location errors. |
| G04 sharing/isolation | PASS | Independent occurrences, explicit shared key/separate instances, object alias/same instance, ordinary aliases, unchanged student/prototypes and mutable-state failures. |
| G05 native Optuna | PASS | `test_optimizer.py`, `test_upstream_optuna.py`: actual Random/TPE and SQLite study lifecycle, explicit optimum, conditional params, native winner and custom/default scoring. |
| G06 native decision sampling | PASS | `test_upstream_decision.py`, `test_sampler.py`, integrated optimizer cases: real Choice/Predict/LM/adapter/provider to mocked HTTP bytes for Jev and generative routes; probabilities, malformed evidence and task isolation. |
| G07 middleware | PASS | `test_middleware.py`: bounded native complete-trial history plus best, descriptions/source opt-in, unavailable source, custom enrichment, history disabled and immutable core. |
| G08 scoring | PASS | `test_scoring.py`, integrated custom scorer cases: exact native Evaluate percentage parity, optional trace forwarding, finite scalar/JSON observations, common reservation contract. |
| G09 budgets | PASS | `test_budget.py`, `test_optimizer.py`: all modes, atomic concurrency, exceptions, reserve/release, swallowed breaches, unfunded semantic request bypass, no-valid-trial errors and bounded zero-call attempts. |
| G10 reconstruction/deployment | PASS | `test_persistence.py`, `test_resume.py`: actual current winner state, strict FixedTrial replay, native trusted save/load, search-free fresh-process inference and subsequent BootstrapFewShot. |
| G11 docs/examples | PASS | README, Sphinx reference/guides, migration map and five-task real-data cookbook; strict HTML, 275 executable documentation checks, 24 exports/102 parameters and all six original canonical CLI examples on both interpreters. |
| G12 benchmark | PASS | [raw JSON](evidence/benchmark.json), [CSV](evidence/benchmark.csv): 11 exhaustive architectures, Random/TPE/group TPE and four uniform semantic mock ablations, two seeds, equal budgets and per-trial measurements. |
| G13 final review | PASS | Independent source/spec review, fixes below; no deferred subsystem, custom execution engine, duplicate search lifecycle or production fake provider evidence. |
| G14 engineering quality | PASS | [pytest/JUnit](evidence/pytest.xml), [terminal result](evidence/pytest.txt), [coverage JSON](evidence/coverage.json), [separate threshold report](evidence/coverage-gate.json), [3.13 report](evidence/coverage-gate-python313.json), [Ruff](evidence/ruff-check.txt), [format](evidence/ruff-format.txt), [ty](evidence/ty-check.txt), [pre-commit](evidence/pre-commit.txt). |

## Original v1 commands and numerical evidence (historical)

Run from this repository with uv on PATH:

```sh
uv sync --locked --extra dev
uv run --locked --extra dev ruff check .
uv run --locked --extra dev ruff format --check .
uv run --locked --extra dev pre-commit run --all-files
uv run --locked --extra dev ty check
uv run --locked --extra dev pytest -q --cov=dspy_structure --cov-branch --cov-report=term-missing --cov-report=json:evidence/coverage.json --junitxml=evidence/pytest.xml
uv run --locked --extra dev python scripts/check_coverage.py evidence/coverage.json
uv run --locked --extra dev python -m examples.conditional --sampler semantic-mock --budget 3 --seed 0
uv run --locked --extra dev python -m benchmarks.run --seeds 0 1 --budget 20 --output evidence/benchmark.json
```

Primary result: **234 passed**, no skipped/xfail core tests. **837/846 statements = 98.9362%; 321/328 branches = 97.8659%**. Every module exceeds 85% statements; minimum is scoring at 96.6102%. Source-only coverage includes constructors, exceptions, imports and protocol declarations. No coverage exclusions or rule relaxations were added. Secondary interpreter runs the same suite and threshold check; its terminal/JUnit/JSON reports are retained separately. The native Optuna experimental group warning is expected and is not filtered.

Uncovered review: two TYPE_CHECKING imports each in sampler/middleware, two Protocol method bodies in scoring, the defensive final unresolved-choice assertion, and an objective-level fixed-cost guard already blocked by sequential precheck/callback. Remaining partial branches include Protocol declarations, a defensive slot-name condition and these guards. Critical invariant failure paths have direct tests; no artificial tests were added for unreachable defensive paths. See machine-readable missing lines/branches for exact locations.

The benchmark actually executed 14 runs × 20 trials = **280 search evaluations**, each 5 calls, totaling **1,400 search metric calls**, plus **55 exhaustive reference calls**. All policies reached the synthetic optimum 100 for seeds 0 and 1. Semantic mock runs each made 36 decision requests (288 total). Mock evidence is uniform and ignores context; prior/history/description/source ablations therefore intentionally produce identical selections. This is mechanics evidence, not semantic superiority. Both TPE policies ran beyond their 10-trial startup period. Elapsed time, best-so-far, unique architectures, native states, params and cumulative calls are retained; real token usage is unavailable for mocked HTTP evidence.

## Architectural decisions and review fixes

- Native DSPy traversal deduplicates aliases; a small alias-aware structural replacement helper supplements it. No new execution representation/runtime exists.
- Native DSPy copy fallback can share mutable state and split aliases. Reuse native copy, then validate isolation; reject unsafe fallback. Tests cover bound methods, inherited/private slots, objects with both dict/slots, container subclass attributes and unsupported mutable unordered state.
- Sets/frozensets in state support immutable builtin scalar atoms and exact tuples/frozensets recursively containing them. Other unordered members fail explicitly because their isolation cannot be validated safely without a separate copying framework.
- Native Jev naming is `typesafe:jev-latest` with `engine="lm15"`, model type auto. Generative decisions use a local native JSONAdapter. Both routes traverse actual rich Choice probability extraction; only HTTP transport bytes are mocked.
- Optuna categorical distributions have no arbitrary weights API; the semantic adapter uses standard NumPy weighted choice. Trial probability attrs are written through the existing live objective trial, avoiding private IDs and extra lifecycle hooks.
- Native Evaluate calls the metric with `(example, prediction)` and uses percentage scores. Program failures before a metric consume zero metric calls; caught metric errors still consume their invocation. Native failure-score/max-error policy is preserved.
- No reusable native reservation utility matched this contract. A small locked reservation counter enforces declarations, counts failed metrics and catches swallowed breaches.
- Revalidate scorer objectives/observations at the native storage boundary because nested dict/list observations can change after dataclass construction. Equivalent reversed/full candidate subsets now share canonical compatibility metadata.
- Current-run budgets on resume, first winner on ties, native trial caps, historical reconstruction and caller-provided revision responsibilities follow SPEC. Actual evaluated current winner state is retained; no program-wide compiled flag is added.
- Tests isolate native DSPy settings and fresh memory-only caches, close LMs and explicitly remove/dispose native SQLite sessions/engines. Python 3.13 exposed resource warnings; cleanup fixes were verified with `-W error::ResourceWarning` without warning filters.

## Original v1 environment notes, limits and unexecuted work (historical)

Windows `python` initially resolved to an unavailable Store shim and uv was absent. Created `.venv` with the bundled runtime. Sandbox cache permissions, setuptools' brace-containing redirected paths, Git shared-memory startup and Python version-link creation required approved command execution. Clean locked installation succeeded; a second interpreter was installed only inside `.python` with no registry/bin changes.

For local pre-commit, inherited empty Git credential-config values were lost by Windows child-process spawning. The quality invocation set process-local `GIT_CONFIG_COUNT=0` for local checks. Because this new repo's files are untracked, `GIT_INDEX_FILE=.quality-index; git add -A` supplied a temporary index to `pre-commit --all-files`; the user's real Git index was not staged. `PATH` included `.venv/Scripts`, and `UV_CACHE_DIR`/`PRE_COMMIT_HOME` pointed inside the workspace. CI runs ordinary checked-out tracked files and needs neither workaround.

Explicit scope limits: choices in arbitrary custom containers or structural cyclic tuples fail clearly; ordinary supported tuples and nonstructural cycles work. Mutable external resources/closures and arbitrary factory equivalence remain application obligations. Historical study replay preserves architecture, not unsaved evaluation-mutated state. Live providers require explicit authorization and native credentials; use the commands in `docs/EXAMPLES.md`. **No live/paid requests or live semantic benchmark were run.** Remote CI is configured but has not been triggered here. No unresolved mandatory gate blocker remains.
