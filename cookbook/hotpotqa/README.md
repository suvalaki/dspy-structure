# HotpotQA structural sampler comparison

This independent cookbook selects among **192 pre-existing programs** for
multi-hop question answering. It does not modify the AG News cookbook or its
running studies. Native Optuna selects a complete architecture; explicit nested
registry adapters construct its components; native DSPy executes and evaluates it.

The four stages offer 4 evidence selectors, 3 evidence representations, 4 answer
strategies and 4 verification strategies. Every candidate has the same runtime
contract: a question plus supplied paragraphs goes in; an answer and supporting
sentence references come out. The authored implementation catalog explains each
choice to the separate native decision model.

## Inspect without inference

```sh
uv run --locked --project cookbook/hotpotqa python -m dspy_structure_cookbook_hotpotqa
uv run --locked --project cookbook/hotpotqa python -m dspy_structure_cookbook_hotpotqa --help
```

Import, help and default inspection read no dataset, create no cache, and call no
model. Execution requires `--run` and explicit task/native decision model
configuration. `--data-file` selects the local dataset; its conventional default
is `hotpot_dev_distractor_v1.json` in the working directory. The script visibly configures DSPy's native
cache; the library does not provide a result/subtree cache. Task outputs can be
reused through the task model's native cache, while decision caching is disabled.

For the installed local models, a bounded execution command is:

```sh
uv run --locked --project cookbook/hotpotqa python -m dspy_structure_cookbook_hotpotqa --run --data-file /absolute/path/hotpot_dev_distractor_v1.json --task.model qwen2.5:3b --task.provider ollama --task.base-url http://127.0.0.1:11434/v1 --decision.model tev1-benchmark-32k:0.8b --decision.base-url http://127.0.0.1:11434 --ensemble.n 8 --ensemble.permutation random --ensemble.aggregation mean_probability --ensemble.permutation-seed 7 --selection-size 4 --test-size 4 --trials 3 --seeds '[7]' --output evidence/hotpotqa-pilot-ensemble-v4 --cache-dir build/hotpotqa-task-cache --mlflow-uri http://127.0.0.1:5000
```

`task.provider` explicitly selects DSPy's existing native chat dialect; it is
not inferred from the URL. For Ollama, use `--task.provider ollama`: the pinned
native provider sends `max_tokens`, which Ollama honors. The `openai` dialect
remains available for other compatible servers and sends
`max_completion_tokens`. Merely pointing that dialect at Ollama did not enforce
the output limit in the first pilot. The client uses the same configured
`/v1/chat/completions` URL and raw task model ID, with no custom transport or
upstream SDK modification. The native System One decision client is unchanged.

The installed task runner currently has a 4,096-token context, separate from the
decision model's 32K context. The pilot must record any server-side truncation of
the ten paragraphs and instructions. A valid answer alone does not demonstrate
that the model received every supplied paragraph.

The Tev tag here is an already provisioned local context alias, not a model the
script downloads. Choose a fresh output directory; existing output is preserved.
These tiny bounds test execution, not search efficiency. Leave out `--mlflow-uri`
to run without tracking; explicitly enabled local plot generation still works.

## Configure the decision ensemble explicitly

The current protocol is `hotpotqa_complete_architecture_v4`. Its Decision policy
uses `EnsembleDecisionSampler`, a thin `DecisionSampler` subclass. The existing
context middleware prepares one shared choice request, then the configured
native DSPy predictor presents those choices in several orders and pools their
probabilities. Native Optuna still makes one weighted choice and evaluates one
constructed program per trial. Random and TPE keep their native sampling policies.
The same 192 task architectures, nested adapters and answer-F1 objective remain.

`HotpotSettings.ensemble` is an explicit typed settings group:

```python
from dspy_structure_cookbook_hotpotqa.settings import EnsembleSettings, HotpotSettings

settings = HotpotSettings(ensemble=EnsembleSettings(
    n=8,
    permutation="random",              # Or "balanced" rotations.
    aggregation="mean_probability",    # Or "mean_log_probability" pooling.
    permutation_seed=7,                 # Separate from the sampler's draw seed.
))
```

These settings appear in inspection and the recorded plan. The default is eight
seeded random presentations and an arithmetic probability mean. The recipe
constructs `EnsembleDecisionSampler` explicitly with the selected permutation and
aggregation strategy; no middleware stage silently enables the ensemble.
Synchronous dispatch reuses native `dspy.Ensemble(size=None)` to run every member
and collect its output; the specialized predictor then aligns IDs and pools the
distributions. An empty dispatcher is compiled once at predictor construction,
then isolated with native `Module.deepcopy` and bound to prepared members per
call. No optimizer is compiled inside `forward`. The temporary bound callables
are not separately prompt-optimized modules. The async predictor path awaits
native members sequentially because upstream Ensemble has no async forward
method. Native DSPy owns each member's inference, cache and traces; there is no
added logging or transport layer.

Eight member predictions count as one logical sampler decision, not eight
objective trials. Decision caching remains off. Eight balanced presentations do
not give full position coverage for 192 choices, and neither pooling strategy
guarantees better search or calibrated probabilities. The [ensemble guide](../../docs/guides/decision_ensemble.rst)
explains the formulas, conditional guarantees and offline example.

## Make citation outputs explicit

The task program still returns the official shape: an answer and supporting
`(title, sentence_index)` pairs. Internally, model-facing stages use named citation
objects, so the title and sentence number have separate fields. Evidence rendering
identifies the exact original title and zero-based sentence number explicitly;
selection retains the original sentence indices. For example, a model-facing
answer has this shape:

```json
{"answer": "Paris", "supporting_facts": [{"title": "Example article", "sentence_index": 0}]}
```

The public root returns that reference as `("Example article", 0)` unchanged.

Every task predictor requests its Pydantic output schema through DSPy's native
`response_format` support. The common citation-array cap is eight, checked
against the prepared eligible cohort before this pilot. Answers, reasoning,
facts and subquestions use ordinary `str` fields, without scalar character bounds
or text aliases. Prompts ask for concise text; those requests are guidance, not
schema-enforced character limits. The pilot keeps the explicit native
`max_tokens=1024` output budget. These shared conditions are not sampler choices. The native provider sends the schema to the
server; no custom response parser, citation repair or extra generation retry is
added, and the output-token budget is not raised to mask malformed responses.

The schema constrains object shape, field types and citation-array size. It does not establish that a cited title or
sentence is the correct evidence. Predicted source values are preserved when
converted back to official pairs; incorrect values remain incorrect for scoring.
No reference answer or gold supporting fact is supplied to a predictor or decision
model. The generic evaluator remains fail-fast by default; the cookbook script
explicitly scores selected malformed task outputs as described below.

## Data and scoring

Use the official [HotpotQA distractor development data](https://hotpotqa.github.io/)
as an explicit local JSON file. Its question contexts contain ten Wikipedia
paragraphs. Data acquisition is a separate operation; the script never downloads
a dataset automatically. Retain the dataset's CC BY-SA 4.0 attribution and license
when redistributing it. Do not commit downloaded data, local settings or outputs.

The loader rejects invalid gold sentence references rather than silently fixing
or dropping rows. The development data used for this pilot contains one such row,
`5ae61bfd5542992663a4f261`, whose reference index is 902. Pilot preparation keeps
the original download, records its hash and that exclusion, and writes a separate
7,404-row eligible file. Supply that prepared file to `--data-file`.

Each seed produces disjoint selection and held-out rows, shared by all samplers
within that seed. Row IDs and content hashes record the actual partitions.
Different seeds can overlap. Gold answers and supporting facts are used only by
evaluation, never as task/decision inputs. Answer F1 is the optimization objective;
exact match, supporting-fact and joint metrics accompany assessment. Formulas
follow the authors' [evaluation script](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py).

## Choose how task failures are scored

`execute(..., error_policy=None)` and `evaluate(..., error_policy=None)` retain
strict propagation. Error handling is a separate, explicit application strategy,
not a model setting or a tracing callback. The CLI script visibly supplies
`ScoreFailure(exceptions=(AdapterParseError,), score=0.0)` and exposes that same
policy descriptor during inspection. For a programmatic run, after configuring
native caching and DSPy autologging as in `study.py`, the choice is explicit:

```python
from dspy.utils.exceptions import AdapterParseError

from dspy_structure_cookbook_hotpotqa.callbacks import MLflowCallback, StudyArtifactsCallback
from dspy_structure_cookbook_hotpotqa.error_policy import ScoreFailure
from dspy_structure_cookbook_hotpotqa.first_task_trace import FirstTaskTrace
from dspy_structure_cookbook_hotpotqa.objective_reporting import ConditionalObjective
from dspy_structure_cookbook_hotpotqa.run import execute

report = execute(
    settings,
    callbacks=(
        MLflowCallback(settings.mlflow_uri, settings.experiment_name, objective=ConditionalObjective(scale=100)),
        FirstTaskTrace(),
        StudyArtifactsCallback(),
    ),
    error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0.0),
)
```

Only the actual task call is inside the exception boundary. In this example, a
task `AdapterParseError` produces a typed `FailedPrediction` sentinel with an
empty answer and no citations; it is not repaired or reported as a valid answer.
The example stays in the denominator and receives zero answer F1. Evaluation
continues to the next example. Unmatched exceptions, programming errors outside
that selected task boundary, metric failures, logging failures and connection
errors propagate. `KeyboardInterrupt` is never handled by `ScoreFailure`.
There is no new retry, parser, coercion or model/token-budget change.

`score` is a finite fractional value in `[0, 1]`, not a percentage. A nonzero
configured value contributes only to the answer-F1 objective for that failed
example; answer exact match, supporting-fact and joint scores remain zero. The
CLI uses `0.0`. Native `Evaluate(max_errors=1)` still stops on unhandled failures;
the strategy converts only matched task failures before they reach that path.

Each evaluation report includes `failed_examples` and typed `failures` with the
zero-based example index, optional example ID, exception type/message and
fractional assigned score. `StudyReport.error_policy` records the selected
exception classes and score, or `None` for strict propagation. MLflow records the
policy parameters and failure counts alongside the scores; report JSON artifacts
retain failure details rather than treating their text as numeric metrics.

If the audited first task fails with a handled exception, its native trace stays
**ERROR**, with `expected_answer` and its assigned `metric` (`0.0` for the CLI
policy). That records a failed task which was scored, not a successful model
answer. Later examples remain untraced. Existing experiment 21 and its fail-fast
outcomes, native traces, partial artifacts and cache remain unchanged. Adding this
policy is an offline implementation change; it does not start another run.

## Inspect failure counts and modalities in MLflow

The existing `MLflowCallback` logs failure reliability alongside answer quality;
no additional callback or policy is needed. Trial and held-out runs expose
`evaluated_examples`, `failure_count` and fractional `failure_rate`. For native
parse failures, `failure_count.adapter_parse_error` and
`failure_rate.adapter_parse_error` are readable metric keys. Healthy evaluations
with a positive example count explicitly record zero for those parse-error
metrics, so zero failures can be distinguished from missing observations.

Optimization runs aggregate `selection.*` separately from `heldout.*`. The study
parent has the same totals across samplers and also `random.selection.*`,
`random.heldout.*`, `tpe.selection.*`, `tpe.heldout.*`, `decision.selection.*` and
`decision.heldout.*`. For example, compare
`decision.selection.failure_rate.adapter_parse_error` with the corresponding
Random and TPE metrics. Every rate is **total failures divided by total evaluated
examples**, not a mean of trial rates; selection and held-out denominators are
never combined. Partial runs include only available `EvaluationReport` objects.
With no reported evaluations/examples, counts are zero and rates are absent:
that is missing reliability evidence, not an observed zero failure rate. A fatal
evaluation that returned no report does not contribute a guessed partial count.

Other observed exception classes use their fully qualified type as the metric
suffix when the name is valid and short enough for MLflow. Invalid or long names
use a deterministic hashed label. The JSON tags `failure_modalities` (sorted
labels) and `failure_types` (label to sorted exact exception names) retain the
mapping. Aggregated tags use the same split/sampler prefixes as their metrics.
Raw exception messages stay in the existing report JSON artifacts, not tags.

An unhandled exception leaving a logging scope is a different event from a
handled, scored task failure: the run is **FAILED**, tagged
`failure_modality=unhandled_exception` and its fully qualified `error_type`.
Pruning remains **KILLED**, tagged `failure_modality=pruned`, and is not counted
as a failed sample. If writing those diagnostic tags also fails, that logging
failure does not replace the original exception. Existing experiments are not
backfilled or reclassified by this future-run logging behavior.

## Report the objective conditional on task execution

The script explicitly configures the existing logging callback with
`MLflowCallback(..., objective=ConditionalObjective(scale=100))`. Generic
`MLflowCallback` construction defaults to `objective=None`, which adds no such
summary. This is reporting only: native Optuna still receives the original
answer-F1 objective, including assigned failure scores, and selects the same
winner. Conditional scores are not a second optimization objective.

The default reducer averages the already-returned native metric values. It
reports `objective` over all examples and `conditional_objective` over examples
that raised **no handled task exception**. Only typed `FailedPrediction` rows are
removed; ordinary wrong answers and invalid citations remain in this cohort.
For example, scores `1`, `0` and a handled error scored `0` yield an overall mean
of `33.33%` and a conditional mean of `50%`, with support counts three and two.
The explicit `scale=100` converts fractional HotpotQA scores to percentage points.

Each trial and held-out run logs `objective_examples` and
`conditional_objective_examples` alongside the defined scores. If every example
failed, `conditional_objective` is undefined and omitted, with conditional support
zero. With no observations, both scores are omitted; no empty-set zero is
invented. The optimization run's `best_objective` and
`best_conditional_objective` describe the **actual selected winner**, and
`heldout_objective`/`heldout_conditional_objective` describe its held-out result.
The callback does not select a different winner by conditional performance or
average non-mean trial summaries into a pooled study score.

For a non-mean metric, provide a deterministic, read-only reducer rather than
trying to reconstruct it from a single aggregate score. Each
`ObjectiveObservation` supplies the original `example`, `prediction` and metric
`score`. For example, this reducer reports corpus-level supporting-fact F1 from
the existing predictions instead of averaging their per-example F1 values:

```python
from collections.abc import Sequence

from dspy_structure_cookbook_hotpotqa.objective_reporting import ConditionalObjective, ObjectiveObservation


def corpus_support_f1(rows: Sequence[ObjectiveObservation]) -> float:
    overlap = predicted_count = expected_count = 0
    for row in rows:
        predicted = set(map(tuple, row.prediction.supporting_facts))
        expected = set(map(tuple, row.example.supporting_facts))
        overlap += len(predicted & expected)
        predicted_count += len(predicted)
        expected_count += len(expected)
    denominator = predicted_count + expected_count
    return 2 * overlap / denominator if denominator else 0.0


reporter = ConditionalObjective(aggregate=corpus_support_f1, scale=100)
callback = MLflowCallback(settings.mlflow_uri, settings.experiment_name, objective=reporter)
```

That example changes only the reported statistic; the HotpotQA optimizer still
uses its ordinary answer F1. Reducers perform no inference and must not mutate
the raw examples or predictions. This is an authoring contract: the frozen
observation record does not deep-freeze those original objects. Reports store the numeric `objective_summary`,
not those transient objects. `StudyReport.objective_reporting` and MLflow
parameters `objective_aggregate`/`objective_scale` record the reducer identity
and output scale. This isolated amendment does not alter the active experiment
22, its frozen sources or any historical metrics. Enabling the callback for a
new run does not backfill historical metrics.

## Audit the first task example

The script explicitly adds `FirstTaskTrace()` after `MLflowCallback` when
`--mlflow-uri` is supplied and decision tracing is enabled. Each trial gets one
complete task trace for its first selection example, and each held-out evaluation
gets one for its first example. The trace includes the original task root and all
of its nested component/model calls. Every remaining example is still evaluated
and scored, but its task trace is suppressed. Decision traces and trial metrics
remain enabled. `--no-decision-traces` disables both decision and task traces;
omitting MLflow omits this callback entirely.

The construction is ordinary application setup, visible in `study.py`:

```python
import mlflow

from dspy_structure_cookbook_hotpotqa.callbacks import MLflowCallback, StudyArtifactsCallback
from dspy_structure_cookbook_hotpotqa.first_task_trace import FirstTaskTrace
from dspy_structure_cookbook_hotpotqa.objective_reporting import ConditionalObjective

mlflow.dspy.autolog(
    log_traces=True,
    log_traces_from_eval=False,
    log_compiles=False,
    log_evals=False,
)
callbacks = (
    MLflowCallback(settings.mlflow_uri, settings.experiment_name, objective=ConditionalObjective(scale=100)),
    FirstTaskTrace(),
    StudyArtifactsCallback(),
)
```

The first task call runs once outside native `Evaluate`, where DSPy autologging
can trace it. A temporary evaluation-local wrapper returns that already-produced
prediction for the first item, then calls the original program for the remaining
items. Native `Evaluate` scores every example once. There is no extra inference,
cross-trial result cache, global tracing toggle, SDK patch or custom span/logger.
The selected program remains the original module; the wrapper and trace observer
are discarded after this evaluation. A native model-cache hit still produces the
first task's audit trace, even when no model HTTP request is needed.

In MLflow, open the trial's or held-out run's **Traces** tab. The retained task
trace is tagged `trace_role=task`, `audit_policy=first_example` and
`split=selection` or `split=heldout`, with sampler, seed and trial number where
applicable. Its session identifies the owning run and split. The **Expectations**
column contains `expected_answer`; after a successful evaluation, **Assessments**
contains that example's `metric`. Reference answers are trace annotations, never
model inputs. The observer captures the exact task root trace ID, so later
untraced examples cannot overwrite its score or annotate a decision trace.

For an unhandled failure, native fail-fast behavior is unchanged. If the first
task fails, its error trace and reference answer are retained. If a later task
fails, the first trace keeps its reference, but its metric can remain absent
because native `Evaluate` did not return a complete result. A handled task failure
instead receives the explicitly configured score described above. The callback
does not invent a score or attach a later example's assessment to that trace.

Keep `log_traces_from_eval=False` and `log_evals=False` with this callback.
Tracing all native evaluation calls and merely hiding later traces is unsafe in
the pinned SDK: its metric wrapper can reuse the last retained trace ID.
`FirstTaskTrace` rejects that incompatible setup before task inference.

## Read the experiment honestly

Random, TPE and the ensemble Decision policy receive the same complete categorical domain and
equivalent construction. Decision middleware excludes completed architectures;
native Random/TPE can repeat. This compares semantic guidance **together with**
decision-only exclusion, not an isolated semantic effect. Attempt budgets count
repeated/failed trials too; smaller budgets can leave TPE in its startup phase.

The explicit callback tuple in the script enables terminal local study plots and,
when requested, native MLflow logging. One study parent owns trial, assessment and
optimization children, with seed as a parameter. Native DSPy autologging supplies
decision traces and the explicitly enabled first-example task audits described
above. Earlier pilots that suppressed all task traces retain that historical
meaning. Plotting is an explicitly enabled callback, not an intrinsic
registry/sampler behavior.

The initial attempt timed out during task generation before any decision-model
call. Its failed MLflow experiment and partial reports/plots are preserved.
The native Ollama attempt then exercised the 192-choice decision path but failed
when a task answer repeated citation tuples until its output cap. Its completed
scores, failed trial and partial artifacts are retained too. The structured
v2 attempt completed Random's selection and held-out evaluation, then failed when
an unnecessary scalar text alias rejected the legitimate JSON string `"2005"`
during TPE. Protocol `hotpotqa_complete_architecture_v3` uses plain scalar strings
with the same named citations and native schema, and a new experiment/output/cache.
The cookbook adds no scalar coercion or parser; it reuses DSPy's ordinary string
handling. These attempts are not pooled with one another or with the AG News study.

The local pilot checks executable paths, valid outputs, native decision
probabilities and score variation. It cannot establish sampler superiority. A
35-seed, 64-attempt-per-sampler study contains 6,720 trial attempts; that larger
campaign is not started by this cookbook's default command.

The user-authorized v4 restart plan retains seeds 2000–2034, paired seed-dependent
200 selection/400 held-out questions, 64 native attempts per sampler, TPE startup
10 and no target. It retains the installed local Qwen/Tev models, task generation
seed 7, the existing native task disk cache, decision cache off and decision traces
only. The v3 worker must stop before the v4 campaign starts after verification;
the new campaign uses a fresh experiment, parent and output. Existing v3
experiments, completed scores, interrupted records and artifacts stay preserved.
They are not pooled with v4 because the decision policy has changed. This is a
restart under a new protocol, not a claim of native Optuna checkpoint resumption
or a result of the new ensemble.

The later Llama comparison and its UTF-8 launcher restart keep separate records
from those Qwen conditions. Enabling first-example auditing requires the amended
runner, so a frozen active study is paused before the amended campaign starts.
Existing scores, traces, partial artifacts and native cache contents are
preserved. These runners use in-memory native Optuna studies; their reports do
not contain sampler RNG state or the retained winner instance. A restart uses a
fresh native study from trial zero with the same splits, settings and cache,
rather than claiming exact checkpoint continuation or importing old scores as
new observations.
