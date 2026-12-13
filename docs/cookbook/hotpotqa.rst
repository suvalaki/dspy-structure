HotpotQA: nested multi-hop architectures
========================================

``cookbook/hotpotqa`` is a separate application for selecting pre-existing
multi-hop question-answering programs. The `HotpotQA distractor task
<https://hotpotqa.github.io/>`_ supplies a question and ten Wikipedia paragraphs,
with gold answers and sentence-level supporting facts for evaluation. It is a
harder structural-selection task than four-way news classification.

Define the fixed search space
-----------------------------

The 192 complete architectures combine four nested strategies:

.. list-table:: Pre-existing strategy choices
   :header-rows: 1

   * - Component
     - Options
   * - Evidence selection (4)
     - All paragraphs; lexical top four; lexical top six; two-hop selection
   * - Representation (3)
     - Original passages; selected sentences; structured facts
   * - Answering (4)
     - Direct; chain of thought; subquestion decomposition; independent answers and resolution
   * - Verification (4)
     - None; evidence-support check; answer critique; independent re-answer and reconciliation

Each full choice is an ordinary registered root variant. Its deterministic
adapter replays the exact nested selection with a native ``FixedTrial``. Child
adapters construct authored ``TypedModule`` implementations. No source generation,
prompt rewriting, inference-time structural selection or nested optimization is
introduced. The runtime output contract includes ``answer`` and
``supporting_facts`` for every candidate.

The decision model receives the complete architecture-to-component map and
authored component descriptions through the existing core middleware. Question
contexts and gold evaluation labels are not added to that evidence implicitly.
Gold answers and supporting facts remain outside program inputs.

Configure the native decision ensemble
--------------------------------------------

The current protocol is ``hotpotqa_complete_architecture_v4``. Its Decision policy
explicitly constructs ``EnsembleDecisionSampler`` with the recipe's existing
context middleware. This thin ``DecisionSampler`` subclass prepares the shared
context once and uses ``EnsembleDecisionPredictor`` internally. Native Optuna
still selects one program per trial through one seeded weighted draw from the
pooled probabilities. The 192 task programs, nested adapters and objective stay
the same. Random and TPE retain native sampling.

.. code-block:: python

   from dspy_structure_cookbook_hotpotqa.settings import EnsembleSettings, HotpotSettings

   settings = HotpotSettings(ensemble=EnsembleSettings(
       n=8,
       permutation="random",              # Or "balanced".
       aggregation="mean_probability",    # Or "mean_log_probability".
       permutation_seed=7,
   ))

The typed ``ensemble`` group is visible in CLI inspection and the recorded plan.
Its default is eight random presentations and an arithmetic probability mean.
Permutation randomness is separate from the sampler's weighted-draw seed.
Choice restriction preserves the configured predictor; no middleware stage
silently enables an ensemble or moves choices outside the nested programs.

Synchronous dispatch reuses native ``dspy.Ensemble(size=None)`` to run every
member and collect outputs. The specialized predictor then aligns candidate IDs
and applies the selected probability pool. An empty dispatcher is compiled once
at predictor construction, copied through native ``Module.deepcopy`` and bound
to prepared members per call. No optimizer is compiled inside ``forward``. Its
temporary bound callables are not separately prompt-optimized modules. Upstream
Ensemble has no async forward, so the async predictor path awaits native members
sequentially and pools afterward. Native DSPy retains inference, caching and
tracing; no custom transport or logging layer is added.

Eight native member predictions are one logical decision, not eight objective
trials. Decision caching is off; task caching remains on. Eight balanced members
do not cover every position in a 192-choice question. Pooling is not a guarantee
of better search or calibrated confidence. See :doc:`../guides/decision_ensemble`
for the mathematics and runnable offline lesson.

Make model-facing citations explicit
------------------------------------

The root program returns the official answer and ``(title, sentence_index)``
supporting-fact pairs. Internal predictors instead use bounded named citation
objects, with separate ``title`` and ``sentence_index`` fields. Evidence text
explicitly marks the original paragraph title and zero-based sentence number;
selection does not renumber retained source sentences. A model-facing answer is
structured as follows:

.. code-block:: json

   {"answer": "Paris", "supporting_facts": [{"title": "Example article", "sentence_index": 0}]}

The root converts the reference to ``("Example article", 0)`` unchanged.

Every task predictor supplies its Pydantic output schema through native DSPy
``response_format`` support. The same eight-citation-array cap applies to every
architecture and was checked against the prepared eligible cohort. Answers,
reasoning, facts and subquestions use plain ``str`` fields without scalar text
aliases or schema character limits. Requests for concise text are prompt guidance.
The pilot retains its native ``max_tokens=1024`` output budget. These shared task
conditions are not search variables. No custom transport/parser, citation repair,
looser parsing, increased output budget or extra model retry is introduced.

The schema enforces object shape, field types and citation-array size, not evidence correctness. Conversion
back to official pairs preserves the predicted title and index exactly. Wrong
references remain wrong when scored. Gold answers and supporting facts stay out
of both task and decision inputs. Generic evaluation remains fail-fast by default;
the CLI's explicit task-failure policy below assigns zero to selected malformed
task outputs without repairing them.

Define data and objective
-------------------------

The dataset path is explicit. The application never downloads data on import,
inspection or execution. Use the official distractor JSON and preserve its
CC BY-SA 4.0 license and attribution if redistributing it. Keep downloaded rows,
local settings, cache and generated reports out of Git commits.

Each seed selects disjoint selection and held-out rows, stratified by bridge and
comparison question types. The three samplers share that same pair. Provenance
records the actual seed, IDs and hashes; cross-seed overlap is permitted and does
not imply independent datasets. The primary objective is mean answer token F1.
Exact match, supporting-fact and joint metrics use the authors' `official scoring
conventions <https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py>`_.
Held-out rows assess the selected winner separately and never select it.

Run a bounded pilot first
-------------------------

.. code-block:: powershell

   uv run --locked --project cookbook/hotpotqa python -m dspy_structure_cookbook_hotpotqa
   uv run --locked --project cookbook/hotpotqa python -m dspy_structure_cookbook_hotpotqa --help

Both commands are offline inspection. An execution request must explicitly supply
``--run`` and configured task/decision clients. ``--data-file`` selects the local
JSON; its conventional default is ``hotpot_dev_distractor_v1.json`` in the current
working directory. Pydantic
Settings/CliApp describe the bounds structurally. The cookbook script visibly
configures native DSPy caching before running; cache behavior does not become an
intrinsic ``dspy-structure`` feature. Use task cache on and decision cache off for
the local pilot.

For an already provisioned local Ollama and MLflow setup, the bounded pilot can
be requested explicitly:

.. code-block:: powershell

   uv run --locked --project cookbook/hotpotqa python -m dspy_structure_cookbook_hotpotqa --run --data-file C:/data/hotpot_dev_distractor_v1.json --task.model qwen2.5:3b --task.provider ollama --task.base-url http://127.0.0.1:11434/v1 --decision.model tev1-benchmark-32k:0.8b --decision.base-url http://127.0.0.1:11434 --ensemble.n 8 --ensemble.permutation random --ensemble.aggregation mean_probability --ensemble.permutation-seed 7 --selection-size 4 --test-size 4 --trials 3 --seeds '[7]' --output evidence/hotpotqa-pilot-ensemble-v4 --cache-dir build/hotpotqa-task-cache --mlflow-uri http://127.0.0.1:5000

``task.provider`` explicitly chooses DSPy's existing native chat dialect; the
application does not infer it from an endpoint URL. Use ``ollama`` for this local
pilot: the pinned native provider sends the ``max_tokens`` limit Ollama honors.
The default ``openai`` dialect remains available for other compatible servers,
but emits ``max_completion_tokens``, which did not enforce the output bound on
this local Ollama during the initial attempt. Both use the configured
``/v1/chat/completions`` endpoint and raw task model ID. No custom transport or
upstream SDK change is added, and native decision requests remain unchanged.

Replace the data path with the actual local file and use a fresh output directory.
The Tev name denotes an existing local context alias; the cookbook provisions
neither models nor services. Omitting ``--mlflow-uri`` disables tracking without
removing explicitly enabled local plots.

The first attempt timed out in task generation before any decision-model call;
its failed experiment and partial artifacts are retained. The native Ollama
attempt then exercised full-architecture decisions but failed on repeated,
truncated citation tuples. Its actual completed scores, failed trial and partial
artifacts are preserved. The structured v2 retry completed Random's selection and held-out evaluation,
then failed in TPE when an unnecessary scalar text alias rejected the valid JSON
string ``"2005"``. Protocol ``hotpotqa_complete_architecture_v3`` restores ordinary
scalar strings while retaining named citations and native JSON schema. It adds no
scalar coercion, custom parser or SDK change. New output/tracking records preserve
all failed attempts; do not pool these pilots with each other or with AG News. This remains a small execution and score-spread check using installed
local Qwen and native Tev models. No cloud model, model download or service change
is required. The 192-choice request must fit the configured native model context;
check the actual prepared request before drawing benchmark conclusions. A tiny
pilot cannot establish either sampler's efficiency.

The user-authorized v4 restart plan retains seeds 2000–2034, 64 native attempts
per sampler, TPE startup 10, no target and paired seed-dependent 200 selection/400
held-out rows. It uses the same installed local Qwen/Tev models, task generation
seed 7 and existing native task disk cache, with decision caching off and
decision traces only. The v3 worker must stop before the verified v4 campaign
starts. A new experiment, study parent and output keep the changed decision
policy separate; all older v3 records, scores and partial artifacts are preserved.
The design contains 6,720 attempts. Restarting from trial zero under v4 is not
native Optuna checkpoint resumption, and historical v3 outcomes must not be pooled
with v4. This describes the authorized plan, not a completed ensemble result.

The installed task runner's 4,096-token context is a separate bound from Tev's
32K decision context. Ten supplied paragraphs plus instructions can exceed the
task bound. Record any server-side input truncation in the pilot's limitations;
a successful response alone does not prove the full evidence reached the model.

Inspect records and plots
-------------------------

The script explicitly enables its study-artifact callback, with optional MLflow
callback logging. One native MLflow study parent owns direct trial, assessment
and optimization children. Seed remains a parameter. Native DSPy autologging
records decision calls and the explicitly enabled first-example task audits
described below, while preserving every trial score/configuration. Earlier
pilots that suppressed all task traces keep their historical meaning. No custom
transport or tracing layer is added. Existing AG News experiments and services
are left unchanged.

Recorded attempts produce best-so-far curves for individual seeds and their
aggregate, including honest partial/failed results. Decision middleware excludes
already completed architectures; native Random/TPE may repeat. Report both
attempted trials and unique coverage so that this policy distinction remains
visible. No positive semantic-sampler performance claim follows from working
execution or from cached task responses.

Choose an explicit task-failure policy
--------------------------------------

The generic ``execute`` and ``evaluate`` functions default to
``error_policy=None``, which propagates failures. The CLI script explicitly
constructs ``ScoreFailure(exceptions=(AdapterParseError,), score=0.0)`` and shows
the same policy descriptor during inspection. This is application evaluation
policy, separate from task model settings and logging callbacks.

After setting up native caching and DSPy autologging as in ``study.py``, a
programmatic run makes that choice explicit:

.. code-block:: python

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

Only the actual task call is inside the selected exception boundary. In this
example, a task ``AdapterParseError`` becomes a typed ``FailedPrediction`` with
an empty answer and no citations. It is not repaired or counted as a valid
answer. The example remains in the denominator with zero answer F1, and
evaluation continues. Unmatched exceptions, programming errors outside the
selected task boundary, metric/logging failures and connection errors propagate.
``KeyboardInterrupt`` is never handled. The policy adds no retry, parser,
coercion or model/token-budget change.

The assigned ``score`` is a finite fraction in ``[0, 1]``, not a percentage.
Nonzero values apply only to the failed example's answer-F1 objective; its exact
match, supporting-fact and joint scores remain zero. The CLI uses ``0.0``.
Native ``Evaluate(max_errors=1)`` still stops on unhandled failures: matched task
failures are converted before they reach that path.

Evaluation reports contain ``failed_examples`` and typed ``failures`` entries
with the zero-based example index, optional example ID, exception type/message
and fractional assigned score. ``StudyReport.error_policy`` records selected
exception classes and score, or ``None`` for strict propagation. MLflow logs
policy parameters and numeric failure counts with the scores; report JSON
artifacts retain the failure details.

When the first audited task raises a handled exception, its native trace stays
**ERROR** and receives ``expected_answer`` plus its assigned ``metric`` (zero
for the CLI). It records a scored failure, not a successful model answer. Later
examples remain untraced. Experiment 21's existing fail-fast outcomes, traces,
partial artifacts and cache remain preserved. This offline implementation does
not launch another study or change historical scores.

Inspect failure modalities in MLflow
------------------------------------

The existing ``MLflowCallback`` records failure reliability alongside answer
quality; this adds no callback type or failure policy. Trial and held-out runs
have ``evaluated_examples``, ``failure_count`` and fractional ``failure_rate``.
Native parse failures use readable ``failure_count.adapter_parse_error`` and
``failure_rate.adapter_parse_error`` metrics. Healthy positive-sized evaluations
explicitly log zero for these parse-error metrics, distinguishing observed
success from missing data.

Optimization runs keep ``selection.*`` and ``heldout.*`` summaries separate.
The study parent contains the same totals across all samplers plus
``random.selection.*``, ``random.heldout.*``, ``tpe.selection.*``, ``tpe.heldout.*``,
``decision.selection.*`` and ``decision.heldout.*``. For instance,
``decision.selection.failure_rate.adapter_parse_error`` can be compared with the
corresponding Random and TPE metrics. Rates use total failures divided by total
evaluated examples, never an average of trial rates or a mixture of selection
and held-out rows. Partial summaries include only available
``EvaluationReport`` objects. With no reported evaluations/examples, counts are
zero and rates are absent, not a claim of zero failure probability. A fatal
evaluation returning no report contributes no guessed partial denominator.

Other observed exceptions use fully qualified type names as metric suffixes
when valid and short enough; invalid or long names receive deterministic hashed
labels. JSON tags ``failure_modalities`` (sorted labels) and ``failure_types``
(label to sorted exact type names) preserve their identities. Aggregated tags
carry the corresponding split/sampler prefixes. Exception messages remain in
the existing report JSON artifacts, never these tags.

Unhandled scope exceptions retain native **FAILED** status and tags
``failure_modality=unhandled_exception`` plus a fully qualified ``error_type``.
Pruning remains **KILLED**, tagged ``failure_modality=pruned``, and is not a failed
sample. Failure to log these diagnostic tags cannot replace the original
exception. This future-run behavior does not backfill or reclassify existing
experiments.

Report the conditional objective explicitly
-------------------------------------------

The script visibly enables reporting through the existing
``MLflowCallback(..., objective=ConditionalObjective(scale=100))``. Generic
construction defaults to ``objective=None`` and adds no objective summary.
Native Optuna still receives ordinary answer F1 including assigned task-failure
scores, and keeps the same winner. Conditional reporting is not another
optimization objective.

The default reducer averages existing native metric values over all examples
(``objective``) and over examples with no handled task exception
(``conditional_objective``). Only typed ``FailedPrediction`` rows are removed
from the latter cohort; wrong answers and invalid citations remain. Scores
``1``, ``0`` and a handled failure assigned ``0`` give ``33.33%`` overall and
``50%`` conditional, with supports three and two. Explicit ``scale=100`` converts
fractional HotpotQA values to percentage points.

Trial and held-out runs retain ``objective_examples`` and
``conditional_objective_examples``. An all-failed cohort omits the undefined
``conditional_objective`` with support zero. No observations omit both scores;
an empty cohort is not reported as a fabricated zero. Optimization
``best_objective``/``best_conditional_objective`` describe the actual selected
winner, not a different winner chosen by conditional performance.
``heldout_objective``/``heldout_conditional_objective`` describe its assessment.
Non-mean trial summaries are not averaged into an invented pooled study score.

Reducers receive transient ``ObjectiveObservation`` objects with raw ``example``,
``prediction`` and original ``score``. Supply a deterministic, read-only reducer
for a non-mean statistic. For example, corpus-level supporting-fact F1 can be
computed directly from the existing predictions:

.. code-block:: python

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

This changes the reported statistic only; the optimizer still uses answer F1.
Reducers perform no inference and must not mutate examples or predictions.
That is an authoring contract: the frozen observation record does not deep-freeze
the original mutable objects or isolate arbitrary reducer code.
Reports retain numeric ``objective_summary`` values, not the transient raw rows.
``StudyReport.objective_reporting`` and MLflow parameters ``objective_aggregate``
and ``objective_scale`` describe the configured reducer and scale. This isolated
amendment leaves active experiment 22, its frozen sources and all historical
metrics untouched. Enabling this callback for a new run does not backfill
historical metrics.

Audit one task example per evaluation
-------------------------------------

When MLflow is configured and decision tracing is enabled, ``study.py`` explicitly
adds ``FirstTaskTrace()`` after the MLflow callback. Each trial records the first
selection example's complete task trace, and each held-out evaluation records
its first example's complete trace. Nested component and model spans remain
visible. All remaining examples are still evaluated and scored, with task traces
suppressed. Decision traces and trial metrics are unchanged.
``--no-decision-traces`` disables both task and decision traces; without an MLflow
URI the script does not construct the audit callback.

The explicit application setup is:

.. code-block:: python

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

The first original task call executes once outside native ``Evaluate``. A
temporary evaluation-local wrapper returns that existing prediction for the first
item, then forwards the remaining items to the original program. Native
``Evaluate`` scores each item once. The selected/winning module is unchanged and
the temporary wrapper and observer expire after the evaluation. This adds no
inference, cross-trial result cache, global tracing toggle, SDK patch or custom
span/logger. Native model-cache hits still produce the retained task trace.

Open a trial's or held-out run's **Traces** tab. The task trace has
``trace_role=task``, ``audit_policy=first_example`` and ``split=selection`` or
``split=heldout``, plus sampler/seed/trial identifiers where applicable. Its
session identifies the owning run and split. **Expectations** shows
``expected_answer``; after a successful evaluation, **Assessments** shows that
example's ``metric``. The reference answer is an annotation, never a model input.
The observer captures the original task root's exact trace ID, so later untraced
examples cannot overwrite its metric or annotate a decision trace.

For unhandled failures, native fail-fast behavior is unchanged. A failed first
task retains its error trace and reference answer. If a later task fails, the
first trace keeps its reference, but its metric can remain absent because native
``Evaluate`` returned no complete result. A handled task failure instead receives
the explicitly configured score described above. The callback does not invent a
score or attach a later example's assessment to that trace.

Keep ``log_traces_from_eval=False`` and ``log_evals=False``. Tracing the entire
native evaluation and only suppressing later task traces would leave the pinned
SDK's metric wrapper able to reuse the last retained trace ID. The callback
rejects that incompatible configuration before task inference.

An amended runner does not modify a frozen active worker. Pause the old study
before starting the amended campaign and preserve its scores, traces, partial
artifacts and native cache. These runners use in-memory native Optuna studies;
their reports do not persist sampler RNG state or the retained winning instance.
A restart therefore uses a fresh study from trial zero with the same settings,
splits and cache. It is not exact checkpoint continuation, and old scores are not
imported as new observations.

Source and local tests
----------------------

.. code-block:: powershell

   uv run --locked --directory cookbook/hotpotqa --group test python -m pytest

The package owns its data conversion, metrics, portfolio, settings, runner,
callbacks and offline tests. Its module/console inspection and all 192 native
reference builds are also included in installed-package checks.
