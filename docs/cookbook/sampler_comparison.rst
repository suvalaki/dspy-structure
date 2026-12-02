AG News sampler comparison
=============================

This cookbook compares native Random, TPE and DecisionSampler over the same
fixed implementations. Accuracy is the objective and best-score-by-trial shows
search progress. The default budget is 39 native trial attempts per sampler/seed,
including repeats, failures and pruning. An optional predeclared accuracy target
enables early stopping and trials-to-target. Model-call latency belongs in
native traces.

Inspect the search space
------------------------

.. code-block:: powershell

   uv run --locked --project cookbook/sampler_comparison python -m dspy_structure_cookbook_sampler_comparison

The default command prints a typed plan without creating model clients, resolving
credentials, importing MLflow, loading rows or making network requests. It shows
every configuration, paired policy order, model settings, target and trial budget.
Configuration fingerprints do not prove endpoint weight identity.

.. testcode::

   from dspy_structure_cookbook_sampler_comparison.run import make_plan
   from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings

   plan = make_plan(ComparisonSettings())
   assert len(plan.configurations) == 39 and len(plan.blocks) == 10
   assert plan.target_percent is None and plan.trials == 39
   assert plan.task.cache and not plan.decision.cache
   assert plan.tpe_startup_trials == 10 and plan.tpe_group and plan.tpe_multivariate

AG News owns the fixed portfolio:

.. list-table:: Complete configurations
   :header-rows: 1

   * - Root family
     - Declared child choices
     - Count
   * - Classify directly
     - Three direct prompt variants under a distinct DirectTopic contract
     - 3
   * - Extract evidence, then classify
     - Four evidence variants x three classification variants
     - 12
   * - Extract evidence, classify, then verify
     - Four evidence x three classification x two verification variants
     - 24

These are prewritten strategies, not generated prompts. No option is labelled
as a winner, no reference winner is enqueued, and repeated configurations are
evaluated normally. A budget of 39 native trials does not enumerate 39 distinct
configurations or guarantee finding the space's optimum. The original
five-configuration AG News recipe remains a
separate basic application. See the :download:`portfolio source
<../../cookbook/ag_news/src/dspy_structure_cookbook_ag_news/comparison.py>`.

Define the objective and budget
-------------------------------

Choose a trial budget before comparing samplers. Omitting ``--target-percent``
runs that full native budget, subject to the configured failure policy. Every
attempt counts, including repeated configurations, failures and pruning.

Set ``--target-percent`` only when early stopping is wanted. Predeclare one common
target before comparing samplers; competing runs must not choose their own
targets after seeing outcomes. An independent pilot can help choose a reachable
target and sample size. The target is accuracy in percentage points, such as
85.0, not 0.85.

.. list-table:: Initial engineering settings, not a power calculation
   :header-rows: 1

   * - Setting
     - Default
   * - Native trial attempts per run
     - 39, including repeats, failed and pruned attempts
   * - Paired sampler seeds
     - 0 through 9
   * - Selection / heldout rows
     - 100 / 200; provisional and common to every run
   * - Target
     - Unset; execution uses the full trial budget
   * - TPE
     - multivariate=True, group=True, n_startup_trials=10
   * - Execution
     - Sequential native trials and one evaluation thread
   * - Request caches
     - Task True; decision False; both native model settings are configurable

With a target, ``trials_to_target`` is the one-based number of attempts through the first
completed trial whose score reaches the target. For example, a failed trial,
a pruned trial and then a successful target trial give a value of three. Failed
or pruned work consumes the native trial budget. Completed evaluations are
reported separately. A run that never reaches the configured target keeps a
null trials-to-target value.

Without a target, ``target_percent``, ``reached_target`` and ``trials_to_target``
are all null, and each trial's ``target_qualifying`` is null. This means no target
was defined; it is not a failed attainment result. Compare best-score progression,
the selected winner and heldout quality instead.

AG News uses its pinned repository/revision and separate train/test partitions,
with one common data seed and retained subset identities/hashes. Sampler seeds
vary by block; task generation settings, including ``task.seed``, remain fixed.
Sampler seeds control proposals, not task generation. Policy order is randomized
reproducibly inside each block. Every policy gets a fresh study, registry,
equivalent program initialization and the same configured native cache policy.
Budgets at or below TPE's
startup count check feasibility, not adaptive TPE behavior. The grouped interface
emits its native experimental warning.

The task LM uses OpenAI-compatible chat. The separate decision LM uses native
System One requests and returns probabilities for eligible implementation IDs.
``DecisionSampler`` requires native decision capability and rejects ordinary
chat clients. Decision settings expose no generation temperature, token limit
or seed; the sampler seed controls its weighted draw. The cookbook explicitly
composes core contract/objective/task/implementation context and completed-trial
history. It supplies authored bound prompts keyed by implementation ID, because
class source alone does not distinguish all prompt variants. Heldout rows never
enter preparation, and selection examples or recorded errors are opt-in.

Configure typed decision evidence
---------------------------------

The core stages are documented in :doc:`../guides/middleware`. The cookbook's
``ComparisonSettings.evidence`` is an ``EvidenceSettings`` model with these
explicit controls:

.. list-table:: Optional evidence settings
   :header-rows: 1

   * - Setting
     - Default
     - Meaning
   * - ``examples``
     - 0
     - Up to four bounded root-contract examples from selection rows
   * - ``observations``
     - False
     - Per-label selection accuracy and confusion counts from completed trials
   * - ``error_examples``
     - 0
     - Up to four recorded selection mistakes per completed trial
   * - ``code``
     - False
     - Source of the explicitly registered eligible implementation classes
   * - ``code_chars``
     - 6000
     - Per-component source bound when code is enabled

``history`` controls the ``TrialHistory`` stage's recent completed-trial window;
it is a cookbook setting, not a deleted sampler constructor argument. Optional
``TrialObservations`` reads only the history records included by that stage.
``Plan.middleware`` records the ordered stage names, while ``Plan.evidence``
records the typed options. Inspection neither extracts source nor loads example
rows, even when the plan enables them.

.. testcode::

   from dspy_structure_cookbook_sampler_comparison.settings import EvidenceSettings

   configured = ComparisonSettings(evidence=EvidenceSettings(
       examples=2, observations=True, error_examples=2, code=True,
   ))
   prepared = make_plan(configured)
   assert prepared.middleware[-3:] == (
       "ContractExamples", "TrialObservations", "ImplementationCode",
   )
   assert prepared.evidence.examples == 2 and prepared.evidence.code

Observation collection uses metric calls already made during selection; it adds
no evaluations or model requests. The collector is cleared before heldout
assessment. Examples and mistake references disclose selection labels only when
requested, remain outside task-model inputs, and never include heldout rows.
Source extraction reads registered class definitions without executing their
constructors or adapters. Native DSPy autologging continues to capture the final
decision calls; there is no extra logging layer or default summarization model.

Changing these options changes the decision model's experimental condition.
Record a new plan/output and preserve historical runs with their original
minimal context. Random/TPE retain the same portfolio, initialization, task model,
data and objective when decision context is enriched.

Pass through native DSPy caching
----------------------------------

``task.cache`` defaults to True and ``decision.cache`` defaults to False. Both
are ordinary native model settings, passed through without forcing either value.
Use ``--task.cache`` / ``--no-task.cache`` and ``--decision.cache`` /
``--no-decision.cache`` to choose them explicitly. The plan records the actual
booleans. Keep the same policy across compared samplers.

Matching native LM requests can reuse responses across fresh clients and
programs. For example, two configurations with the same evidence prompt and
article can reuse that evidence response even when their downstream classifier
choices differ. Changed prompts, inputs or task-generation settings can require
new responses. Keep the task generation seed common across policies and blocks;
changing a sampler seed does not change it.

Every repeated trial still counts and still constructs/runs the selected program
through native ``dspy.Evaluate`` and the metric. When tracing is enabled,
article-root traces and reference-answer annotations still run. Cache hits avoid
matching provider requests; they do not reuse a stored objective score or skip
arbitrary module control flow. There is no custom score, module-output or subtree
cache.

The cookbook :download:`study script
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/study.py>`
makes native cache setup explicit in ``main``, immediately before execution:

.. literalinclude:: ../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/study.py
   :language: python
   :pyobject: main

``StudyScriptSettings`` is a typed application input model for ``settings_file``,
``cache_dir`` and ``run``. The JSON separately supplies ``ComparisonSettings``,
including each LM's cache boolean. The script calls ``dspy.configure_cache``
once for the complete campaign. Generic ``execute`` and the core do not configure
the cache; they respect the caller's cache without resetting it between studies.
This setup belongs to the cookbook, not another core cache API or a new
``ComparisonSettings.cache_dir`` field.

Native cache keys omit API base addresses and do not fingerprint model weights.
Choose a campaign-specific native directory for fixed endpoint/model/weight
identities, and reuse that namespace throughout the campaign. The three-sampler,
three-seed example below shares it across all nine studies. Earlier uncached
receipts retain their original conditions and cannot be relabelled as cached
experiments.

Run and inspect the results
--------------------------------

Each native objective builds its selected program, evaluates it with DSPy and
returns validation accuracy to Optuna. The native completion callback records
the trial state, score, selected IDs and best score so far. When configured, it
also records target attainment and stops at the first hit. Otherwise selection
runs until the native trial budget is exhausted, subject to the failure policy.

Expected provider errors follow the configured stop-run or continue-provider
policy. Failed attempts remain in the reports. Programmer, contract and parsing
errors propagate after a failed report is checkpointed. No failure is converted
to a successful score, and an empty study has no invented winner.

After search, the actual best evaluated program is assessed on heldout data.
That score is separate from the selection objective and cannot choose a different
winner. Request timeouts remain normal endpoint settings; the application has
no custom search clock, deadline classification or latency/cost counter layer.

The output directory must be fresh unless ``--overwrite`` is explicit. Atomic
writing/reservation helpers preserve unrelated files.

* ``plan.json``: frozen conditions, identities and the full search space.
* ``campaign.json``: typed campaign, run, trial and heldout outcomes.
* ``trials.csv``: selected IDs, native state, score and best score by trial.
* ``runs.csv``: best configuration/score, trials-to-target and heldout result.
* ``summaries.csv``: best/heldout scores and their denominators; for a configured
  target, all-run attainment and success-only median trials-to-target.
* ``attainment.csv``: the fraction reaching a configured target by attempt count;
  targetless groups contribute no rows.

For targeted runs, nonhits stay in attainment denominators; no-hit counts are not replaced with a
fictional success at the trial cap. CSV nulls are empty cells. Aborted campaigns
remain labelled incomplete. A median over successful runs alone is insufficient
for comparison: inspect attainment and the best-score-by-trial records too.
Targetless summaries retain quality means and denominators, while
``target_percent``, ``n_hits``, ``attainment_percent`` and the target median are
null. Summary groups cannot mix different target settings. A targetless campaign
has no data rows in ``attainment.csv``.

Extend logging through runner callbacks
-------------------------------------------

Callbacks observe the existing runner at named stages. ``RunContext`` identifies
the sampler, seed, policy order and public conditions. Stage results retain their
typed report models; callbacks do not need to reconstruct results from log text.

.. list-table:: Callback stages
   :header-rows: 1

   * - Method
     - Available context
   * - ``on_run_start``
     - Optimization-run identity and conditions
   * - ``on_trial_start``
     - Run context and the native active trial, before program construction
   * - ``on_trial_end``
     - Native study/completed trial and typed trial result
   * - ``on_assessment_start``
     - Selected winner's configuration and validation score
   * - ``on_assessment_end``
     - Separate typed heldout result
   * - ``on_run_end``
     - Complete run report, including failure and target outcomes

For example, a small application callback can print a trial's score:

.. code-block:: python

   import optuna

   from dspy_structure_cookbook_sampler_comparison.callbacks import RunContext, RunnerCallback
   from dspy_structure_cookbook_sampler_comparison.reporting import TrialTrace
   from dspy_structure_cookbook_sampler_comparison.run import execute

   class PrintTrialScores(RunnerCallback):
       def on_trial_end(
           self,
           context: RunContext,
           study: optuna.Study,
           trial: optuna.trial.FrozenTrial,
           result: TrialTrace,
       ) -> None:
           print(context.policy, context.seed, trial.number, result.score)

   # settings is the same explicit ComparisonSettings used by the runner.
   execute(settings, callbacks=[PrintTrialScores()])

Callback exceptions stop the run; terminal hooks still run in reverse
registration order so logging backends can release their scopes. Native
trial/study arguments keep their ordinary Optuna behavior. Callbacks are trusted
application code, not another mechanism for scheduling trials or changing the
search space.

The MLflow callback uses these stages. Runner setup selects the tracking URI and
experiment and enables native DSPy autologging. Each trial, heldout assessment
and optimization summary is a flat MLflow record with ``sampler``, ``seed`` and
``order`` parameters. Trial records also have ``trial_number``. There is no
parent-run hierarchy; filter by those parameters to compare records. Native
DSPy traces attach while the relevant record is active. The callback logs
selected parameters, objective accuracy, best results, separate heldout scores
and target metrics only when a target is configured. Trace durations supply
latency diagnostics. There is no
``mlflow.optuna.autolog()`` call or deprecated integration callback.

Native Optuna choice paths contain characters MLflow rejects in parameter keys
on some platforms. Their exact mapping is logged as a JSON-valued ``choices``
parameter and in the ``trial.json`` artifact, without renaming native parameters.

Reference answers on article traces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When tracing is enabled, the runner appends a small native DSPy evaluation
callback after MLflow autologging. It attaches the example's dataset category
as an ``expected_answer`` expectation on the evaluated article root trace using
``mlflow.log_expectation``. The native trace still contains the model's actual
prediction. This provides a reference label, not a generated worked solution.
The :download:`callback source
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/reference_callback.py>`
shows the native evaluation hooks and annotation call.

References are associated with the evaluated program and exact article inputs.
Gold labels remain outside task prompts. Decision evidence receives selection
references only through the explicitly enabled example/error options above;
heldout references remain excluded. Internal evidence
steps and selector traces are not annotated as if they had reference answers.
The callback creates no spans and retains no evaluation state after completion
or errors. Logging/tracing disabled means no reference annotations; native DSPy
callback warnings report annotation failures.

Previously recorded article traces can be backfilled through the same native
MLflow API by matching exact inputs to verified frozen dataset rows. Backfill
does not rerun models or rewrite spans, inputs, predictions, metrics or trials.
Existing annotations are preserved, and repeated backfill should add no duplicate
expectations. A running process retains its original callback configuration;
future evaluations in a new process use the added callback.

Enable the package's optional ``mlflow`` extra and set ``--mlflow.enabled`` on an
explicit run. With no ``--mlflow.tracking-uri``, the runner creates a local
``mlflow.db`` SQLite store and artifact directory under its reserved output.
``--mlflow.experiment-name`` selects the experiment; ``--mlflow.log-traces``
controls native trace capture. An explicit HTTP(S) or SQLite tracking URI must
not contain embedded credentials. The score/count reports remain the primary
outcome even when tracing is enabled.

Use a local tracking UI when wanted
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The optional :download:`Compose file
<../../cookbook/sampler_comparison/compose.yaml>` starts only its explicitly
selected ``mlflow`` profile. From the repository root:

.. code-block:: powershell

   docker compose -f cookbook/sampler_comparison/compose.yaml --profile mlflow up -d mlflow

The local image uses the exact `official MLflow 3.18.0 backend
<https://mlflow.org/docs/latest/docker/>`_ with a rebuilt frontend containing the
upstream `DSPy 3.5 chat-rendering fix
<https://github.com/mlflow/mlflow/pull/27909>`_. The :download:`Dockerfile
<../../cookbook/sampler_comparison/mlflow_ui/Dockerfile>` pins the release source,
the two upstream fix files and the build/runtime images, and runs the upstream
rendering tests. The first build needs frontend dependency downloads; subsequent
builds reuse Docker's cache.

The backend, SDK and native DSPy autologging are unchanged. Existing task traces
render as chat after refreshing the UI, without rewriting raw records or logging
new model calls. Native decision distributions remain structured data. No extra
logging callback or span processor is needed for chat rendering.

The UI binds to ``http://127.0.0.1:5000``. SQLite metadata and served artifacts
live in its named ``mlflow-data`` volume and survive a normal Compose stop/down.
No model service is included or changed. The health check uses MLflow's
``/health`` endpoint.

Point the study's JSON settings at that server, as below. The Python client extra
and Compose service are separate options. Disabled logging needs neither;
enabled logging without a tracking URI still uses the output-local SQLite store
without a server. The study script does not launch or modify model/tracking
services.

Run the cookbook study script
--------------------------------

Save explicit JSON settings, for example ``build/my-study/settings.json``. Keep
the task cache and decision cache settings visible alongside model/data choices:

.. code-block:: json

   {
     "task": {
       "model": "qwen2.5:3b",
       "base_url": "http://127.0.0.1:11434/v1",
       "cache": true,
       "seed": 7
     },
     "decision": {
       "model": "tev1:0.8b",
       "base_url": "http://127.0.0.1:11434",
       "cache": false
     },
     "trials": 39,
     "seeds": [7, 17, 27],
     "selection_size": 200,
     "test_size": 400,
     "target_percent": null,
     "mlflow": {
       "enabled": true,
       "tracking_uri": "http://127.0.0.1:5000"
     },
     "output": "evidence/my-larger-comparison"
   }

Inspect the selected JSON without ``--run``. This prints its typed plan without
configuring the global cache, creating clients or loading rows:

.. code-block:: powershell

   uv run --locked --project cookbook/sampler_comparison --extra mlflow python -m dspy_structure_cookbook_sampler_comparison.study --settings-file build/my-study/settings.json --cache-dir build/my-study/dspy-cache

Then explicitly execute through that same cookbook script:

.. code-block:: powershell

   uv run --locked --project cookbook/sampler_comparison --extra mlflow python -m dspy_structure_cookbook_sampler_comparison.study --settings-file build/my-study/settings.json --cache-dir build/my-study/dspy-cache --run

The script requires its own ``--run`` even when JSON contains ``"run": true``.
``--cache-dir`` is a script input for the native namespace; JSON ``task.cache``
and ``decision.cache`` separately control use of that cache. These commands are
usage examples, not executed doctests. The original module CLI still supports
normal inspection and direct model-setting flags.

For enabled MLflow tracing, the script explicitly sets the native
``MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false`` before creating the first trace.
This ensures the trace exists before native DSPy autologging attaches the
article score, including on fast cached predictions. There is no additional
metric callback. Launch the script in a fresh Python process: an already
initialized MLflow exporter does not reread this environment setting. Python
callers using their own runner should set it before their first trace.
Inspection and runs without tracing do not change it. Aggregate trial scores
are computed independently of trace assessment logging.

This budget requests 351 native attempts: 39 for each of three samplers and three
seeds, if no run stops on error. Repeated choices count. A common predeclared
``target_percent`` in JSON enables early stopping when desired; null keeps the
full budget and makes no target-attainment claim.

The public script defaults to the task's native ``load_splits`` loader. Setting
200/400 rows does not identify a particular frozen balanced cohort. An
application with validated frozen rows can supply its loader explicitly:

.. code-block:: python

   from dspy_structure_cookbook_sampler_comparison.study import main

   # load_frozen_rows is application code that validates the frozen manifest.
   main(
       cli_args=[
           "--settings-file", "build/my-study/settings.json",
           "--cache-dir", "build/my-study/dspy-cache", "--run",
       ],
       data_loader=load_frozen_rows,
   )

This uses the same visible script setup and adds no library dataset API. The
authorized local study uses its validated frozen 200 selection / 400 heldout
rows, local Qwen/Tev models and existing MLflow service after offline checks and
review. Its 100 independent calibration rows remain reserved and unused; no
additional evaluation is hidden in the script.

The local smoke receipt under ``evidence/live-local-smoke`` verifies native task
and decision requests on three authored snippets. It is not an AG News accuracy
or sampler-efficiency result. Adequate sample sizes and, when wanted, target
reachability still need an independent pilot.

The decision base is the service origin without ``/v1``; its native transport
appends ``/v1/systemone``. Both selected IDs must resolve to local weights for local
inference: a localhost service can also route cloud models. Environment/dotenv
sources require explicit opt-in, and inspection never resolves them. Errors are
logged by type without credential-bearing details.

Earlier time-to-target settings, timers, report fields and deadline classifications
were deleted from the active application. Reports under
``evidence/sampler-comparison`` and ``evidence/live-local-smoke`` retain their
original timing-based protocol and measured meaning; they are not silently
migrated. Earlier 55% target runs likewise retain their original target and
grouping protocol. Begin a fresh output directory for the current optional-target,
flat-record protocol.

See the :download:`settings
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/settings.py>`
and :download:`typed report models
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/reporting.py>`.
