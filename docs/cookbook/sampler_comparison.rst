AG News sampler trials to target
===================================

This cookbook compares how many trials native Random, TPE and DecisionSampler
need to reach a predeclared validation accuracy. Each sampler selects from the
same fixed implementations. Accuracy is the objective; trials-to-target measures
search efficiency. Model-call latency belongs in native traces.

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
   assert plan.target_percent is None
   assert not plan.task.cache and not plan.decision.cache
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
evaluated normally. The original five-configuration AG News recipe remains a
separate basic application. See the :download:`portfolio source
<../../cookbook/ag_news/src/dspy_structure_cookbook_ag_news/comparison.py>`.

Define the objective and budget
-------------------------------

Predeclare the target before comparing samplers. An independent pilot can help
choose a reachable target and sample size; competing runs must not choose their
own targets after seeing outcomes. The target is accuracy in percentage points,
such as 85.0, not 0.85.

.. list-table:: Initial engineering settings, not a power calculation
   :header-rows: 1

   * - Setting
     - Default
   * - Native trial attempts per run
     - 40, including failed and pruned attempts
   * - Paired sampler seeds
     - 0 through 9
   * - Selection / heldout rows
     - 100 / 200; provisional and common to every run
   * - Target
     - Unset; an explicit percentage is required for execution
   * - TPE
     - multivariate=True, group=True, n_startup_trials=10
   * - Execution
     - Sequential native trials and one evaluation thread
   * - Request caches
     - False for independent task and decision clients

``trials_to_target`` is the one-based number of attempted trials through the first
completed trial whose score reaches the target. For example, a failed trial,
a pruned trial and then a successful target trial give a value of three. Failed
or pruned work consumes the native trial budget. Completed evaluations are
reported separately. A run that never reaches the target keeps a null value.

AG News uses its pinned repository/revision and separate train/test partitions,
with one common data seed and retained subset identities/hashes. Sampler seeds
vary by block; task generation settings remain fixed. Policy order is randomized
reproducibly inside each block. Every policy gets a fresh study, registry,
equivalent program initialization and uncached clients. Budgets at or below TPE's
startup count check feasibility, not adaptive TPE behavior. The grouped interface
emits its native experimental warning.

The task LM uses OpenAI-compatible chat. The separate decision LM uses native
System One requests and returns probabilities for eligible implementation IDs.
``DecisionSampler`` requires native decision capability and rejects ordinary
chat clients. Decision settings expose no generation temperature, token limit
or seed; the sampler seed controls its weighted draw. Its context contains
signatures, candidate descriptions and completed configurations/scores. It does
not receive raw examples, model outputs, traces or heldout rows automatically.

Run and inspect the results
--------------------------------

Each native objective builds its selected program, evaluates it with DSPy and
returns validation accuracy to Optuna. The native completion callback records
the trial state, score, selected IDs, best score so far and target attainment.
Selection stops when the target is reached or the trial budget is exhausted.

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
* ``summaries.csv``: attainment across all observed runs, success-only median
  trials-to-target, best scores and heldout scores with their denominators.
* ``attainment.csv``: the fraction reaching the target by attempted trial count.

Nonhits stay in attainment denominators; no-hit counts are not replaced with a
fictional success at the trial cap. CSV nulls are empty cells. Aborted campaigns
remain labelled incomplete. A median over successful runs alone is insufficient
for comparison: inspect attainment and the best-score-by-trial records too.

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
experiment and enables native DSPy autologging. Sampler/seed runs group trial
child runs; native DSPy traces attach while the trial run is active. The callback
logs selected parameters, objective accuracy, best results, trials-to-target and
separate heldout scores. Trace durations supply latency diagnostics. There is no
``mlflow.optuna.autolog()`` call or deprecated integration callback.

Native Optuna choice paths contain characters MLflow rejects in parameter keys
on some platforms. Their exact mapping is logged as a JSON-valued ``choices``
parameter and in the ``trial.json`` artifact, without renaming native parameters.

Enable the package's optional ``mlflow`` extra and set ``--mlflow.enabled`` on an
explicit run. With no ``--mlflow.tracking-uri``, the runner creates a local
``mlflow.db`` SQLite store and artifact directory under its reserved output.
``--mlflow.experiment-name`` selects the experiment; ``--mlflow.log-traces``
controls native trace capture. An explicit HTTP(S) or SQLite tracking URI must
not contain embedded credentials. The target/count reports remain the primary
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
logging callback or span processor is needed.

The UI binds to ``http://127.0.0.1:5000``. SQLite metadata and served artifacts
live in its named ``mlflow-data`` volume and survive a normal Compose stop/down.
No model service is included or changed. The health check uses MLflow's
``/health`` endpoint.

After freezing the same models, data and target, point the runner at that server:

.. code-block:: powershell

   uv run --locked --project cookbook/sampler_comparison --extra mlflow python -m dspy_structure_cookbook_sampler_comparison --run --target-percent 85 --task.model YOUR_TASK_MODEL --task.base-url http://localhost:11434/v1 --decision.model YOUR_DECISION_MODEL --decision.base-url http://localhost:11434 --mlflow.enabled --mlflow.tracking-uri http://127.0.0.1:5000 --output evidence/my-tracked-comparison

These are opt-in future execution examples, not doctests. Configure the actual
models/endpoints and an independently chosen target before running them. The
Python client extra and Compose service are separate options. Disabled logging
needs neither; enabled logging without a tracking URI still uses the
output-local SQLite store without a server.

Explicit future execution
-------------------------

The local smoke receipt under ``evidence/live-local-smoke`` verifies native task
and decision requests on three authored snippets. It is not an AG News accuracy
or sampler-efficiency result. Score spread, target reachability and adequate
sample sizes still need an independent pilot.

After choosing and freezing those conditions, inspect the same command without
``--run``. This example is neither a doctest nor authorization to contact models:

.. code-block:: powershell

   uv run --locked --project cookbook/sampler_comparison python -m dspy_structure_cookbook_sampler_comparison --run --target-percent 85 --task.model YOUR_TASK_MODEL --task.base-url http://localhost:11434/v1 --decision.model YOUR_DECISION_MODEL --decision.base-url http://localhost:11434 --output evidence/my-frozen-comparison

The decision base is the service origin without ``/v1``; its native transport
appends ``/v1/systemone``. Both selected IDs must resolve to local weights for local
inference: a localhost service can also route cloud models. Environment/dotenv
sources require explicit opt-in, and inspection never resolves them. Errors are
logged by type without credential-bearing details.

Earlier time-to-target settings, timers, report fields and deadline classifications
were deleted from the active application. Reports under
``evidence/sampler-comparison`` and ``evidence/live-local-smoke`` retain their
original timing-based protocol and measured meaning; they are not silently
migrated. Begin a fresh output directory for the current trial-count protocol.

See the :download:`settings
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/settings.py>`
and :download:`typed report models
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/reporting.py>`.
