AG News sampler comparison
=============================

This cookbook compares native Random, TPE and DecisionSampler over the same
39 complete architectures, represented by one native categorical ``root``
parameter. Accuracy is the objective and best-score-by-trial shows search
progress. Decision sampling excludes architectures already completed in that
study; native Random and TPE retain their ordinary sampling with replacement.
The default limit is 39 attempted trials, including failed or pruned attempts.
An optional predeclared accuracy target enables early stopping and
trials-to-target. Model-call latency belongs in native traces.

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
   assert len(plan.architectures) == 39
   assert all(set(params) == {"root"} for params in plan.configurations)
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

The child choices in the table describe the contents of each architecture,
not separate parameters proposed during comparison. For example,
``evidence[evidence=evidence-event,decision=decision-taxonomy]`` names one
complete option. ``ComparisonPortfolio.registry`` registers all 39 root options;
its adapters replay the corresponding nested parameters through
``component_registry`` and native ``FixedTrial``. The resulting program uses the
original DirectRoot, EvidenceRoot or ReviewedRoot class and its ordinary nested
components; replay adds no second sampler or evaluation.

These are prewritten strategies, not generated prompts. No option is labelled
as a winner and no reference winner is enqueued. A native Random/TPE budget of
39 attempts may repeat configurations and does not guarantee full coverage.
DecisionSampler's completed-choice exclusion visits all 39 if all 39 attempts
complete successfully; failed and pruned choices remain eligible. Its native
completion callback stops at ``catalog_exhausted`` without an extra failed
attempt. The original
five-configuration AG News recipe remains a
separate basic application. See the :download:`portfolio source
<../../cookbook/ag_news/src/dspy_structure_cookbook_ag_news/comparison.py>`.

Define the objective and budget
-------------------------------

Choose a trial budget before comparing samplers. Omitting ``--target-percent``
runs that native budget, subject to the configured failure policy and decision
catalog exhaustion. Every attempt counts, including repeated configurations,
failures and pruning. Exhaustion means every architecture has a completed score;
it does not depend on how often an unsuccessful choice was attempted.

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
     - Unset; execution uses the trial budget or decision catalog exhaustion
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

Each sampler-seed block gets one reproducible selection/heldout pair. Its actual
data seed is ``(data_seed + sampler_seed) % 2**32``: configured ``data_seed`` is a
base offset, while ``Plan.blocks[*].data_seed`` records the effective value.
The loader runs once per block and all three samplers receive that same pair.
Task generation settings, including ``task.seed``, remain fixed. Sampler seeds
control proposals and identify the paired data block; they do not change task
generation. Policy order is randomized reproducibly inside each block.
Every policy gets a fresh study, registry,
equivalent program initialization and the same configured native cache policy.
Budgets at or below TPE's
startup count check feasibility, not adaptive TPE behavior. The grouped interface
emits its native experimental warning.

.. testcode::

   paired = make_plan(ComparisonSettings(seeds=[7, 17], data_seed=100))
   assert [(block.seed, block.data_seed) for block in paired.blocks] == [(7, 107), (17, 117)]

The default AG News loader varies sampled membership within its pinned official
train/test partitions. It does not move official train rows into test or vice
versa. The optional cached-pool loader described below instead reassigns the
eligible rows between selection and heldout roles. In either case, partitions
are disjoint within a block; rows may recur across seeds. Different seeds do not
guarantee statistically independent estimates, especially when they reuse a
small pool of articles.

The task LM uses OpenAI-compatible chat. The separate decision LM uses native
System One requests and returns probabilities for eligible implementation IDs.
``DecisionSampler`` requires native decision capability and rejects ordinary
chat clients. Decision settings expose no generation temperature, token limit
or seed; the sampler seed controls its weighted draw. The cookbook explicitly
composes core contract/objective/task/implementation context and completed-trial
history. It supplies authored bound prompts keyed by implementation ID, because
class source alone does not distinguish all prompt variants. Heldout rows never
enter preparation, and selection examples or recorded errors are opt-in.

The first native decision question contains all 39 complete choices. Subsequent
questions contain only architectures without a completed score. The full
architecture definitions, supplied implementation descriptions and completed
history remain available as evidence while the candidate list shrinks. A final
single remaining option is selected without another decision-model request.
The native question lists the remaining IDs with null descriptions; their
definitions live once in the shared ``architectures`` and ``implementations``
catalogs. AG News omits redundant generated outer descriptions explicitly;
middleware still preserves any unique authored descriptions an application
supplies. Working candidate metadata is not serialized again inside evidence.
When source is enabled, implementation IDs use ``source_ref`` to point into
``sources``, with one source record per class. Variants retain their distinct
authored prompts and constructor settings even when their class source is shared.
This protocol, ``ag_news_complete_architecture_v2``, changes both the original
nested parameterization and the decision repeat policy. Keep its results
separate from historical nested/repeat-enabled campaigns. A comparison against
native Random/TPE measures semantic guidance together with this exclusion
policy; it does not isolate semantic guidance alone.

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
     - Source of every component in the explicitly supplied component registry
   * - ``code_chars``
     - 6000
     - Per-component source bound when code is enabled

``history`` defaults to null, retaining all completed trials; zero hides history
and a positive value sets a recent completed-trial window. It is a cookbook
setting, not a deleted sampler constructor argument. Choice exclusion still
uses all native completed trials, independently of this evidence window. Optional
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
Class source availability and truncation remain explicit in those shared source
records. Existing running or historical campaigns retain their original request
representation; this compact format applies to newly built requests.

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
runs until the native trial budget or the decision architecture catalog is
exhausted, subject to the failure policy. Target attainment takes precedence if
the final unseen architecture also reaches the target.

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
* ``plots/``: terminal aggregate and individual-seed plots plus underlying curve
  data, when ``StudyArtifactsCallback`` is included in the callback tuple.

Trial records retain both the flat native ``params`` mapping and the exact nested
``configuration`` it materialized. Reports therefore distinguish the categorical
architecture ID from the component selections inside that architecture.
Plan and campaign reports use schema version 5. Plan blocks record effective
data seeds; the campaign's ``data`` mapping associates each sampler seed with its
effective data seed, selection/heldout IDs and content hashes. JSON object keys
are the string forms of the sampler seeds. A partial
campaign contains identities only for successfully loaded blocks. The old
singleton data identity is not an active schema option.

For targeted runs, nonhits stay in attainment denominators; no-hit counts are not replaced with a
fictional success at the trial cap. CSV nulls are empty cells. Aborted campaigns
remain labelled incomplete. A median over successful runs alone is insufficient
for comparison: inspect attainment and the best-score-by-trial records too.
Targetless summaries retain quality means and denominators, while
``target_percent``, ``n_hits``, ``attainment_percent`` and the target median are
null. Summary groups cannot mix different target settings. A targetless campaign
has no data rows in ``attainment.csv``.

Enable study artifacts through callbacks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Choose artifact behavior when constructing the experiment. The local
``StudyArtifactsCallback`` renders terminal plots from recorded trial incumbents,
including partial or failed campaigns, without model calls, extra evaluations
or trace queries:

.. code-block:: python

   from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback
   from dspy_structure_cookbook_sampler_comparison.run import execute

   # settings is the explicit ComparisonSettings for this experiment.
   execute(settings, callbacks=(StudyArtifactsCallback(),))

The ordinary cookbook entrypoints enable this callback explicitly. After its
visible native cache setup, ``study.main`` calls:

.. code-block:: python

   execute(settings, data_loader=data_loader, callbacks=(StudyArtifactsCallback(),))

The settings CLI uses the same explicit callback tuple. Files are generated
locally even when MLflow is disabled, and inspection does not invoke artifact
callbacks. Generic ``execute(settings)`` defaults to ``callbacks=()``: it writes
the ordinary campaign reports but generates no plots. Omit the artifact callback
when the application does not want that output; no compatibility mode or plotting
flag is involved.

``plots/aggregate_best_score.png`` and ``.svg`` show each sampler's mean
best-so-far selection score at each one-based attempted trial. Shading represents
the minimum to maximum across contributing seeds, not a confidence interval.
``plots/seed_panels.png`` and ``.svg`` show the individual seed curves with
matching axes. ``plots/curves.csv`` retains each recorded score and incumbent.
``plots/aggregate_curves.csv`` includes the mean/range and ``planned_seeds``,
``available_seeds`` and ``scored_seeds`` at each attempt. Available seeds have an
actual trial record; scored seeds additionally have a non-null incumbent. The
mean and range use those scored seeds. Matplotlib is an ordinary cookbook
dependency; local plots do not require the optional MLflow client extra.
With seed-dependent splits, variation across panels includes both data membership
and sampler proposals. Compare policies within their paired block as well as
their aggregate progression.

Failed and pruned attempts still occupy their recorded trial positions. A null
incumbent is missing score evidence, not zero accuracy. A run that stops early
has no invented later attempts; its final score is not carried to the remaining
budget to make aggregate support appear complete. Compare the support counts
alongside a partial campaign's aggregate curve. A campaign without scored trials
is labelled honestly rather than assigned fabricated scores.

These curves compare recorded search progress, not elapsed-time speed. Decision
sampling excludes completed architectures while native Random/TPE may repeat;
full decision catalog coverage therefore ensures its eventual catalog best.
Keep that policy difference explicit when interpreting the plots.

Extend logging through runner callbacks
-------------------------------------------

Callbacks observe the existing runner at named stages. ``RunContext`` identifies
the sampler, seed, policy order and public conditions. Stage results retain their
typed report models; callbacks do not need to reconstruct results from log text.
``CampaignContext`` identifies the complete campaign for its terminal callback.
It contains the output ``Path`` and public conditions, without live providers.
Optional ``study_run_id`` and ``tracking_uri`` identify the runner-owned MLflow
study when logging is enabled; absent logging context keeps artifacts local.
The hook is ``on_campaign_end(context: CampaignContext, report: CampaignReport)``;
the report type comes from the cookbook's ``run`` module. Run-level hooks still
describe one sampler/seed optimization, while this hook observes the complete
experiment.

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
   * - ``on_campaign_end``
     - Typed campaign context and detached complete or failed CampaignReport

For example, a small application callback can print a trial's score:

.. code-block:: python

   import optuna

   from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback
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
   execute(settings, callbacks=(PrintTrialScores(), StudyArtifactsCallback()))

Callback exceptions stop the run; terminal hooks still run in reverse
registration order so logging backends can release their scopes. Campaign-end
hooks are attempted once each, including after a failure; one callback error
does not prevent the remaining terminal hooks. The original error is preserved
and callback failures remain visible. Each hook receives detached snapshots.
Native
trial/study arguments keep their ordinary Optuna behavior. Callbacks are trusted
application code, not another mechanism for scheduling trials or changing the
search space.

Artifacts capture the report at their callback stage. If cleanup fails after
successful campaign-end hooks, the local report and the MLflow parent's status
and error tags are corrected to failed. An already uploaded ``campaign.json``
remains the pre-cleanup snapshot; use the parent's final status/tags for the
overall outcome. Terminal hooks are not replayed to rewrite those snapshots.

``StudyArtifactsCallback`` renders plots in ``on_campaign_end`` and, when the
campaign context identifies an MLflow study, uploads exactly the six returned
files using the native client. It does not scan an output directory for old
artifacts. Omitting it therefore generates and uploads no plots, including when
an overwrite directory contains plots from an earlier run.

The existing ``MLflowCallback`` uploads campaign reports and metrics at that
same terminal stage. It is registered before application callbacks, so reverse
end ordering runs artifact preparation/upload before final report logging.
The runner owns checkpoints and invokes callbacks; it does not directly render
or upload artifacts.
See the small :download:`local artifact callback
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/artifact_callback.py>`
for the complete implementation.

Runner setup selects the tracking URI and
experiment and enables native DSPy autologging. Each executed campaign creates
one native study run with ``phase=study``. Every trial, heldout assessment and
optimization summary is a direct child of that study, with ``sampler``, ``seed``
and ``order`` parameters. Trial records also have ``trial_number``.
For campaign executions, child records also log the effective ``data_seed`` and
selection/heldout content hashes so the shared data pair can be verified.
There is no
intermediate run per seed and trials are not nested beneath optimization
summaries. The parent relation groups the complete campaign while parameter
filters still distinguish samplers and seeds:

.. code-block:: text

   MLflow experiment
     study                         phase=study
       optimization summary       sampler=random, seed=37, order=0
       trial 0                    sampler=random, seed=37, order=0, trial_number=0
       trial 1                    sampler=random, seed=37, order=0, trial_number=1
       heldout assessment         sampler=random, seed=37, order=0
       ... all other sampler/seed records as direct children ...

In the experiment's **Runs** view, open the run named ``study`` to inspect its
direct children. Its **Artifacts** tab contains ``plan.json``, ``campaign.json``,
the trial/run/summary/attainment CSV tables and, with the artifact callback
enabled, the six files under ``plots/``.
These study artifacts are separate from the
model-call traces; they do not appear as task-model spans. The local output
directory remains the same source of enabled reports and plots when logging is disabled.
The runner closes its owned study scope on completion or failure and preserves
any caller-owned MLflow run scope.

Native DSPy traces attach while the relevant child record is active. The callback logs
selected parameters, objective accuracy, best results, separate heldout scores
and target metrics only when a target is configured. Trace durations supply
latency diagnostics. There is no
``mlflow.optuna.autolog()`` call or deprecated integration callback.

Native Optuna choice paths contain characters MLflow rejects in parameter keys
on some platforms. Their exact mapping is logged as a JSON-valued ``choices``
parameter and in the ``trial.json`` artifact, without renaming native parameters.

Group decision and evaluation traces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For traced runs, open the experiment's **Traces** view and enable
**Group by session**. Native MLflow session metadata separates each optimization
into these groups:

.. code-block:: text

   <unique optimization identity>
     trial-0
       decisions    native decision-model choices for this trial
       selection    task-program article evaluations for this trial
     trial-1
       decisions
       selection
     heldout        assessment of the selected program after search

The optimization identity includes the sampler/seed/order and a unique run
identity, so repeated campaigns do not merge into one session. Random and TPE
have selection groups but no decision-model group. The heldout group is separate
from every trial's selection evidence.

This uses native hierarchical ``session_id`` metadata, represented as a list of
strings in MLflow 3.18. Trace sessions organize native DSPy root traces separately
from the campaign's parent/child run grouping; they add no wrapper spans.
Model calls, module spans and their active trial/heldout run associations retain
their ordinary native structure.

Trace tags include ``trace_kind=decision`` or ``trace_kind=evaluation`` and
``sampler``, ``seed`` and ``order``. Trial traces also carry ``trial_number``;
decision traces carry ``parameter_id``. Evaluation traces have
``dataset_split=selection`` or ``dataset_split=heldout``. These are application
roles, distinct from the underlying AG News train/test source splits. Native
trace metadata records ``optimization_run_id`` to identify the optimization summary
record. Filter by these tags when inspecting a particular choice or dataset role.

An AG News task component named ``DecisionPrompt`` is the classification step
inside a task program, using the task model such as Qwen. Its name does not make
it a sampler decision. Actual selector traces use the native decision LM, such
as Tev, and belong to ``decisions``. Article traces belong to ``selection`` or
``heldout``, including their intermediate task-component spans.

The existing runner callback establishes the active optimization/trial/assessment
identity. A small DSPy callback registered after native autologging annotates only
the appropriate native root traces. Scope and evaluation state expire at the
matching terminal hooks. Disabled tracing adds no grouping metadata.

The callback annotates future traces. At the user's request, the completed local
middleware pilot in experiment 7 also received these session/role annotations:
12 article-evaluation groups and three decision groups. Its saved spans, model
responses, reference answers, metrics and run records are unchanged. No models
were rerun, and no SDK, backend, service or UI change was required. Other
experiments retain their original trace metadata.

Reference answers on article traces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When both tracing and evaluation tracing are enabled, the runner appends a small native DSPy evaluation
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
controls native trace capture. ``--mlflow.log-traces-from-eval`` additionally
controls article/task traces from native ``Evaluate`` calls and defaults to true.
To retain decision traces and all trial/assessment scores without per-article
traces or reference annotations, include this native setting in the explicit
study JSON:

.. code-block:: json

   {
     "mlflow": {
       "enabled": true,
       "log_traces": true,
       "log_traces_from_eval": false
     }
   }

This passes through MLflow's existing DSPy autologging option. Evaluation still
runs normally; the runner's score/configuration logging is unchanged. Setting
``log_traces`` false disables all native DSPy traces regardless of this option.
An explicit HTTP(S) or SQLite tracking URI must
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
     "data_seed": 0,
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
200/400 rows does not identify a particular frozen balanced cohort. To reshuffle
an explicitly cached cohort, supply the script's ``--data-file``:

.. code-block:: powershell

   uv run --locked --project cookbook/sampler_comparison --extra mlflow python -m dspy_structure_cookbook_sampler_comparison.study --settings-file build/my-study/settings.json --cache-dir build/my-study/dspy-cache --data-file build/my-study/frozen-rows.json --run

The cached JSON's ``partitions.selection.rows`` and ``partitions.heldout.rows``
form the eligible pool. Each row supplies ``context``, ``question``, ``answer``
and ``example_id``. For the prepared 700-row cohort, that pool contains 600
articles; the 100 calibration rows remain reserved and never enter either role.
For each effective seed, the loader stratifies that eligible pool into the
requested 200 selection and 400 heldout rows. Requested cached-pool sizes must
be positive multiples of four, with enough rows in each category. These are
new role assignments within a fixed cohort, rather than new samples from the
full AG News dataset. Rows can change roles across seeds, while remaining
disjoint within each block. Inspecting with ``--data-file`` and no ``--run``
does not read the cached file. An explicit custom loader and ``--data-file``
cannot be supplied together.

The plan's official dataset partition declarations describe the default loader;
they do not claim that cached-pool selection/heldout roles still correspond to
official train/test. Runtime ``DataIdentity.source="cached_pool"``, per-seed IDs
and hashes identify those actual cohorts. Preserved row ``source_split`` metadata
describes the row's original source, independently of its new evaluation role.

Applications can also supply a loader explicitly. It receives the effective
``seed`` from the runner and must load the requested sizes with disjoint
selection/heldout identities:

.. code-block:: python

   from dspy_structure_cookbook_sampler_comparison.study import main

   # load_seeded_rows is application code using the supplied effective seed.
   main(
       cli_args=[
           "--settings-file", "build/my-study/settings.json",
           "--cache-dir", "build/my-study/dspy-cache", "--run",
       ],
       data_loader=load_seeded_rows,
   )

This uses the same visible script setup and adds no core library dataset API.
The already running local study keeps its frozen fixed-cohort protocol and
existing records. Seed-dependent behavior applies only to future executions
from the updated code; this implementation does not start another campaign.
No calibration evaluation is hidden in the script.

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
grouping protocol. Earlier flat-run campaigns also keep their original records;
this workflow does not reparent existing experiments. Begin a fresh output
directory for the current optional-target protocol with explicit artifact callbacks and a
campaign-level study parent. The already running compact campaign retains its
frozen source and original grouping.

See the :download:`settings
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/settings.py>`
and :download:`typed report models
<../../cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/reporting.py>`.
