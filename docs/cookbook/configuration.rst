Configure and reuse a recipe
============================

A recipe's ``build()`` returns a fresh isolated registry and a root signature.
No student object or global registration is needed. Importing/reloading a recipe
only defines Python code. Materialize a reference offline through native
``FixedTrial``:

.. testcode::

   from dspy_structure_cookbook_boolq import build
   from dspy_structure_cookbook_boolq.settings import Settings

   settings = Settings(selection_size=8, test_size=16)
   first, second = build(), build()
   assert first.registry is not second.registry
   assert first.dataset.name == "boolq"
   direct = first.registry.build(first.root_signature, optuna.trial.FixedTrial(first.references["direct"]))
   assert len(direct.predictors()) == 1
   assert settings.selection_size == 8

Settings and sources
--------------------

Recipe-owned Pydantic settings extend shared settings and use native Pydantic
Settings ``CliApp``. Imports/help/default inspection load no datasets, dotenv or
provider credentials. ``--run`` enables real execution. ``--use-env`` and an
explicit ``--env-file PATH`` enable those sources; CLI values take precedence.
Settings use ``DSPY_COOKBOOK_`` and ``__`` for nested environment fields.

Common options are ``--selection-size``, ``--test-size``, ``--trials``, ``--seed``,
``--sampler``, ``--call-penalty``, ``--output``, ``--overwrite``, ``--cache-dir``
and ``--log-level``. See each package's ``--help`` for validated defaults.
Regular runs use a native Random/TPE sampler and enqueue the three reference maps;
the native trial cap includes those references. A deeper program is not presumed
better. Held-out assessment starts only after selection is complete.

Independent endpoints
---------------------

``task`` uses validated ``LMSettings`` for OpenAI-compatible chat inference.
``decision`` uses ``DecisionLMSettings`` for native System One decisions. Both
specify their own model ID, endpoint, credentials or explicit credential-variable
reference, timeout, retries and caching. Only task settings expose generation
temperature, token bounds and seed. Dotted CLI flags configure nested fields such as
``--task.model`` or ``--decision.base-url``. Neither model inherits the other's
credentials. Public metadata/reports omit raw secrets.

``build_lm`` constructs the task chat client. ``build_decision_lm`` constructs a
native decision client through pinned DSPy's System One transport.
``DecisionSampler`` rejects chat clients rather than asking them to generate
probability numbers. The decision base URL is a service origin without ``/v1``;
the transport appends ``/v1/systemone``. A task chat base includes ``/v1``.

.. code-block:: powershell

   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision `
     --run --task.model YOUR_TASK_MODEL --decision.model YOUR_DECISION_MODEL `
     --task.base-url http://127.0.0.1:11434/v1 `
     --decision.base-url http://127.0.0.1:11434 `
     --output build/decision-new-run

That command is opt-in live usage, not an executed doctest. Generic endpoints
need no Ollama catalog/digest API. Both models can run locally when the selected
model IDs resolve to local weights; a localhost service can also route cloud
models, so the address alone does not establish local execution. The optional
``--use-env`` and explicitly selected ``--env-file`` sources remain opt-in.
Optional ``--verify-pinned-ollama`` explicitly checks the historical task model's
GGUF hash; it is separate from constructing a client. CLI scopes restore
native DSPy settings/cache on exit, including failures.

Execution and reports
---------------------

``ExperimentDriver`` remains a small single-use application object exposing
configure, selection, finalization, assessment and replay phases. Its selection
method runs an understandable native Optuna objective: select all active IDs/adapters, construct the root,
evaluate through DSPy, persist observations/counts on native trials, and retain
the actual evaluated winner. Strategies supply native samplers; observational
callbacks receive detached lifecycle/trial snapshots. Library imports install no
logging handlers, and CLI logging setup is explicit.

Reports remain typed schema-1 progress/failure/complete records. They distinguish
actual selection metric invocations, task calls and selector overhead. The
``metric_call_limit`` field is now the nominal full-pass bound
``trials * selection_size``; native trial count is the stopping control. There is
no reservation-based core budget. Failed prediction before a metric invocation
can make actual counts lower. No such field represents tokens or monetary cost.

Artifacts require explicit replacement: existing run paths fail unless
``--overwrite`` is chosen. A fresh run creates a new study and registry; it does
not silently resume a historical report. Replay reconstructs initial topology
with native ``FixedTrial`` and makes no selector or task call. It does not recover
state mutated during selection. Save the actual evaluated winner through native
DSPy when state matters.

Sampler-comparison logging
--------------------------

The separate :doc:`sampler_comparison` application reports attempted trials to
an optional accuracy target, trial scores, the selected winner and separate
heldout quality. Without a target it runs the native budget, which defaults to
39 attempts per sampler/seed. Repeated choices and failed/pruned attempts count;
the budget does not guarantee visiting every distinct configuration. Targetless
reports leave attainment fields null and omit attainment rows. It has no
benchmark wall-clock budget or custom timing/usage layer.
Normal endpoint request timeouts remain in each model's settings.

Its existing ``task.cache`` and ``decision.cache`` fields pass directly to native
DSPy clients. Task caching defaults on and decision caching off; either can be
set with ``--task.cache`` / ``--no-task.cache`` and ``--decision.cache`` /
``--no-decision.cache``. Plans record the selected booleans. The comparison
runner preserves the caller's native global cache across studies; configure a
backend/directory through the cookbook's explicit ``study.py`` script. Its typed
script inputs are ``--settings-file``, ``--cache-dir`` and ``--run``. JSON is
validated as ``ComparisonSettings`` with both model cache booleans visible;
``main`` calls native ``dspy.configure_cache`` before ``execute`` only for
execution. Inspection does not configure the global cache or load rows, and a
JSON ``run`` value cannot bypass the script's explicit ``--run`` gate. Generic
``execute`` and the core never configure a cache. No
``ComparisonSettings.cache_dir``, score cache or subtree cache is added.
A repeated trial still runs native evaluation and metrics, and enabled
article-root/reference-answer trace hooks, while matching LM responses can be
reused. Keep task generation settings common independently of sampler seeds.
The :doc:`sampler_comparison` guide shows the full JSON and script commands.

For the comparison, ``data_seed`` is a base offset. Each sampler-seed block uses
``(data_seed + sampler_seed) % 2**32`` and shares its loaded pair across all three
samplers. The plan and schema-5 per-seed lineage record those actual seeds and
row identities. The script's optional ``--data-file`` re-splits an explicit
cached selection+heldout pool without using calibration rows; inspection reads
none of that data. Task generation seed and native cache settings remain fixed
independently of these data splits.

Its runner accepts small lifecycle callbacks for run start/end, trial start/end,
heldout assessment start/end and campaign end. Run context identifies the sampler, seed
and public conditions; end stages receive typed outcomes. Logging extensions can
use those stages without changing the native objective or sampler.

MLflow is optional. Its nested settings are ``mlflow.enabled``,
``mlflow.tracking_uri``, ``mlflow.experiment_name`` and ``mlflow.log_traces``.
Default inspection does not import or initialize MLflow. When enabled, normal
setup in the runner selects an experiment and enables native DSPy autologging.
One campaign-level study run owns every trial, winner assessment and optimization
summary as a direct child. Sampler, seed and order remain parameters; trial
records also identify the native trial number. There is no intermediate seed
run. The MLflow callback records campaign reports on the parent; the explicit
``StudyArtifactsCallback`` prepares local plots and uploads only its returned
files to that study when logging context is available. Cookbook script/CLI entrypoints pass
``callbacks=(StudyArtifactsCallback(),)`` so aggregate/per-seed plots are written
locally under ``output/plots`` even without MLflow. Generic ``execute`` has an
empty callback default and does not render plots. Earlier experiments retain
their original grouping.
The MLflow callback records Optuna choices, objective accuracy and run outcomes;
native trace spans provide durations. Exact choice paths are preserved as a
JSON-valued parameter and trial artifact because MLflow parameter names reject
some characters in those paths. There is no Optuna autolog function or
deprecated integration callback.

The optional ``mlflow`` client extra is separate from the optional Compose
tracking service. ``--mlflow.enabled`` without a URI uses SQLite and artifacts
under the reserved output directory. To use the cookbook's local UI instead,
start its opt-in ``mlflow`` Compose profile and set
``--mlflow.tracking-uri http://127.0.0.1:5000``. See the
:doc:`sampler_comparison` guide for the normal setup commands. Disabled logging
needs neither the client extra nor the service.
