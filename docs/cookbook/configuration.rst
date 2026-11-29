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

``task`` and ``decision`` are separate validated ``LMSettings`` values: model ID,
API base, credentials or explicit credential-variable reference, timeout, retries,
generation bounds and caching. Dotted CLI flags configure nested fields such as
``--task.model`` or ``--decision.base-url``. Neither model inherits the other's
credentials. Public metadata/reports omit raw secrets.

.. code-block:: powershell

   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision `
     --run --env-file .env --decision.api-key-env OPENAI_API_KEY `
     --task.base-url http://127.0.0.1:11435/v1 `
     --decision.base-url https://openrouter.ai/api/v1 `
     --decision.model openai/gpt-4.1-mini --output build/decision-new-run

That command is opt-in live usage, not an executed doctest. Generic endpoints
need no Ollama catalog/digest API. Provisioning and the historical pinned GGUF
verification are separate explicit provider-specific options. CLI scopes restore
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
