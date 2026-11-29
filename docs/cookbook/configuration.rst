Configure and reuse a recipe
============================

Each recipe is a library with its own ``data.py``, ``recipe.py`` and
``settings.py``. Dataset revisions, row conversion, metrics and task settings
belong to that library. Shared support provides generic partitioning, validated
model settings, native DSPy evaluation and reports. Importing one task does not
require installing the other task libraries.

``build()`` returns a fresh explicit registry and student on every call. Importing
or reloading a recipe does not enroll alternatives in the package default
registry. Materializing a reference with ``resolve_program`` requires no model,
dataset download or scorer. The decision recipe deliberately depends on the
BoolQ library because it reuses that task's exact portfolio and dataset contract.
Each recipe also owns its Pydantic source ``Row`` schema; label and answer
validation does not silently coerce incompatible source values.

Typed settings and CLI
----------------------

Recipe-owned ``Settings`` classes extend shared Pydantic ``RecipeSettings``;
the decision recipe provides ``DecisionSettings`` with a separate ``decision``
model configuration. Their entry points use Pydantic Settings ``CliApp.run``.
The locked Pydantic Settings API supplies parsing, validation, nested fields,
boolean flags and help; there is no additional argument parser.

Typed construction and reference materialization remain ordinary library use:

.. testcode::

   from dspy_structure_cookbook_boolq import build
   from dspy_structure_cookbook_boolq.settings import Settings
   from dspy_structure import resolve_program

   settings = Settings(selection_size=8, test_size=16)
   first, second = build(), build()
   assert first.registry is not second.registry
   assert first.student is not second.student
   assert first.dataset.name == "boolq"
   assert set(first.dataset.convert_row(
       "validation", 0, {"passage": "The athlete won.", "question": "Did the athlete win?", "answer": True}
   ).inputs()) == {"context", "question"}
   direct = resolve_program(first.student, registry=first.registry, params=first.references["direct"])
   assert len(direct.predictors()) == 1
   print(settings.selection_size, settings.test_size, settings.task.model)

.. testoutput::

   8 16 qwen2.5:3b

These commands inspect the recipe without reading environment/dotenv settings,
loading datasets, making provider calls or creating output artifacts:

.. code-block:: powershell

   uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq
   uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq --help
   uv run --locked --project cookbook/boolq dspy-cookbook-boolq --list

``--run`` enables execution. Nested model fields use dotted flags such as
``--task.model`` and ``--task.base-url``. Pydantic list options accept JSON or
comma-separated values, for example ``--policies random,tpe`` in the decision
recipe. Run ``--help`` for the complete validated interface.

.. list-table:: Shared execution settings
   :header-rows: 1
   :widths: 28 25 47

   * - Flag
     - Regular recipe default
     - Meaning
   * - ``--run``
     - False
     - Explicitly download data and execute model calls.
   * - ``--selection-size`` / ``--test-size``
     - 12 / 24
     - Positive disjoint selection and held-out row counts.
   * - ``--trials``
     - 8
     - Includes the three enqueued reference trials; at least three.
   * - ``--seed``
     - 7
     - Dataset shuffle and structural sampler seed.
   * - ``--sampler``
     - ``tpe``
     - Native ``tpe`` or ``random``.
   * - ``--call-penalty``
     - 0
     - Finite nonnegative quality-point penalty per mean logical LM call.
   * - ``--output``
     - ``evidence/cookbook-runs``
     - Root for fresh reports; paths resolve from the invoking directory.
   * - ``--overwrite``
     - False
     - Explicit permission to replace existing run artifacts.
   * - ``--cache-dir``
     - None
     - Optional native disk-cache directory; default cache is scoped memory only.
   * - ``--log-level``
     - ``INFO``
     - Explicit CLI logging setup; imports install no logging handlers.
   * - ``--use-env`` / ``--env-file``
     - False / None
     - Enable process settings or one explicitly named dotenv file.

Decision settings retain eight selection rows, sixteen held-out rows, eight
trials and seed 7. They default to all four policies and write under
``evidence/cookbook-decision-runs``. At least four trials allow a sampled trial
after the three references. No refactor setting changes the finite portfolio,
metric, objective formula, reference ordering or held-out policy.

Independent OpenAI-compatible endpoints
---------------------------------------

``task`` and ``decision`` each contain an ``LMSettings`` value. The model is the
API model identifier, without an added DSPy transport prefix. For example,
``openai/gpt-4.1-mini`` is OpenRouter's API model identifier. The common builder
adds the native DSPy ``openai/`` transport prefix and constructs
``dspy.LM(engine="lm15", model_type="chat", ...)`` with ``JSONAdapter``.

.. list-table:: Nested LM settings
   :header-rows: 1
   :widths: 27 73

   * - Field
     - Meaning
   * - ``model``
     - Nonempty API model ID; regular task default ``qwen2.5:3b``.
   * - ``base_url``
     - Explicit HTTP(S) API base, normally ending in ``/v1``; regular task default ``http://localhost:11434/v1``.
   * - ``api_key`` / ``api_key_env``
     - Secret value or explicit credential-variable name; task and selector remain separate.
   * - ``temperature`` / ``max_tokens``
     - Generation temperature and positive output limit; task defaults 0 / 256.
   * - ``seed``
     - Provider generation seed, configured independently of structural sampling.
   * - ``timeout`` / ``num_retries``
     - Positive request timeout and nonnegative native retry count; task defaults 120 seconds / 0.
   * - ``cache``
     - Native response cache; task default True, selector default False.

For example, this makes real calls to an already configured compatible endpoint:

.. code-block:: powershell

   uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq `
     --run --task.model my-api-model --task.base-url http://127.0.0.1:8000/v1 `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --output evidence/boolq-endpoint-run

The endpoint only needs the native DSPy Chat Completions behavior used by these
signatures. A decision endpoint must also support the native rich ``Choice``
route. The common path never requests Ollama tags, model digests or an OpenRouter
catalog. Different compatible services can implement seeds, generation limits
and structured output differently. The refactor's offline provider tests do not
establish live output equivalence or repeat the historical quality measurements.

Explicit sources and secrets
----------------------------

Settings precedence is CLI values, explicit Python construction values, enabled
process settings, the explicitly named dotenv file, then recipe defaults.
Process settings are enabled with ``--use-env``; a dotenv file is enabled with
``--env-file PATH``. Both are applied only to an execution requested with
``--run``. No parent-directory dotenv search occurs and dotenv values are not
copied into ``os.environ``.

Settings use the ``DSPY_COOKBOOK_`` prefix and ``__`` for nested values, such as
``DSPY_COOKBOOK_TASK__MODEL`` or ``DSPY_COOKBOOK_DECISION__BASE_URL``. A credential
can instead be referenced by its explicit variable name:

.. code-block:: powershell

   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision `
     --run --env-file .env --decision.api-key-env OPENAI_API_KEY `
     --task.base-url http://127.0.0.1:11435/v1 `
     --decision.base-url https://openrouter.ai/api/v1 `
     --decision.model openai/gpt-4.1-mini `
     --output evidence/decision-endpoint-run

Keep credential values in an ignored, explicitly selected file or enabled
process environment. Prefer credential-variable names over secret values in
shell arguments. Pydantic secret fields and public report settings exclude raw
credentials. Neither model inherits the other model's credential.

Repeated execution and artifacts
--------------------------------

Regular report paths remain ``<output>/<task>/<sampler>-seed<seed>.json``.
Decision runs add a policy directory and environment/comparison artifacts.
CLI execution reserves its output root and rejects a nonempty directory unless
``--overwrite`` is explicit; direct driver use reserves its report path. Matching
artifacts may then be replaced while unrelated files remain. Failed checkpoints
remain reviewable; another run does not silently
resume an old Optuna study. A fresh run creates a fresh native study and fixed
registry snapshot. Use a new output root when changing experiment conditions.

Native task request caching may reuse responses for equivalent requests. The
CLI defaults to a scoped memory-only cache; ``--cache-dir PATH`` explicitly
enables native disk caching. The runner restores prior native DSPy settings/cache
state on exit, including errors,
so repeated library calls do not retain an accidental global task LM or cache.
Dataset partitions are repeatable for the same pinned data and seed. Registry
construction, inspection and architecture replay are repeatable without remote
calls. Remote model answers and timings are not promised deterministic.

Use the experiment driver as a library
--------------------------------------

``ExperimentDriver`` is a small application object around the existing native
APIs. Its visible methods are ``configure``, ``select``, ``finalize``, ``assess``
and ``verify_replay``; ``run`` executes those phases once, reserves the report,
checkpoints progress and returns a typed complete report. It delegates selection
and metric budgeting to ``StructuralOptimizer`` and native Optuna, and assessment
to native DSPy. It does not introduce a search loop or execution framework.

The settings object fixes inputs and bounds. A ``NativeStrategy("tpe")`` or
``NativeStrategy("random")`` supplies the native sampler;
``SamplerStrategy(name, sampler)`` accepts an explicitly configured sampler such
as ``DecisionSampler``. A new driver creates a new study. Drivers are single-use;
create a fresh driver and sampler for an independent run. The caller owns LM
and ``dspy.context`` lifetimes. Optional ``ExperimentData`` supplies already
prepared selection/held-out partitions and their provenance, so the driver need
not reload a dataset.

This complete library example makes real dataset/model calls when executed:

.. code-block:: python

   import logging
   from pathlib import Path

   import dspy

   from dspy_structure_cookbook.driver import ExperimentDriver, LifecycleEvent
   from dspy_structure_cookbook.reporting import CompleteReport
   from dspy_structure_cookbook.run import CallCounter
   from dspy_structure_cookbook.settings import LMSettings, build_lm
   from dspy_structure_cookbook.strategies import NativeStrategy
   from dspy_structure_cookbook_boolq import build
   from dspy_structure_cookbook_boolq.settings import Settings

   logging.basicConfig(level=logging.INFO)

   def observe(event: LifecycleEvent) -> None:
       if event.kind == "trial":
           logging.info("trial %s: %s", event.trial["number"], event.trial["state"])

   settings = Settings(
       run=True,
       selection_size=8,
       test_size=16,
       trials=8,
       output=Path("evidence/boolq-library-run"),
       task=LMSettings(model="qwen2.5:3b", base_url="http://127.0.0.1:11435/v1"),
   )
   counter = CallCounter()
   lm = build_lm(settings.task, callbacks=[counter])
   try:
       with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
           report: CompleteReport = ExperimentDriver(
               build(), settings, lm=lm, counter=counter,
               metadata=settings.task.public_metadata(),
               strategy=NativeStrategy("tpe"), callbacks=[observe],
           ).run()
       print(report["heldout_selected"]["quality_percent"])
   finally:
       lm.close()

Lifecycle callbacks are ordinary callables receiving a frozen ``LifecycleEvent``
with event kind (``phase``, ``trial``, ``complete`` or ``failure``), phase, recipe
name, report path and optional detached trial/objective/error-type fields.
Phase identifiers are ``configure``, ``selection``, ``finalize``, ``assessment``,
``replay`` and ``complete``. Trial events follow native storage completion,
including failed trials. Callbacks observe snapshots; editing them does not alter
the study. Ordinary callback exceptions are logged by type and isolated from
selection; interrupts propagate. Logging is Python's standard ``logging`` with
named library loggers. Imports install no handlers; CLIs explicitly configure
``--log-level``.

``dspy_structure_cookbook.reporting`` defines ``TypedDict`` consumer contracts:
``TrialRecord``, ``Assessment`` and the ``ExperimentReport`` union of
``InProgressReport``, ``FailureReport`` and ``CompleteReport``. Current JSON adds
``report_schema=1``. Progress retains available trial/phase details; a failure
sets ``status="failed"``, ``failed_phase`` and ``error_type`` while preserving
completed checkpoints. Provider exception text and credentials are not serialized.
Only ``status="complete"`` provides the complete fixed held-out/replay result.
Historical reports have no schema field and retain their original bytes and
measurement meanings. These report types describe output; Pydantic remains the
configuration interface.

Optional ecosystem tracking
---------------------------

MLflow documents DSPy experiment tracking through
`mlflow.dspy.autolog <https://mlflow.org/docs/latest/genai/flavors/dspy/optimizer/>`_,
including compile/evaluation and trace controls. Such tracking complements
standard diagnostic logs; an application can also adapt the driver's ordinary
lifecycle callbacks to its existing tracker. The cookbook adds no MLflow
dependency, tracking server or tracing abstraction. Autolog coverage of this
custom structural optimizer has not been verified, so native DSPy autolog support
should not be read as a claim that every structural event is captured.

Ollama remains an explicit option
---------------------------------

:doc:`index` retains an optional Docker Ollama provisioning recipe. Configure
its OpenAI-compatible API base for ordinary task execution. Server context and
parallelism are provider setup choices rather than generic API fields.

The decision recipe's ``--verify-pinned-ollama`` separately checks the historical
Qwen GGUF content against the pinned Hugging Face SHA256, using Ollama's model
administration API. It requires that exact task-model tag. Its optional
``--openrouter-catalog`` snapshots public model rates for that provider. Neither
option is required for another compatible endpoint. Content verification pins
weights; it does not make a new protocol run identical to the archived historical
LiteLLM/Ollama execution. See :doc:`methodology` and :doc:`decision` for that
boundary and the retained evidence.
