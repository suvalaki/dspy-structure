Real-data cookbook
==================

The first five recipes select the structure of real language-model programs. Each
starts with an ordinary DSPy predictor and an isolated portfolio containing a
direct baseline, two hierarchical alternatives, and interchangeable child
implementations. Intermediate predictions are passed to later stages; the
programs do not look up dataset rows or execute generated code.

The examples use native DSPy modules, signatures, prediction, evaluation and
copying, with native Optuna TPE or Random search. Each library owns its dataset
contract, conversions, metrics, settings and portfolio. Importing a recipe,
inspecting settings or materializing a reference architecture does not call a
model. Dataset downloads and inference require an explicit ``--run``.

.. toctree::
   :maxdepth: 1

   sst2
   ag_news
   boolq
   gsm8k
   squad
   decision
   configuration
   methodology
   results

Choose a task
-------------

For an independently configured decision model acting as Optuna's sampler, see
:doc:`decision`. That sixth installable project reuses the BoolQ library and
demonstrates context middleware, adaptive history, probability evidence and a
no-history ablation. The retained historical run used a pinned Hugging Face GGUF
and OpenRouter selector. Current task and decision endpoints are independently
configurable; :doc:`configuration` documents settings and explicit source loading.

.. list-table::
   :header-rows: 1
   :widths: 18 28 35 19

   * - Recipe
     - Task
     - Hierarchical strategies
     - Quality metric
   * - :doc:`sst2`
     - Movie-review sentiment
     - Analyze then decide; compare two sentiment perspectives
     - Accuracy
   * - :doc:`ag_news`
     - Four-way news classification
     - Coarse evidence then classify; draft then verify
     - Accuracy
   * - :doc:`boolq`
     - Passage-grounded yes/no questions
     - Extract evidence then answer; compare support and counterevidence
     - Accuracy
   * - :doc:`gsm8k`
     - Arithmetic word problems
     - Plan then solve; draft, critique and correct
     - Numeric exact match
   * - :doc:`squad`
     - Extractive question answering
     - Select support then extract; draft, verify and refine
     - Token F1, with auxiliary exact match

Successful reference programs use one, two or three logical LM calls per
example. Additional stages can resolve an ambiguity, but can also amplify a
mistake. The cookbook measures that tradeoff rather than assuming that a larger
tree is better. Read :doc:`methodology` before interpreting :doc:`results`.

Install the optional dependencies
---------------------------------

Run commands from the repository root. Python 3.12 and 3.13 are supported.
Optional dataset/provider dependencies and Pydantic Settings are pinned in the
workspace lock. They do not enlarge the core library's runtime dependencies.

.. code-block:: powershell

   uv sync --locked --extra cookbook --extra docs

   uv run --locked --extra cookbook python -m dspy_structure_cookbook.run --list

Each recipe is an installable dependent project, rather than a repository-only
example module. The workspace contains:

.. code-block:: text

   cookbook/
     shared/   pyproject.toml -> dspy_structure_cookbook
     sst2/     pyproject.toml -> dspy_structure_cookbook_sst2
     ag_news/  pyproject.toml -> dspy_structure_cookbook_ag_news
     boolq/    pyproject.toml -> dspy_structure_cookbook_boolq
     gsm8k/    pyproject.toml -> dspy_structure_cookbook_gsm8k
     squad/    pyproject.toml -> dspy_structure_cookbook_squad
     decision/ pyproject.toml -> dspy_structure_cookbook_decision

Every task project depends on ``dspy-structure`` and the shared cookbook
library's ``local`` extra. Each task owns ``data.py`` (pinned specification,
conversion and metrics), ``recipe.py`` (signatures/modules/``build()``) and
``settings.py`` (typed CLI application). Shared support contains the generic
``DatasetSpec`` and sampling/provenance utilities, ``Recipe`` record, native
runner, validated LM settings and report summarizer. Core library runtime
dependencies are unchanged. The uv workspace intentionally uses one root
``uv.lock`` and environment, with a separate project manifest and entry point
for every recipe.

Run one project's default task with its module or console entry point:

.. code-block:: powershell

   uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 --list

   uv run --locked --project cookbook/sst2 dspy-cookbook-sst2 --list

These commands do not rely on the current directory being the repository.
Resolve an absolute project path first when invoking them elsewhere:

.. code-block:: powershell

   $project = (Resolve-Path cookbook/sst2).Path

   Push-Location $env:TEMP
   try {
     uv run --locked --project $project python -m dspy_structure_cookbook_sst2 --list
   } finally {
     Pop-Location
   }

Use the corresponding task/project name for AG News, BoolQ, GSM8K or SQuAD.
Import and run the installed libraries directly. The former
``examples.cookbook.*`` forwarding modules have been removed; ordinary API
lessons remain under ``examples/``. Shared report tooling is available as
``python -m dspy_structure_cookbook.summarize``.

Each recipe's ``--list`` prints only that recipe; the shared catalog CLI
lists the five task names. Default invocations print an offline description;
``--help`` uses native Pydantic CLI support. Actual runs download the pinned
public datasets through Hugging Face's standard cache. A project-local dataset
cache was avoided because its long paths caused Windows extraction failures.
The loader records repository revisions, split names, row indices and content
hashes in each experiment report.

Use an existing compatible endpoint
-----------------------------------

The common runner uses native DSPy ``LM`` with an OpenAI-compatible endpoint.
Model, API base, credential reference and generation settings are explicit nested
``task`` settings. It does not require Ollama administration/model-digest APIs.
These commands perform real downloads and inference, so they are not run by the
documentation tests. If Ollama already serves port 11434, one optional setup is:

.. code-block:: powershell

   docker exec ollama ollama pull qwen2.5:3b

   uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 `
     --run --task.base-url http://localhost:11434/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --sampler tpe --task.max-tokens 256 `
     --output evidence/cookbook-reproduction-tpe

Replace ``ollama`` in the Docker command with your existing container's name.
For a host installation, use ``ollama pull qwen2.5:3b`` instead.

Use another compatible API base and its model ID for a different service. CPU
execution may be substantially slower than GPU execution. Model loading,
download time and cache state strongly affect elapsed time. The generic route
has offline provider-boundary validation; it is not a new live reproduction of
the historical ``ollama_chat`` measurements.

Optional Ollama GPU provisioning
--------------------------------

The recorded GPU setup uses Docker with NVIDIA GPU support, an NVIDIA GeForce
RTX 2070 SUPER with 8 GB VRAM, and Ollama server 0.40.18. The following command
starts a separately named service, bound only to loopback port 11435, so an
existing service on port 11434 can continue running. The named ``ollama`` volume
stores model downloads.

.. code-block:: powershell

   docker run --detach --name dspy-cookbook-ollama `
     --gpus all `
     --publish 127.0.0.1:11435:11434 `
     --volume ollama:/root/.ollama `
     --env OLLAMA_CONTEXT_LENGTH=4096 `
     --env OLLAMA_NUM_PARALLEL=1 `
     --env OLLAMA_MAX_LOADED_MODELS=1 `
     ollama/ollama@sha256:1cabd20e1762a7a8444bf4a7110b346d923cd77ab6c97c984434140638c913ec

   docker exec dspy-cookbook-ollama ollama pull qwen2.5:3b

   docker exec dspy-cookbook-ollama ollama list

If that named container already exists, inspect it and use ``docker start
dspy-cookbook-ollama`` when appropriate instead of issuing another ``docker
run``. The setup does not require stopping or replacing an existing Ollama
container. This server setup selects a 4096-token context and sequential
inference. The generic OpenAI-compatible request does not pass Ollama-only
``num_ctx`` fields; generation limits must be supported by the chosen endpoint.

Run the same comparison with both samplers
------------------------------------------

Use the dedicated service's compatible API base for the following commands.
These explicit sample sizes match the historical selection/assessment protocol;
regular CLI defaults are 12 selection rows and 24 held-out rows. The current
generic transport is a fresh execution path. The output directory keeps new
measurements separate from retained reports in ``evidence/cookbook``.

.. code-block:: powershell

   uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 `
     --run --task.base-url http://127.0.0.1:11435/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --sampler tpe --task.max-tokens 256 `
     --output evidence/cookbook-reproduction-tpe

   uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 `
     --run --task.base-url http://127.0.0.1:11435/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --sampler random --task.max-tokens 256 `
     --output evidence/cookbook-reproduction-random

Repeat with the other recipe project/module names and a fresh task-specific
output root for their own tasks.
Each report is written as ``<output>/<task>/<sampler>-seed<seed>.json``. Existing
artifacts are rejected unless ``--overwrite`` is explicit. Use a new output
directory when changing model, prompts, portfolio, samples or objective.
Reports are complete only when their ``status`` is ``complete``.

Historical reports predate this packaging change. Their exact ten Python
sources, original dependency files, environment fingerprints and report hashes
are preserved in the :download:`source-snapshot manifest
<../../evidence/cookbook/source-snapshot/manifest.json>`. Existing raw JSON
reports have not been rewritten. Use that snapshot for historical source
reproduction; installed package imports describe the current project layout.

Inspect the ordinary module API offline
---------------------------------------

Each recipe's ``build()`` returns a small ``Recipe`` record: its isolated
``registry``, native ``student``, deterministic ``metric``, complete
``references``, recipe-owned ``dataset`` contract and human-readable ``topology``.
This example materializes a
two-stage program without loading a dataset or calling an LM:

.. testcode::

   from dspy_structure_cookbook_sst2 import build
   from dspy_structure import resolve_program

   recipe = build()

   program = resolve_program(
       recipe.student,
       registry=recipe.registry,
       params=recipe.references["decomposed"],
   )

   assert len(program.predictors()) == 2
   print(type(program).__name__)

.. testoutput::

   AnalyzeThenDecide

The integration points stay small:

* ``TypedModule[Signature]`` declares each composite's exact nominal contract.
* ``register(..., registry=local)`` enrolls explicit alternatives in the recipe's
  isolated registry. It does not scan modules or instantiate alternatives.
* Ordinary ``dspy.Predict(Signature)`` children become conditional choices when
  that signature has a registered portfolio.
* ``fixed(native_predictor, descend=False)`` keeps an implementation's internal
  native predictor or ChainOfThought atomic, preventing recursive replacement.
* ``StructuralOptimizer`` uses the recipe's registry and metric with a native
  Optuna study. The resulting program remains an ordinary native module.

Applications may use :doc:`../guides/composition`'s ``registry_scope`` helper
when they want context-local default registration. These recipes instead pass
an explicit registry, so their imports do not populate the package registry.
Deployment still needs the module definitions, DSPy and the ``TypedModule``
base package, but does not need an active study or registry. See
:doc:`../guides/persistence` for native inference and persistence.

Explore children or add a recipe
--------------------------------

Start with a recipe page's complete reference parameters. Change a child ID
while keeping its nominal signature compatible, then materialize the result
with ``resolve_program``. Inactive branches have no parameters. A changed root
can introduce a different set of children and therefore needs a complete map
for that branch.

Compile through the public API
------------------------------

The shared runner adds provenance, separate reference assessments, call counts,
checkpoints and replay checks. The underlying setup uses the same public API
as any application. This shorter live example downloads data and calls the
local model; use the runner above when producing comparable experiment records.

.. code-block:: python

   import dspy
   import optuna

   from dspy_structure import StructuralOptimizer
   from dspy_structure_cookbook.settings import LMSettings, build_lm
   from dspy_structure_cookbook_sst2 import build

   recipe = build()
   selection, heldout, provenance = recipe.load_splits(
       selection_size=8,
       test_size=16,
       seed=7,
   )

   study = optuna.create_study(
       direction="maximize",
       sampler=optuna.samplers.TPESampler(seed=7, n_startup_trials=2),
   )

   for params in recipe.references.values():
       study.enqueue_trial(params)

   lm = build_lm(
       LMSettings(model="qwen2.5:3b", base_url="http://127.0.0.1:11435/v1")
   )

   try:
       with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
           optimizer = StructuralOptimizer(
               registry=recipe.registry,
               metric=recipe.metric,
               num_threads=1,
               max_full_evals=8,
               study=study,
           )

           winner = optimizer.compile(
               recipe.student,
               valset=selection,
               n_trials=8,
           )

           result = dspy.Evaluate(
               devset=heldout,
               metric=recipe.metric,
               num_threads=1,
               max_errors=len(heldout) + 1,
           )(winner)

           print(study.best_params)
           print(result.score)
   finally:
       lm.close()

The held-out evaluator runs only after the study finishes. Replacing
``TPESampler`` with ``RandomSampler(seed=7)`` changes the search policy without
changing the program API. The reference trials count toward the eight-trial
selection limit. See :doc:`methodology` for the runner's optional cost objective.

Extend the cookbook
-------------------

For a new task, follow the existing conventional files:

1. Declare a root signature with ``context: str`` and ``question: str`` inputs,
   and an ``answer: str`` output. Declare separate intermediate contracts.
2. Implement a direct baseline and at least two meaningful hierarchical
   strategies. Register interchangeable lower-level implementations where
   structure should remain selectable; keep native execution leaves fixed.
3. Write ``build()`` to create an isolated registry and return a ``Recipe`` with
   the metric, three complete references and a readable topology description.
   Keep dataset loading and model binding outside module constructors.
4. Own explicit dataset conversion, its pinned ``DatasetSpec`` and deterministic
   metrics in the recipe's ``data.py``; attach that contract to ``Recipe``.
5. Add recipe-owned Pydantic ``Settings`` and a ``CliApp.run(Settings)`` entry
   point. The finite shared catalog is an optional compatibility convenience,
   not a requirement for using a recipe; no scanning enrolls a new library.
6. Test native copying, reference materialization, conditional parameters and
   intermediate dataflow with ``DummyLM`` before opting into real inference.

Choose models, prompts, sample sizes and any call penalty before inspecting
held-out outcomes. Fresh output directories preserve experiment history;
repeatedly tuning against the same held-out rows does not create new test
evidence. The :doc:`methodology` page explains the budget and reporting fields.
