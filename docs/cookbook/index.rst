Real-data cookbook
==================

The first five recipes select the structure of real language-model programs. Each
starts with an ordinary DSPy predictor and an isolated portfolio containing a
direct baseline, two hierarchical alternatives, and interchangeable child
implementations. Intermediate predictions are passed to later stages; the
programs do not look up dataset rows or execute generated code.

The examples use native DSPy modules, signatures, prediction, evaluation and
copying, with native Optuna TPE or Random search. Importing a recipe or
materializing its reference architecture does not call a model. Dataset
downloads and local inference occur only when the runner is explicitly invoked.

.. toctree::
   :maxdepth: 1

   sst2
   ag_news
   boolq
   gsm8k
   squad
   decision
   methodology
   results

Choose a task
-------------

For a separate OpenRouter model acting as Optuna's sampler, see
:doc:`decision`. That sixth installable project uses the BoolQ hierarchy around
a pinned Hugging Face GGUF and demonstrates context middleware, adaptive history,
recorded probability evidence and a no-history ablation. Its default CLI is
offline; ``--run`` explicitly enables paid decision-model calls.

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
The optional cookbook dependencies are pinned to ``datasets==5.2.0`` and
``litellm==1.111.0``. They are not required for the core package or its offline
examples.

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

Every task project depends on ``dspy-structure`` and the shared cookbook
library's ``local`` extra. The shared library contains data conversion, the
``Recipe`` record, runner and report summarizer. Each task's ``recipe.py``
contains its actual signatures, modules and ``build()``. Core library runtime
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
The old ``examples.cookbook.*`` modules remain thin compatibility imports and
CLI wrappers after the cookbook projects have been installed. New application
code should import the installed libraries directly.

``--list`` only lists the five supported tasks. Actual runs download the pinned
public datasets through Hugging Face's standard cache. A project-local dataset
cache was avoided because its long paths caused Windows extraction failures.
The loader records repository revisions, split names, row indices and content
hashes in each experiment report.

Use an existing Ollama service
------------------------------

If Ollama is already running on port 11434, pull the chosen model and point the
runner at that service. CPU execution is supported and may be substantially
slower than GPU execution. These commands perform real downloads and inference;
they are not documentation tests.

.. code-block:: powershell

   docker exec ollama ollama pull qwen2.5:3b

   uv run --locked --extra cookbook python -m dspy_structure_cookbook.run `
     --tasks sst2 `
     --base-url http://localhost:11434 --model qwen2.5:3b `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --sampler tpe --max-tokens 256 `
     --output evidence/cookbook-reproduction

Replace ``ollama`` in the Docker command with your existing container's name.
For a host installation, use ``ollama pull qwen2.5:3b`` instead.

The runner requires the exact installed model tag and rejects tags identified
as cloud-backed by Ollama. No cloud model or paid decision provider is needed.
Model loading, download time and cache state can strongly affect elapsed time.

Use a separate GPU container
----------------------------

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
container. The configured request context is 4096 tokens and inference is
sequential; the runner also passes ``num_ctx=4096`` to the standard provider.

Run the same comparison with both samplers
------------------------------------------

Use the dedicated service's port for the following commands. The explicit
sample sizes reproduce the planned final protocol; the runner's general CLI
defaults may differ. The fresh output directory keeps reproduction separate
from the retained reports in ``evidence/cookbook``.

.. code-block:: powershell

   uv run --locked --extra cookbook python -m dspy_structure_cookbook.run `
     --tasks sst2 ag_news boolq gsm8k squad `
     --base-url http://127.0.0.1:11435 --model qwen2.5:3b `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --sampler tpe --max-tokens 256 `
     --output evidence/cookbook-reproduction

   uv run --locked --extra cookbook python -m dspy_structure_cookbook.run `
     --tasks sst2 ag_news boolq gsm8k squad `
     --base-url http://127.0.0.1:11435 --model qwen2.5:3b `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --sampler random --max-tokens 256 `
     --output evidence/cookbook-reproduction

Each report is written as ``<output>/<task>/<sampler>-seed<seed>.json``. Reusing
that path overwrites its previous report. Use a new output directory when
changing the model, prompts, portfolio, sample sizes or cost objective.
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
``references`` and human-readable ``topology``. This example materializes a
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
   from dspy_structure_cookbook.data import load_splits
   from dspy_structure_cookbook_sst2 import build

   recipe = build()
   selection, heldout, provenance = load_splits(
       "sst2",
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

   lm = dspy.LM(
       "ollama_chat/qwen2.5:3b",
       engine="litellm",
       api_base="http://127.0.0.1:11435",
       temperature=0,
       seed=7,
       max_tokens=256,
       num_ctx=4096,
       num_retries=0,
       timeout=120,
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
4. Add explicit dataset conversion, a pinned revision and a deterministic
   metric in ``data.py``. Add the task to the runner's explicit task list;
   there is no recipe scanner or separate optimization engine.
5. Test native copying, reference materialization, conditional parameters and
   intermediate dataflow with ``DummyLM`` before opting into real inference.

Choose models, prompts, sample sizes and any call penalty before inspecting
held-out outcomes. Fresh output directories preserve experiment history;
repeatedly tuning against the same held-out rows does not create new test
evidence. The :doc:`methodology` page explains the budget and reporting fields.
