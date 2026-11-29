Independent real-data applications
==================================

Five task libraries construct ordinary DSPy programs from a root signature and
an explicitly populated ``Registry``. Each offers direct, decomposed and reviewed
pre-existing strategies. Registrations declare typed child slots; explicit
adapters bind each selected class's constructor before inference. Native Optuna owns categorical
selection and native DSPy evaluates each complete program.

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

Each independent project owns ``data.py`` (pinned revision, source Row contract,
conversion and metrics), ``recipe.py`` (signatures/classes/adapters) and
``settings.py`` (Pydantic CLI settings). Shared support owns generic partitioning,
native evaluation, endpoint settings and reports. The decision application
explicitly depends on BoolQ to reuse its exact task/portfolio.

.. list-table:: Applications
   :header-rows: 1

   * - Project
     - Task
     - Metric
   * - ``cookbook/sst2``
     - Movie-review sentiment
     - Accuracy
   * - ``cookbook/ag_news``
     - Four-way news topic
     - Accuracy
   * - ``cookbook/boolq``
     - Passage-grounded yes/no
     - Accuracy
   * - ``cookbook/gsm8k``
     - Arithmetic word problems
     - Numeric exact match
   * - ``cookbook/squad``
     - Extractive reading comprehension
     - Token F1 plus auxiliary exact match
   * - ``cookbook/decision``
     - BoolQ with separate semantic decision model
     - Same BoolQ quality/call objective

.. code-block:: powershell

   uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq --help
   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision --help

Use an absolute project path from another working directory. Imports, help and
default inspection remain offline. ``--run`` explicitly enables dataset loading
and inference; environment/dotenv sources and replacement of artifacts require
explicit options. Current endpoints are independently configured generic
OpenAI-compatible APIs. Optional Ollama administration and content-pinned model
verification remain provider-specific operations.

Historical local Ollama/OpenRouter measurements are retained in :doc:`results`
and :doc:`decision`. They predate this breaking 0.2 construction migration.
Their original source snapshots and raw reports remain unchanged. No fresh live
results or positive semantic-efficiency claim accompany the migration.
