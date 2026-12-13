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
   sampler_comparison
   hotpotqa
   configuration
   methodology
   results

Each independent project owns ``data.py`` (pinned revision, source Row contract,
conversion and metrics), ``recipe.py`` (signatures/classes/adapters) and
``settings.py`` (Pydantic CLI settings). Shared support owns generic partitioning,
native evaluation, endpoint settings and reports. The decision application
explicitly depends on BoolQ to reuse its exact task/portfolio.
The separate sampler-comparison application reuses AG News's 39 complete
architectures as one fixed native root-choice domain to compare Random, TPE and
DecisionSampler by attempted trials to a
predeclared accuracy target when one is configured, or by best-score progression
over a fixed trial budget. The default limit is 39 native attempts per
sampler/seed. Random/TPE retain repeated proposals; decision sampling excludes
completed architectures and stops when its catalog is exhausted. Failed and
pruned attempts still count and do not retire a choice. The protocol therefore
compares semantic guidance together with decision-only exclusion, and remains
separate from historical nested/repeat-enabled results. It
reports trial scores, winners and separate heldout quality. Its script/CLI
entrypoints explicitly enable ``StudyArtifactsCallback`` for terminal local
aggregate and per-seed plots; generic ``execute`` has no hidden plot callback.
With MLflow enabled, one
campaign study owns the reports/plots and all trial, assessment and optimization
records as direct children; sampler and seed remain parameters. Durations stay
in native DSPy traces. Inspection remains offline; the prior local smoke proves execution
only and establishes no sampler-efficiency result.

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
   * - ``cookbook/hotpotqa``
     - Multi-hop QA over 192 pre-existing architectures
     - Answer F1, exact match and supporting-fact quality
   * - ``cookbook/sampler_comparison``
     - AG News paired Random/TPE/DecisionSampler experiment
     - Best score by trial; optional trials-to-accuracy-target

.. code-block:: powershell

   uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq --help
   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision --help
   uv run --locked --project cookbook/sampler_comparison python -m dspy_structure_cookbook_sampler_comparison

Use an absolute project path from another working directory. Imports, help and
default inspection remain offline. ``--run`` explicitly enables dataset loading
and inference; environment/dotenv sources and replacement of artifacts require
explicit options. Task endpoints use OpenAI-compatible chat. Decision endpoints
use native System One requests and separate validated settings; chat clients
cannot be used as DecisionSampler decision models. Model provisioning and identity
verification remain explicit application operations.

Historical local Ollama/OpenRouter measurements are retained in :doc:`results`
and :doc:`decision`. They predate this breaking 0.2 construction migration.
Their original source snapshots and raw reports remain unchanged. No fresh live
results or positive semantic-efficiency claim accompany the migration.
