Optimize a hierarchical document review
=======================================

``examples.document_review`` is a complete offline application using ordinary
typed DSPy modules, explicit ``@register`` decorators, the package registry and
native Optuna search. It exposes two implementations for each of seven nominal
signature classes. No ``ModuleChoice`` or registry-building function is needed.

The task uses five small synthetic text-policy examples with require/forbid
rules. Every selected implementation returns deterministic native DSPy
predictions. The application configures no task LM or decision LM and makes no
provider request.

The requested hierarchy
-----------------------

The hierarchical implementation has this native module structure:

.. code-block:: text

   ReviewDocument[ReviewSignature]
   |
   +-- ExtractFacts[ExtractionSignature]
   |   |
   |   +-- ParseDocument[ParsingSignature]
   |   |
   |   +-- Summarize[SummarySignature]
   |
   +-- AssessRules[AssessmentSignature]
       |
       +-- CheckIndividualRule[RuleSignature]
       |
       +-- CombineResults[CombinationSignature]

Each node is an ordinary ``TypedModule[Signature]`` implementation with its own
nominal contract. A parent may orchestrate several children and transform their
outputs because its external contract is explicit; general source inference is
not required. Discovery continues through every active nested level of the
supported native module structure.

``CheckIndividualRule`` can be invoked repeatedly for different rules at runtime.
Those repeated invocations use one selected checker instance and do not create
a new structural parameter for every rule.

Seven portfolios, fourteen explicit implementations
---------------------------------------------------

Normal Python execution of the module's decorators populates the package
registry. These are fixed portfolios, not generated or discovered code:

.. list-table:: Exact nominal contracts and implementation IDs
   :header-rows: 1
   :widths: 34 33 33

   * - Signature
     - First implementation ID
     - Second implementation ID
   * - ``ReviewSignature``
     - ``review-pipeline``
     - ``review-unique``
   * - ``ExtractionSignature``
     - ``extract-hierarchical``
     - ``extract-flat``
   * - ``ParsingSignature``
     - ``parse-sentences``
     - ``parse-lines``
   * - ``SummarySignature``
     - ``summary-all``
     - ``summary-first``
   * - ``AssessmentSignature``
     - ``assess-individual``
     - ``assess-batch``
   * - ``RuleSignature``
     - ``rule-words``
     - ``rule-substring``
   * - ``CombinationSignature``
     - ``combine-all``
     - ``combine-first``

Eligibility uses exact signature class identity. The optimizer evaluates the
whole resolved review program; it does not add up assumed local component
scores. The final prediction includes extracted facts, original rule texts that
were violated, and an approval Boolean. The metric compares fact and violation
sets and the exact approval Boolean against the fixed validation examples.

The alternatives have observable differences. A line parser can leave several
sentences joined into one fact; a first-only summary can omit required evidence.
Substring matching can mistake ``passwordless`` for ``password`` or
``unencrypted`` for ``encrypted``. A first-only combiner can omit additional
violations. Whole-program validation measures all these effects together.

Replace a composite with a flat implementation
----------------------------------------------

Both extraction alternatives declare the same ``ExtractionSignature``. The
hierarchical implementation owns parser and summarizer modules:

.. literalinclude:: ../../examples/document_review.py
   :language: python
   :pyobject: ExtractFacts

The flat implementation performs its parsing and summarization inline and has
no child modules:

.. literalinclude:: ../../examples/document_review.py
   :language: python
   :pyobject: ExtractFactsFlat

Selecting ``extract-flat`` therefore removes the parser and summary choices from
that active architecture. It does not keep dormant predictor alternatives or
defer structural selection until inference. The common external contract lets
the unchanged review parent call either implementation in the same way.

The assessment portfolio provides a second conditional topology change:
``assess-individual`` contains a rule checker and a result combiner, while
``assess-batch`` performs assessment inline. Choosing the batch implementation
makes checker and combiner parameters inactive.

Native optimization without a registry argument
-----------------------------------------------

Import the application once in a fresh process so its explicit decorators run.
Then supply a native Optuna study and a whole-program metric:

.. code-block:: python

   import optuna

   from dspy_structure import StructuralOptimizer
   from examples.document_review import (
       ReviewDocument,
       dataset,
       metric,
       reference_parameters,
   )

   study = optuna.create_study(
       direction="maximize",
       sampler=optuna.samplers.TPESampler(seed=7, n_startup_trials=4),
   )

   study.enqueue_trial(reference_parameters(flat=False))

   study.enqueue_trial(reference_parameters(flat=True))

   optimizer = StructuralOptimizer(
       metric=metric,
       study=study,
       max_full_evals=12,
       track_stats=True,
   )

   validation = dataset()

   compiled = optimizer.compile(
       ReviewDocument(),
       trainset=validation,
       valset=validation,
   )

Omitting ``registry`` selects the package registry populated by the imported
decorators. There is no implicit merge with an application-owned registry. A
supplied study owns its sampler; use native ``RandomSampler(seed=7)`` in the
study for the Random baseline without changing any module, portfolio or metric.

The two enqueued configurations are complete explicit references. They make
the demonstration reproducible and ensure that both extraction topologies are
observed. They are not evidence that an unforced search independently found an
optimum. Other trials still use the selected native sampler. This application
sets TPE's startup window to four completed trials; it is a native Optuna
configuration rather than a separate search algorithm. The CLI requires a
budget of at least two evaluations so both reference trials can complete.

Active parameters follow the selected branches
----------------------------------------------

``ReviewSignature`` itself has a portfolio, so the root is a structural choice.
For the hierarchical reference, ``root`` selects ``review-pipeline``. Its child
parameter names then begin with ``root::review-pipeline``; descendants include
their selected implementation IDs before their own child paths.

The complete hierarchical reference has seven categorical parameters:

.. code-block:: text

   root = review-pipeline

   root::review-pipeline.a:extract_facts = extract-hierarchical
   root::review-pipeline.a:extract_facts::extract-hierarchical.a:parse_document = parse-sentences
   root::review-pipeline.a:extract_facts::extract-hierarchical.a:summarize = summary-all

   root::review-pipeline.a:assess_rules = assess-individual
   root::review-pipeline.a:assess_rules::assess-individual.a:check_individual_rule = rule-words
   root::review-pipeline.a:assess_rules::assess-individual.a:combine_results = combine-all

The flat-extraction reference keeps individual assessment but has five active
parameters. There are no parsing or summary parameters in that trial. A flat
batch assessment similarly removes its checker/combiner descendants. Inactive
parameters are absent from native ``trial.params`` rather than given dummy
values or scores.

.. code-block:: text

   root = review-pipeline

   root::review-pipeline.a:extract_facts = extract-flat

   root::review-pipeline.a:assess_rules = assess-individual
   root::review-pipeline.a:assess_rules::assess-individual.a:check_individual_rule = rule-words
   root::review-pipeline.a:assess_rules::assess-individual.a:combine_results = combine-all

Selecting a different root implementation gives descendants a different
branch-qualified prefix, such as ``root::review-unique``. Use the completed
trial's actual parameter mapping for reconstruction. ``reference_parameters``
returns complete known mappings for the two demonstration references; it is
application example code, not a second optimization engine.

Inspect both references and the actual winner
---------------------------------------------

Run the bounded example in a fresh process:

.. code-block:: console

   uv run python -m examples.document_review --budget 12 --seed 7 --sampler tpe

   uv run python -m examples.document_review --budget 12 --seed 7 --sampler random

The JSON report contains:

* ``portfolio``: each nominal signature and its two registered IDs.
* ``reference_replays``: complete hierarchical and flat parameter mappings,
  resolved native module trees and actual outputs.
* ``best_score`` and ``best_params``: the native study winner.
* ``best_tree`` and ``prediction``: the winning native module structure and its
  actual prediction.
* ``trials`` and ``metric_calls``: measured search results and counted metric
  expenditure.

Both complete reference architectures score 100 on these five validation
examples. Equal correctness does **not** prefer a flat, cheaper or faster
implementation: there is no cost or complexity term in this metric. The
demonstration establishes that the topology can change under the same nominal
contract; it does not claim that fewer modules necessarily improve runtime or
that the optimizer has measured such an improvement.

Executed offline runs with budget 12 and seed 7 produced:

.. list-table:: Actual example smoke results
   :header-rows: 1
   :widths: 28 24 24 24

   * - Native sampler
     - Completed trials
     - Metric calls
     - Best score
   * - TPE, startup window 4
     - 12
     - 60
     - 100.0
   * - Random
     - 12
     - 60
     - 100.0

Each run reported seven portfolios and fourteen implementations, with seven
active choices in the hierarchical replay and five in the flat-extraction
replay. On the first document, both reference outputs and the retained winner
returned:

.. code-block:: json

   {
       "facts": [
           "the archive is encrypted",
           "access is logged"
       ],
       "violations": [],
       "approved": true
   }

``describe_program`` reports records containing ``path``, ``implementation``
and ``signature`` from the resolved native DSPy program. Its module paths
describe the actual object structure. Optuna's branch-qualified parameter names
describe structural decisions; they are a different view of the same resolved
architecture. No custom execution graph or inference router is involved.

One full evaluation costs five metric calls, one per validation example. A
12-evaluation run therefore permits 60 counted metric invocations. Metric calls
are not model requests, tokens or dollars. The returned winner is directly
callable with ordinary DSPy semantics, and replay uses native ``FixedTrial``
through the same resolver without scoring or decision-model calls.

This guide includes source rather than importing the decorated application
inside documentation tests. Normal repeated imports are cached; forced reloads
with duplicate registration IDs fail. Before fresh-process replay, import the
same implementations with the same IDs and nominal contracts. Native whole-
program save/load preserves the actual selected state; typed application
classes require the extension installed for their ``TypedModule`` base but no
live registry, study or sampler during inference.

See :doc:`composition` for decorator lifecycle and isolated registries,
:doc:`search` for sampler controls, and :doc:`scoring` for reservations and
whole-program evaluation semantics.
