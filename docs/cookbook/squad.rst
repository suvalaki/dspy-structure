SQuAD: choose evidence extraction or answer review
==================================================

This recipe answers a question by copying a short span from a supplied passage.
It compares direct extraction, evidence selection followed by extraction, and
draft verification followed by refinement. The alternatives in
``cookbook/squad/src/dspy_structure_cookbook_squad/recipe.py`` share the ``ReadingAnswer`` root contract.

Data and metric
---------------

This library owns its pinned ``DATASET``, row conversion, token F1 and auxiliary
exact-match metric in ``dspy_structure_cookbook_squad.data`` and its Pydantic
``Settings`` in ``dspy_structure_cookbook_squad.settings``. Use it independently
of the other task libraries; shared support supplies reusable infrastructure.
See :doc:`configuration` for nested endpoint settings, source precedence and
repeat run behavior.

The source is the `SQuAD dataset card at the pinned revision
<https://huggingface.co/datasets/rajpurkar/squad/blob/7b6d24c440a36b6815f21b70d25016731768db1f/README.md>`_,
using configuration ``plain_text``. This is passage-based extractive question
answering. The loader takes disjoint selection and held-out samples from labeled
``validation`` data and additionally excludes shared normalized passages across
the two samples, reducing overlap between questions about the same context.

Only ``context`` and ``question`` reach the model; the output is ``answer: str``.
The selection metric is official-style token F1: lowercase, remove punctuation
and English articles, normalize whitespace, then compute token-overlap F1 and
take the maximum across the example's gold answers. Native DSPy evaluation
reports its mean as a percentage. The report also includes normalized maximum
exact match as a secondary measure. Gold answer spans are evaluation metadata.

Three different programs
------------------------

.. code-block:: text

   direct: Direct
     answer: fixed native Predict(passage, question -> answer)

   decomposed: SupportThenExtract
     support: SupportSelection choice -> evidence
     extract: SupportedExtraction choice(passage, question, evidence -> answer)

   reviewed: DraftVerifyRefine
     draft: ReadingDraft choice(passage, question -> draft)
     verify: AnswerVerification choice(passage, question, draft -> notes)
     refine: RefinedAnswer choice(passage, question, draft, notes -> answer)

Every lower-level role has two native prompting strategies:

.. list-table:: Lower-level portfolios
   :header-rows: 1
   :widths: 20 40 40

   * - Stage
     - Native Predict
     - Native ChainOfThought
   * - Support
     - ``support-direct``
     - ``support-reasoned``
   * - Extract
     - ``extract-direct``
     - ``extract-reasoned``
   * - Draft
     - ``draft-direct``
     - ``draft-reasoned``
   * - Verify
     - ``verify-direct``
     - ``verify-reasoned``
   * - Refine
     - ``refine-direct``
     - ``refine-reasoned``

The references choose Predict variants. Each ChainOfThought variant adds a short
string rationale within one native model call. Native predictors are fixed
opaque internals, so they do not recursively become new structural choices.
Successful direct, decomposed and reviewed execution normally takes one, two and
three logical model calls.

Selecting evidence can focus an extractor on the relevant sentence when several
dates or people appear in a passage. Selecting the wrong sentence can instead
remove the needed clue, although the extractor still receives the full passage.
A verifier can correct an unsupported draft, or turn a correct span into a
paraphrase that loses exact match. Token F1 rewards partial overlap, so always
inspect exact match as well when assessing answer boundaries.

Materialize a reference offline
--------------------------------

Registrations declare child slots, and explicit adapters inject their already
selected strategies into parent constructors before inference. Build every reference without dataset/model calls:

.. testcode::

   from dspy_structure_cookbook_squad import build

   recipe = build()
   programs = {name: recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
               for name, params in recipe.references.items()}
   assert set(programs) == {"direct", "decomposed", "reviewed"}
   assert len(programs["direct"].predictors()) == 1

Run ``python -m dspy_structure_cookbook_squad --help`` for typed settings.
Imports/help/default inspection are offline. ``--run`` explicitly enables pinned
dataset loading and real model calls; configure task endpoints and output paths
as described in :doc:`configuration`. Selection uses native Optuna and complete
program DSPy evaluation. Held-out rows are assessed only after selection.

Historical measurements in :doc:`results` use their recorded 0.1 source and
provider environment. This 0.2 construction migration does not recalculate their
scores or claim a fresh reproduction. Use a new output directory for current runs.
