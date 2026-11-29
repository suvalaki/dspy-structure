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

Materialize and change a reference offline
------------------------------------------

This code constructs all three native trees without inference or data download,
then explores a reasoned support selector under the decomposed root.

.. testcode::

   from dspy_structure_cookbook_squad import build
   from dspy_structure import resolve_program

   recipe = build()
   direct_params = {"root": "direct"}
   decomposed_params = {
       "root": "decomposed",
       "root::decomposed.a:support": "support-direct",
       "root::decomposed.a:extract": "extract-direct",
   }
   reviewed_params = {
       "root": "reviewed",
       "root::reviewed.a:draft": "draft-direct",
       "root::reviewed.a:verify": "verify-direct",
       "root::reviewed.a:refine": "refine-direct",
   }
   direct = resolve_program(recipe.student, registry=recipe.registry, params=direct_params)
   decomposed = resolve_program(recipe.student, registry=recipe.registry, params=decomposed_params)
   reviewed = resolve_program(recipe.student, registry=recipe.registry, params=reviewed_params)

   alternate_params = {
       **decomposed_params,
       "root::decomposed.a:support": "support-reasoned",
   }
   alternate = resolve_program(recipe.student, registry=recipe.registry, params=alternate_params)
   assert [len(program.predictors()) for program in (direct, decomposed, reviewed)] == [1, 2, 3]
   print(type(alternate.support).__name__)

.. testoutput::

   ReasonedSupport

Run bounded local selection
---------------------------

With Ollama serving the downloaded model, run from the repository root in
PowerShell:

.. code-block:: powershell

   uv run --locked --project cookbook/squad python -m dspy_structure_cookbook_squad `
     --run --task.base-url http://localhost:11434/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 `
     --trials 8 --seed 7 --sampler tpe --task.max-tokens 256 `
     --output evidence/cookbook-reproduction

This is an opt-in live inference command. The three complete references enter
the study first; later trials can vary the active child strategies. Eight
trials on eight selection examples allow up to 64 metric calls. Each metric
call scores one complete answer, while the selected architecture may require
three model calls and repeatedly include a long passage in prompts.

After selection finishes, the runner evaluates all three fixed references and
the fixed winner on 16 held-out examples. It does not use those scores to choose
again. Small selection sets can favor a strategy that happens to retrieve the
right spans for a few passages, so another seed or a larger untouched evaluation
may give a different picture. :doc:`methodology` describes passage separation,
sampling provenance, cost measurement and generation settings.

Read the evidence
-----------------

The command writes fresh results under ``evidence/cookbook-reproduction``.
The inspection example below reads the retained measured report instead.

The retained report is ``evidence/cookbook/squad/tpe-seed7.json``:

.. code-block:: python

   import json
   from pathlib import Path

   report = json.loads(Path("evidence/cookbook/squad/tpe-seed7.json").read_text())
   result = report["heldout_selected"]
   print(report["best_params"])
   print(result["quality_percent"], result["exact_match_percent"])
   print(result["mean_logical_lm_calls"])

Wait for ``status == "complete"`` before interpreting final measurements.
Compare F1 and exact match with ``heldout_references`` rather than comparing the
winner's held-out score with its selection score. Per-example ``rows`` include
both F1 and exact match, making extra words, missing tokens and absent parsed
answers visible. ``dataset`` records sampled rows and context-separation policy;
``environment`` records the actual model. These small-subset runs demonstrate
the selection workflow and do not establish full SQuAD benchmark performance.
See :doc:`results` for measured evidence and its conditions.
