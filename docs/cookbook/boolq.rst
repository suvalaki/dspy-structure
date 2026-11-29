BoolQ: compare support and counterevidence
==========================================

This recipe answers a yes/no question from a supplied passage. The search can
retain a direct answerer, add evidence extraction, or compare two independently
selected evidence strategies before judging. The implementation is
``cookbook/boolq/src/dspy_structure_cookbook_boolq/recipe.py`` and its root contract is ``BooleanAnswer``.

Data and metric
---------------

This library owns its pinned ``DATASET``, row conversion and accuracy metric in
``dspy_structure_cookbook_boolq.data`` and its Pydantic ``Settings`` in
``dspy_structure_cookbook_boolq.settings``. Use it independently of the other
task libraries; shared support supplies only reusable infrastructure. The
decision recipe explicitly imports this library's contract and portfolio. See
:doc:`configuration` for nested endpoint settings, source precedence and repeat
run behavior.

The source is `Google's BoolQ dataset card at the pinned revision
<https://huggingface.co/datasets/google/boolq/blob/35b264d03638db9f4ce671b711558bf7ff0f80d5/README.md>`_.
Examples contain a passage, a question and a boolean answer. The cookbook draws
disjoint selection and held-out samples from the labeled ``validation`` split,
excluding repeated normalized inputs.

Only ``context`` and ``question`` are model inputs. Gold booleans are converted
to the canonical strings ``yes`` and ``no``. The metric is normalized answer
accuracy; an unsupported answer string scores zero. Native DSPy evaluation
reports percentage accuracy. The passage is evidence for the actual question,
including its negation, entity and time qualifiers; the recipe does not retrieve
additional documents.

Three different programs
------------------------

.. code-block:: text

   direct: Direct
     predict: fixed native Predict(passage, question -> answer)

   decomposed: ExtractThenAnswer
     evidence: PassageEvidence choice -> notes
     answerer: fixed native Predict(passage, question, notes -> answer)

   reviewed: CompareEvidence
     support: PassageEvidence choice -> supporting_notes
     counter: independent PassageEvidence choice -> counter_notes
     judge: fixed native Predict(passage, question, both notes -> answer)

Every evidence position offers ``supporting-quotes`` and ``counter-evidence``.
The first looks for a short relevant phrase while preserving qualifiers. The
second challenges a superficial reading by checking contradictions, entities,
time and quantity. The reviewed reference uses one of each; either position may
select either implementation independently. The judge checks both notes against
the original passage rather than counting votes.

This hierarchy may help when a passage discusses a nearby entity or a different
time period from the question. It can hurt when the evidence extractor omits a
qualification or the counterevidence strategy invents doubt. Both perspectives
come from the same underlying model, so agreement alone does not validate an
answer. Successful direct, decomposed and reviewed executions normally make one,
two and three logical model calls.

Materialize and change a reference offline
------------------------------------------

The following code creates the native trees and explores a different evidence
strategy without calling a model or downloading data.

.. testcode::

   from dspy_structure_cookbook_boolq import build
   from dspy_structure import resolve_program

   recipe = build()
   direct_params = {"root": "direct"}
   decomposed_params = {
       "root": "decomposed",
       "root::decomposed.a:evidence": "supporting-quotes",
   }
   reviewed_params = {
       "root": "reviewed",
       "root::reviewed.a:support": "supporting-quotes",
       "root::reviewed.a:counter": "counter-evidence",
   }
   direct = resolve_program(recipe.student, registry=recipe.registry, params=direct_params)
   decomposed = resolve_program(recipe.student, registry=recipe.registry, params=decomposed_params)
   reviewed = resolve_program(recipe.student, registry=recipe.registry, params=reviewed_params)

   alternate_params = {
       **decomposed_params,
       "root::decomposed.a:evidence": "counter-evidence",
   }
   alternate = resolve_program(recipe.student, registry=recipe.registry, params=alternate_params)
   assert [len(program.predictors()) for program in (direct, decomposed, reviewed)] == [1, 2, 3]
   print(type(alternate.evidence).__name__)

.. testoutput::

   CounterEvidence

Run bounded local selection
---------------------------

With the downloaded model available through Ollama, run from the repository root
in PowerShell:

.. code-block:: powershell

   uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq `
     --run --task.base-url http://localhost:11434/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 `
     --trials 8 --seed 7 --sampler tpe --task.max-tokens 256 `
     --output evidence/cookbook-reproduction

This command performs real local inference. Search uses only the eight selection
examples and enqueues the three references before exploring other active child
choices. Eight trials allow up to 64 selection metric calls. Each metric call
scores a complete architecture; a three-stage tree can cost three model calls
per example even though it produces one scored answer.

Only after the search is finished are the three fixed references and winner
evaluated on 16 held-out rows. Those scores are reported without reselection.
Repeatedly changing prompts in response to those rows would turn them into
development data; use another untouched partition for a subsequent assessment.
See :doc:`methodology` for selection, caching and cost accounting.

Read the evidence
-----------------

The command writes fresh results under ``evidence/cookbook-reproduction``.
The inspection example below reads the retained measured report instead.

The retained report is ``evidence/cookbook/boolq/tpe-seed7.json``:

.. code-block:: python

   import json
   from pathlib import Path

   report = json.loads(Path("evidence/cookbook/boolq/tpe-seed7.json").read_text())
   print(report["best_params"])
   print(report["heldout_selected"]["quality_percent"])
   print(report["heldout_selected"]["mean_logical_lm_calls"])

Check ``status == "complete"`` before comparing final results. Inspect
``heldout_references`` alongside ``heldout_selected`` and their per-example
``rows``. A changed answer after the judge may reveal either a useful qualifier
check or an unnecessary reversal. ``trials`` contains selection measurements;
``dataset.selection`` and ``dataset.test`` identify the disjoint samples. A
16-example held-out result has substantial sampling uncertainty and does not
establish benchmark performance. See :doc:`results` for measured runs rather
than inferring that a deeper tree must win.
