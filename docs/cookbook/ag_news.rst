AG News: separate the event from its actors
===========================================

This recipe classifies a news item by its main event. Its structural alternatives
test whether an intermediate evidence summary or a final verification step is
useful. The code is ``cookbook/ag_news/src/dspy_structure_cookbook_ag_news/recipe.py``; all roots implement the
same ``NewsTopic`` contract.

Data and metric
---------------

This library owns its pinned ``DATASET``, row conversion and accuracy metric in
``dspy_structure_cookbook_ag_news.data`` and its Pydantic ``Settings`` in
``dspy_structure_cookbook_ag_news.settings``. Use it independently of the other
task libraries; shared support supplies only reusable infrastructure. See
:doc:`configuration` for nested endpoint settings, source precedence and repeat
run behavior.

The source is the `AG News dataset card at the pinned revision
<https://huggingface.co/datasets/fancyzhx/ag_news/blob/eb185aade064a813bc0b7f42de02595523103ca4/README.md>`_.
The task is four-way news classification. This loader samples selection examples
from ``train`` and held-out examples from ``test``, excluding repeated normalized
inputs across the two partitions.

``context`` contains the article text; ``question`` requests classification.
The canonical answers are ``world``, ``sports``, ``business`` and
``science_technology``. Accuracy compares the normalized answer with the gold
label; unsupported labels score zero. Native DSPy evaluation reports percentage
accuracy. Labels, sample identifiers and provenance are evaluation metadata, not
model inputs.

Three different programs
------------------------

.. code-block:: text

   direct: Direct
     predict: fixed native Predict(article, question -> answer)

   decomposed: CoarseThenFine
     topic: TopicEvidence choice -> notes
     decide: fixed native Predict(article, question, notes -> answer)

   reviewed: DraftThenVerify
     topic: TopicEvidence choice -> notes
     draft: fixed native Predict(article, question, notes -> draft)
     verify: fixed native Predict(article, question, notes, draft -> answer)

The ``topic`` choice is ``event-focus`` or ``entity-focus``. The former asks what
happened and which domain the action belongs to. The latter examines the central
actors and institutions while checking what they actually did. The decomposed
reference uses event focus; the reviewed reference uses entity focus. A reviewed
tree has one selectable child even though it makes three model calls: its draft
and verifier are fixed native predictors.

A technology company's earnings report illustrates why the distinction matters:
its actors suggest technology, while its main event may belong to business.
Evidence extraction can help resolve this ambiguity. It can also discard a
decisive detail or anchor the later predictor on an incorrect category. A
verifier can repair a draft or reinforce the same mistake. Successful executions
normally cost one, two or three logical model calls for the respective roots.

Materialize and change a reference offline
------------------------------------------

These complete parameter maps resolve the three trees without inference or data
downloads. A child parameter exists only under its active root branch.

.. testcode::

   from dspy_structure_cookbook_ag_news import build
   from dspy_structure import resolve_program

   recipe = build()
   direct_params = {"root": "direct"}
   decomposed_params = {
       "root": "decomposed",
       "root::decomposed.a:topic": "event-focus",
   }
   reviewed_params = {
       "root": "reviewed",
       "root::reviewed.a:topic": "entity-focus",
   }
   direct = resolve_program(recipe.student, registry=recipe.registry, params=direct_params)
   decomposed = resolve_program(recipe.student, registry=recipe.registry, params=decomposed_params)
   reviewed = resolve_program(recipe.student, registry=recipe.registry, params=reviewed_params)

   alternate_params = {
       **decomposed_params,
       "root::decomposed.a:topic": "entity-focus",
   }
   alternate = resolve_program(recipe.student, registry=recipe.registry, params=alternate_params)
   assert [len(program.predictors()) for program in (direct, decomposed, reviewed)] == [1, 2, 3]
   print(type(alternate.topic).__name__)

.. testoutput::

   EntityFocus

Run bounded local selection
---------------------------

After downloading the local model and starting Ollama, run from the repository
root in PowerShell:

.. code-block:: powershell

   uv run --locked --project cookbook/ag_news python -m dspy_structure_cookbook_ag_news `
     --run --task.base-url http://localhost:11434/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 `
     --trials 8 --seed 7 --sampler tpe --task.max-tokens 256 `
     --output evidence/cookbook-reproduction

This is a live model command, not a documentation test. The runner enqueues all
three references, then continues conditional structural search using only the
eight selection examples. Eight trials allow up to 64 selection metric calls;
a metric call evaluates a whole program, which may itself call the model three
times. After selection ends, it evaluates the references and fixed winner on
16 held-out examples. Held-out scores do not trigger further search.

For a sampler comparison, repeat with ``--sampler random`` and keep the remaining
arguments unchanged. It writes ``random-seed7.json`` next to the TPE report.
Both searches include the same enqueued references; random sampling is therefore
a comparison of later proposals within this experiment, not an unseeded baseline.
See :doc:`methodology` for the full procedure.

Read the evidence
-----------------

The command writes fresh results under ``evidence/cookbook-reproduction``.
The inspection example below reads the retained measured report instead.

The retained report is ``evidence/cookbook/ag_news/tpe-seed7.json``:

.. code-block:: python

   import json
   from pathlib import Path

   report = json.loads(Path("evidence/cookbook/ag_news/tpe-seed7.json").read_text())
   print(report["status"], report.get("best_params"))
   print(report["heldout_references"]["direct"]["quality_percent"])
   print(report["heldout_selected"]["quality_percent"])

For a completed report, compare the per-row predictions in ``heldout_references``
and ``heldout_selected``. Look for world/business or business/technology
confusions, and check whether verification changes correct drafts into errors.
``trials[*].observations`` records selection quality and logical-call cost;
``dataset`` records sample provenance. An eight-row selection set can overfit a
few ambiguous articles, so do not read a small held-out delta as a general
accuracy improvement. Published measurements and their scope are in
:doc:`results`.
