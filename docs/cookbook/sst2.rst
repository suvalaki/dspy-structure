SST-2: choose how to read sentiment
===================================

This recipe asks whether a movie review is positive or negative. It compares a
single prediction with programs that inspect sentiment cues before deciding.
The implementation is ``cookbook/sst2/src/dspy_structure_cookbook_sst2/recipe.py``; every candidate exposes the
same ``Sentiment`` contract, so changing the root changes the whole strategy.

Data and metric
---------------

This library owns its pinned ``DATASET``, row conversion and accuracy metric in
``dspy_structure_cookbook_sst2.data`` and its Pydantic ``Settings`` in
``dspy_structure_cookbook_sst2.settings``. Use it independently of the other
task libraries; shared support supplies only reusable infrastructure. See
:doc:`configuration` for nested endpoint settings, source precedence and repeat
run behavior.

The loader uses `Stanford's SST-2 dataset card at the pinned revision
<https://huggingface.co/datasets/stanfordnlp/sst2/blob/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/README.md>`_.
Its labeled examples pair review text with binary sentiment. The cookbook draws
disjoint selection and held-out samples from the labeled ``validation`` split;
the held-out sample here is separate from the optimization sample, with both
drawn from the same labeled split.

The model receives only ``context`` (review text) and ``question``. Its
``answer: str`` should be ``negative`` or ``positive``. Accuracy compares the
normalized answer with the label; other labels score zero. Native DSPy evaluation
reports the mean as a percentage. Gold labels and provenance are retained on
examples for evaluation and are not model inputs.

Three different programs
------------------------

The reference trees are:

.. code-block:: text

   direct: Direct
     predict: fixed native Predict(Sentiment)

   decomposed: AnalyzeThenDecide
     analysis: SentimentEvidence choice -> notes
     decide: fixed native Predict(review, question, notes -> answer)

   reviewed: TwoPerspectives
     polarity: SentimentEvidence choice -> polarity_notes
     contrast: independent SentimentEvidence choice -> contrast_notes
     judge: fixed native Predict(review, question, both notes -> answer)

Both evidence positions can select ``polarity-cues`` (dominant evaluative
language) or ``negation-contrast`` (reversals, irony and contrast). The reviewed
reference uses one of each. Their selections are independent, so the optimizer
can also select the same implementation at both positions. The final decision
and judge are fixed native predictors; they do not introduce extra choices.

Successful direct, decomposed and reviewed executions normally make one, two and
three logical model calls, respectively. A review such as "promising at first,
but ultimately tedious" gives the contrast strategy a concrete reason to help.
On a plainly enthusiastic review, extra analysis can add cost or introduce an
incorrect reversal. Two perspectives from the same model need not be independent
evidence of correctness.

Materialize and change a reference offline
------------------------------------------

This code resolves native modules without loading data or calling a model. The
explicit registry keeps this portfolio separate from package registrations.

.. testcode::

   from dspy_structure_cookbook_sst2 import build
   from dspy_structure import resolve_program

   recipe = build()
   direct_params = {"root": "direct"}
   decomposed_params = {
       "root": "decomposed",
       "root::decomposed.a:analysis": "polarity-cues",
   }
   reviewed_params = {
       "root": "reviewed",
       "root::reviewed.a:polarity": "polarity-cues",
       "root::reviewed.a:contrast": "negation-contrast",
   }
   direct = resolve_program(recipe.student, registry=recipe.registry, params=direct_params)
   decomposed = resolve_program(recipe.student, registry=recipe.registry, params=decomposed_params)
   reviewed = resolve_program(recipe.student, registry=recipe.registry, params=reviewed_params)

   alternate_params = {
       **decomposed_params,
       "root::decomposed.a:analysis": "negation-contrast",
   }
   alternate = resolve_program(recipe.student, registry=recipe.registry, params=alternate_params)
   assert [len(program.predictors()) for program in (direct, decomposed, reviewed)] == [1, 2, 3]
   print(type(alternate.analysis).__name__)

.. testoutput::

   NegationContrast

Run bounded local selection
---------------------------

With Ollama serving the downloaded local model, run this from the repository root
in PowerShell. Dataset download and model inference are opt-in; the documentation
does not execute this command.

.. code-block:: powershell

   uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 `
     --run --task.base-url http://localhost:11434/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 `
     --trials 8 --seed 7 --sampler tpe --task.max-tokens 256 `
     --output evidence/cookbook-reproduction

The three references are enqueued first. Later trials can vary the active
evidence choices. Eight selection examples and eight trials allow up to 64 metric
calls during selection; model-call and token costs depend on the chosen tree.
Only after search finishes does the runner evaluate the fixed references and
winner on the 16 held-out examples. It does not use those scores to choose again.

To trade accuracy against logical calls, repeat the same command with
``--call-penalty 0.5 --output evidence/cookbook-cost`` appended. This subtracts
0.5 percentage points per mean logical model call from the selection objective.
It does not change the reported held-out accuracy. See :doc:`methodology` for
cache accounting and the distinction between calls, tokens and elapsed time.

Read the evidence
-----------------

The command writes fresh results under ``evidence/cookbook-reproduction``.
The inspection example below reads the retained measured report instead.

The retained report is ``evidence/cookbook/sst2/tpe-seed7.json``. Open a report after
``status`` becomes ``complete``:

.. code-block:: python

   import json
   from pathlib import Path

   report = json.loads(Path("evidence/cookbook/sst2/tpe-seed7.json").read_text())
   print(report["best_params"])
   print(report["heldout_selected"]["quality_percent"])
   print(report["heldout_delta_vs_direct"])

Compare ``heldout_selected`` with all three ``heldout_references``; inspect their
``rows`` for negation or contrast failures. ``trials`` contains selection outcomes,
not held-out measurements. ``dataset`` identifies the exact sampled rows and
revision. A small sample can prefer an unnecessarily expensive strategy by
chance, so treat this as a reproducible experiment rather than a benchmark claim.
Measured runs and their conditions belong in :doc:`results`.
