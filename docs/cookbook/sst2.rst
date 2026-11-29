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

Materialize a reference offline
--------------------------------

Registrations declare child slots, and explicit adapters inject their already
selected strategies into parent constructors before inference. Build every reference without dataset/model calls:

.. testcode::

   from dspy_structure_cookbook_sst2 import build

   recipe = build()
   programs = {name: recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
               for name, params in recipe.references.items()}
   assert set(programs) == {"direct", "decomposed", "reviewed"}
   assert len(programs["direct"].predictors()) == 1

Run ``python -m dspy_structure_cookbook_sst2 --help`` for typed settings.
Imports/help/default inspection are offline. ``--run`` explicitly enables pinned
dataset loading and real model calls; configure task endpoints and output paths
as described in :doc:`configuration`. Selection uses native Optuna and complete
program DSPy evaluation. Held-out rows are assessed only after selection.

Historical measurements in :doc:`results` use their recorded 0.1 source and
provider environment. This 0.2 construction migration does not recalculate their
scores or claim a fresh reproduction. Use a new output directory for current runs.
