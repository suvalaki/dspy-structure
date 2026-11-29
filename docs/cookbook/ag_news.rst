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

Materialize a reference offline
--------------------------------

Registrations declare child slots, and explicit adapters inject their already
selected strategies into parent constructors before inference. Build every reference without dataset/model calls:

.. testcode::

   from dspy_structure_cookbook_ag_news import build

   recipe = build()
   programs = {name: recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
               for name, params in recipe.references.items()}
   assert set(programs) == {"direct", "decomposed", "reviewed"}
   assert len(programs["direct"].predictors()) == 1

Run ``python -m dspy_structure_cookbook_ag_news --help`` for typed settings.
Imports/help/default inspection are offline. ``--run`` explicitly enables pinned
dataset loading and real model calls; configure task endpoints and output paths
as described in :doc:`configuration`. Selection uses native Optuna and complete
program DSPy evaluation. Held-out rows are assessed only after selection.

Historical measurements in :doc:`results` use their recorded 0.1 source and
provider environment. This 0.2 construction migration does not recalculate their
scores or claim a fresh reproduction. Use a new output directory for current runs.
