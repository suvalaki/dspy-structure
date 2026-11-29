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

Materialize a reference offline
--------------------------------

Registrations declare child slots, and explicit adapters inject their already
selected strategies into parent constructors before inference. Build every reference without dataset/model calls:

.. testcode::

   from dspy_structure_cookbook_boolq import build

   recipe = build()
   programs = {name: recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
               for name, params in recipe.references.items()}
   assert set(programs) == {"direct", "decomposed", "reviewed"}
   assert len(programs["direct"].predictors()) == 1

Run ``python -m dspy_structure_cookbook_boolq --help`` for typed settings.
Imports/help/default inspection are offline. ``--run`` explicitly enables pinned
dataset loading and real model calls; configure task endpoints and output paths
as described in :doc:`configuration`. Selection uses native Optuna and complete
program DSPy evaluation. Held-out rows are assessed only after selection.

Historical measurements in :doc:`results` use their recorded 0.1 source and
provider environment. This 0.2 construction migration does not recalculate their
scores or claim a fresh reproduction. Use a new output directory for current runs.
