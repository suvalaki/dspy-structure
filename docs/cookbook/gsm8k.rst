GSM8K: plan arithmetic or critique a draft
==========================================

This recipe compares three ways to solve an arithmetic word problem: answer
directly, make a plan before solving, or draft a solution and critique it before
answering. ``cookbook/gsm8k/src/dspy_structure_cookbook_gsm8k/recipe.py`` implements the alternatives as native
DSPy programs sharing the ``MathAnswer`` root contract.

Data and metric
---------------

This library owns its pinned ``DATASET``, row conversion and numeric metric in
``dspy_structure_cookbook_gsm8k.data`` and its Pydantic ``Settings`` in
``dspy_structure_cookbook_gsm8k.settings``. Use it independently of the other
task libraries; shared support supplies only reusable infrastructure. See
:doc:`configuration` for nested endpoint settings, source precedence and repeat
run behavior.

The source is `OpenAI's GSM8K dataset card at the pinned revision
<https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md>`_,
using configuration ``main``. The loader samples selection rows from ``train``
and held-out rows from ``test``. It extracts the final numeric gold answer after
the dataset's ``####`` marker; the worked gold solution is not a model input.

The external inputs are ``context: str`` (empty for this loader) and
``question: str``. The output is ``answer: str``, requested as a number without
units or explanation. The metric compares finite numeric values, accepting
equivalent representations such as ``42`` and ``42.0``; malformed numeric answers
score zero. Native DSPy evaluation reports numeric exact match as a percentage.
No generated code, calculator or execution engine is used: arithmetic is
performed by the language model.

Three different programs
------------------------

.. code-block:: text

   direct: Direct
     answer: fixed native Predict(problem -> answer)

   decomposed: PlanThenSolve
     plan: MathPlan choice -> notes
     solve: PlannedSolution choice(problem, notes -> answer)

   reviewed: DraftCriticCorrect
     draft: MathDraft choice(problem -> draft)
     critic: MathCritique choice(problem, draft -> notes)
     correct: CorrectedSolution choice(problem, draft, notes -> answer)

Each child has two implementations:

.. list-table:: Lower-level portfolios
   :header-rows: 1
   :widths: 20 40 40

   * - Stage
     - Native Predict
     - Native ChainOfThought
   * - Plan
     - ``plan-brief``
     - ``plan-reasoned``
   * - Solve
     - ``solve-direct``
     - ``solve-reasoned``
   * - Draft
     - ``draft-direct``
     - ``draft-reasoned``
   * - Critic
     - ``critic-direct``
     - ``critic-reasoned``
   * - Correct
     - ``correct-direct``
     - ``correct-reasoned``

All native prompting modules are explicitly constructed fixed helpers, avoiding recursive
replacement. ChainOfThought adds a short string rationale to one native model
call; it does not add a separate reasoning service. The reference trees choose
the Predict variants. Successful direct, decomposed and reviewed execution
normally costs one, two and three logical model calls, respectively.

A plan can expose whether a problem requires multiplication before subtraction.
It can also encode a wrong relationship that the solver follows. A critic may
spot a quantity error in a draft, but the same model can confidently endorse its
own mistake. The final solver and corrector receive the original problem so they
can repair intermediate advice. Extra calls provide an opportunity to improve,
not a guarantee.

Materialize a reference offline
--------------------------------

Registrations declare child slots, and explicit adapters inject their already
selected strategies into parent constructors before inference. Build every reference without dataset/model calls:

.. testcode::

   from dspy_structure_cookbook_gsm8k import build

   recipe = build()
   programs = {name: recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
               for name, params in recipe.references.items()}
   assert set(programs) == {"direct", "decomposed", "reviewed"}
   assert len(programs["direct"].predictors()) == 1

Run ``python -m dspy_structure_cookbook_gsm8k --help`` for typed settings.
Imports/help/default inspection are offline. ``--run`` explicitly enables pinned
dataset loading and real model calls; configure task endpoints and output paths
as described in :doc:`configuration`. Selection uses native Optuna and complete
program DSPy evaluation. Held-out rows are assessed only after selection.

Historical measurements in :doc:`results` use their recorded 0.1 source and
provider environment. This 0.2 construction migration does not recalculate their
scores or claim a fresh reproduction. Use a new output directory for current runs.
