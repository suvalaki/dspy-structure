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

All native prompting modules are fixed opaque children, preventing recursive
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

Materialize and change a reference offline
------------------------------------------

These complete parameter maps create the trees without loading GSM8K or calling
a model. The alternate changes only the active planner implementation.

.. testcode::

   from dspy_structure_cookbook_gsm8k import build
   from dspy_structure import resolve_program

   recipe = build()
   direct_params = {"root": "direct"}
   decomposed_params = {
       "root": "decomposed",
       "root::decomposed.a:plan": "plan-brief",
       "root::decomposed.a:solve": "solve-direct",
   }
   reviewed_params = {
       "root": "reviewed",
       "root::reviewed.a:draft": "draft-direct",
       "root::reviewed.a:critic": "critic-direct",
       "root::reviewed.a:correct": "correct-direct",
   }
   direct = resolve_program(recipe.student, registry=recipe.registry, params=direct_params)
   decomposed = resolve_program(recipe.student, registry=recipe.registry, params=decomposed_params)
   reviewed = resolve_program(recipe.student, registry=recipe.registry, params=reviewed_params)

   alternate_params = {
       **decomposed_params,
       "root::decomposed.a:plan": "plan-reasoned",
   }
   alternate = resolve_program(recipe.student, registry=recipe.registry, params=alternate_params)
   assert [len(program.predictors()) for program in (direct, decomposed, reviewed)] == [1, 2, 3]
   print(type(alternate.plan).__name__)

.. testoutput::

   ReasonedPlan

Run bounded local selection
---------------------------

After downloading the model and starting Ollama, run from the repository root
in PowerShell:

.. code-block:: powershell

   uv run --locked --project cookbook/gsm8k python -m dspy_structure_cookbook_gsm8k `
     --run --task.base-url http://localhost:11434/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 `
     --trials 8 --seed 7 --sampler tpe --task.max-tokens 256 `
     --output evidence/cookbook-reproduction

This command makes real local model calls. The three complete references are
enqueued before later TPE proposals explore active child choices. Eight trials
on eight selection examples allow up to 64 metric calls. The number of logical
model calls can be higher because one whole-program metric call may require
three model calls.

The 16 held-out examples are evaluated only after structural selection is
finished. Their scores do not select another candidate. A few easy or unusually
difficult arithmetic problems can strongly affect such a small sample, and the
larger hierarchical search space creates more opportunities to overfit the
selection rows. See :doc:`methodology` for budgets, fixed generation conditions
and cache accounting. To study a different sampler, repeat the command with
``--sampler random``; its report has a different filename.

Read the evidence
-----------------

The command writes fresh results under ``evidence/cookbook-reproduction``.
The inspection example below reads the retained measured report instead.

The retained report is ``evidence/cookbook/gsm8k/tpe-seed7.json``:

.. code-block:: python

   import json
   from pathlib import Path

   report = json.loads(Path("evidence/cookbook/gsm8k/tpe-seed7.json").read_text())
   print(report["best_params"])
   print(report["heldout_selected"]["quality_percent"])
   print(report["heldout_selected"]["prediction_failures"])

Check for ``status == "complete"``. Compare the winner with every
``heldout_references`` entry, then inspect their ``rows`` to distinguish wrong
numbers from missing parsed answers. ``trials[*].observations`` separates
selection quality from a possible call penalty; ``conditions`` records the
objective and ``environment`` records the actual local model. Exact sample
identities and hashes are under ``dataset``. A short local run is an experiment
in structural selection, not an estimate of full GSM8K benchmark performance.
Measured results and their limitations are in :doc:`results`.
