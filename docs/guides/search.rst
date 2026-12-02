Native Optuna search and comparable choices
===========================================

After :doc:`construction` and :doc:`dependencies`, construction has an explicit
input: a root contract, fixed declarations/adapters and application settings.
The next responsibility is to evaluate those complete constructed programs.

.. _native-workflow:

Run a native objective and retain its winner
--------------------------------------------

Define the space and validation data, construct one program per native trial,
then evaluate it. The application supplies constructor kwargs in Registry.build
when its adapters need them. This small workflow reuses the no-settings leaf
lesson so the objective remains easy to inspect:

.. testcode:: native-workflow

   import dspy
   import optuna
   from examples.basic import Transform, dataset, make_registry, metric

   registry = make_registry()
   evaluate = dspy.Evaluate(devset=dataset(), metric=metric, num_threads=1, display_progress=False)
   study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
   best = {"score": float("-inf"), "program": None}

   def objective(trial):
       program = registry.build(Transform, trial)
       score = evaluate(program).score
       if score > best["score"]:
           best.update(score=score, program=program)
       return score

   # A queued baseline makes this teaching assertion deterministic.
   study.enqueue_trial({"root": "double"})
   study.optimize(objective, n_trials=2, timeout=30)
   winner = best["program"]
   assert study.best_value == 100.0
   assert winner(x=5).y == 10
   replayed = registry.build(Transform, optuna.trial.FixedTrial(study.best_params))
   assert replayed is not winner
   assert replayed(x=5).y == winner(x=5).y

Evaluate reports a percentage from per-example metric scores. The objective
retains the actual evaluated object on strict improvement, keeping the first
winner on ties. Native Optuna stores params and scores, not that object.
FixedTrial reconstructs initialization through unchanged adapters and arguments;
it does not recover evaluation-mutated state or an earlier resource cache.
Keep the resource owner open through program use. See :doc:`persistence` for
saving the actual winner and normal resource/class portability limits.

Compare categorical decision mechanisms
---------------------------------------

Write the objective directly: build from a root signature, evaluate the complete
program with native ``dspy.Evaluate``, return its scalar score. Pass native
``RandomSampler`` or ``TPESampler`` to ``optuna.create_study``. Use native
``study.optimize(n_trials=..., timeout=..., callbacks=...)`` and native storage.
There is no package optimizer, scoring protocol, scheduling loop or study schema.

For a fair categorical comparison, hold the registry, adapter initialization,
root arguments, dataset, metric and failure policy fixed. Vary only the sampler.
Selected adapters construct fresh graphs for every trial; applications must avoid changing their
closed-over resources or pre-existing module state across trials. The examples
use deterministic modules and fixed ``base=0`` for each mechanism.

.. testcode::

   from examples.nested import Task, dataset, make_registry, metric

   for sampler in (optuna.samplers.RandomSampler(seed=0), optuna.samplers.TPESampler(seed=0)):
       registry = make_registry()
       study = optuna.create_study(direction="maximize", sampler=sampler)
       evaluate = dspy.Evaluate(devset=dataset(), metric=metric, num_threads=1, display_progress=False)
       study.enqueue_trial({"root": "double"})
       study.optimize(lambda trial: evaluate(registry.build(Task, trial, base=0)).score, n_trials=1)
       assert study.best_params == {"root": "double"}
       assert study.best_value == 50.0

Registrations declare the fixed ordered direct child slots. The root and all
its direct child IDs are selected before parent adapter dispatch; descendants
follow in declaration order. All active structural selection and dispatch finish before any
component adapter or implementation constructor runs. Construction consumes those preselected slots once;
it performs no additional sampling. Use a unique most-specific adapter pattern
for each active direct-child selection. See :doc:`construction`.

Enqueued trials above verify equivalent materialization; they do not measure
sampler discovery. An initial implementation is a candidate only if registered.
Explicitly enqueue a baseline when the protocol requires one. Parameter names
must preserve a fixed ordered categorical domain; selected-ancestor names keep
conditional branches independent. Do not reuse a persisted study with changed
code, portfolios, arguments, data or objective without application validation.

Budgets and evidence
--------------------

Native trial/time limits are the default bounds. Timeout is checked at trial
boundaries and does not forcibly cancel an active evaluation. Count actual metric
invocations and task/selector calls in the application when the experiment needs
those units. A trial count is not a hard token, monetary or metric-call budget.
The former reservation-based metric-budget feature is deliberately removed.

``trial.set_user_attr("observations", {...})`` can retain explicit JSON evidence
for semantic history. ``study.get_trials()`` is the history source. Intermediate
``trial.report`` and native pruners are appropriate only for comparable scores,
such as shared ordered evaluation prefixes. A child score or structural depth is
not automatically an intermediate whole-program score. Pruning is not spending
control.

The root synthetic harness declares eleven complete architecture IDs for every
policy, replaying their original nested parameters through ``FixedTrial``.
Random, TPE and multivariate/group TPE retain native repeated proposals; uniform
mocked decision controls exclude completed architecture IDs and stop after the
eleventh successful evaluation. It
records exhaustive reference, best-so-far scores, configurations, metric and
selector calls, unique architectures and elapsed time:

.. code-block:: powershell

   uv run --locked python -m benchmarks.run --seeds 0 1 --budget 6 --output build/benchmark-complete-architectures.json

Existing artifacts require ``--overwrite``. Budgets below ten trials largely
exercise TPE startup sampling. Uniform semantic mocks ignore supplied evidence;
no positive semantic efficiency result is implied.
The recorded ``synthetic_complete_architecture_v2`` protocol includes the
catalog and repeat policies. Its exhaustive reference still evaluates every
original nested configuration. Keep these results separate from historical
nested-domain runs; the decision comparison changes repeat policy as well as
probability guidance. The harness retains its existing application timing fields.

Flex and GEPA
-------------

DSPy 3.5.0 Flex represents a complete module implementation as source, executed
through an interpreter. GEPA can optimize that source, including decomposition,
Python logic, control flow and predictor instructions. A custom ``code_proposer``
can restrict proposals to approved source variants. It is a serious competing
approach, not merely a prompt wrapper.

This package instead selects pre-existing native implementations, explicitly
constructs dependencies and uses Optuna's categorical lifecycle. GEPA introduces
evolutionary proposal/acceptance and different reflection/evaluation accounting.
Adopting it would change the algorithm being compared. No Flex source evolution
or private GEPA adapter is integrated here. See the `official Flex documentation
<https://dspy.ai/current/api/modules/Flex/>`_ and `GEPA API
<https://dspy.ai/current/api/optimizers/GEPA/overview/>`_.

Shared resource IDs do not add Optuna parameters or structural alternatives.
Provider invocation is lazy during materialisation and may fail after other
objects have been constructed. Record provider costs separately when relevant;
the caller owns cleanup and equivalent resource initialization across policies.
See :doc:`dependencies`.
