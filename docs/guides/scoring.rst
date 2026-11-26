Scoring and evaluation budgets
==============================

Structural search maximizes one whole-program objective. The default scorer
delegates to native ``dspy.Evaluate`` on a fixed validation set. Supply either
``metric=...`` or ``scoring=...`` to ``StructuralOptimizer``; supplying both or
neither is an error. The scoring interface works with automatic discovery in
ordinary typed DSPy programs and with the lower-level ``ModuleChoice`` API.

Use the native evaluator
------------------------

A metric receives an example and prediction. Native ``Evaluate`` calls it with
two arguments; metrics may also accept an optional ``trace=None`` for use by
other native DSPy tools. Return a numeric task score. With a metric in [0, 1],
native evaluation reports a rounded percentage in [0, 100]. Structural search
keeps that percentage rather than converting it back to a fraction.

This primary API example starts with an ordinary predictor. Its exact nominal
signature has registered deterministic alternatives, so no task LM is required
for the selected implementations:

.. doctest::

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     sampler=optuna.samplers.RandomSampler(seed=7),
   ...     max_full_evals=3,
   ...     num_threads=2,
   ... )

   >>> compiled = optimizer.compile(
   ...     dspy.Predict(Transform),
   ...     trainset=dataset(),
   ...     valset=dataset(),
   ...     n_trials=2,
   ... )

   >>> optimizer.budget.used
   10

   >>> 0.0 <= optimizer.study.best_value <= 100.0
   True

``num_threads`` controls native example-level evaluation concurrency; architecture
trials remain sequential. Omit ``valset`` to reuse ``trainset`` for selection.
This does not create a held-out test set. Keep final test evaluation outside
structural optimization and its selection budget.

``ProgramScoring`` can also be used directly with an evaluation context and
reservation. This verifies exact parity with native ``Evaluate``:

.. doctest::

   >>> from dataclasses import replace
   >>> from dspy_structure.budget import MetricBudget

   >>> data = dataset()

   >>> context = EvaluationContext(
   ...     trainset=data,
   ...     valset=data,
   ... )

   >>> scorer = ProgramScoring(
   ...     metric,
   ...     num_threads=1,
   ... )

   >>> budget = MetricBudget(limit=len(data))

   >>> with budget.reserve(scorer.estimate_metric_calls(context)) as reservation:
   ...     result = scorer.score(Double(), replace(context, budget=reservation))

   >>> native = dspy.Evaluate(
   ...     devset=data,
   ...     metric=metric,
   ...     num_threads=1,
   ... )(Double())

   >>> result.objective == native.score
   True

   >>> budget.used, result.observations
   (5, {})

Most applications should let the optimizer create reservations. Direct use is
useful for writing or debugging a custom scoring strategy.

Choose one budget mode
----------------------

.. list-table:: Evaluation budget constructor parameters
   :header-rows: 1
   :widths: 23 27 50

   * - Parameter
     - Accepted value
     - Metric-call limit
   * - ``auto``
     - ``"light"``, ``"medium"``, ``"heavy"``
     - 20, 50 or 100 times ``len(valset)``.
   * - ``max_full_evals``
     - Positive integer
     - This value times ``len(valset)``.
   * - ``max_metric_calls``
     - Positive integer
     - This exact number of additional metric invocations.

Modes are mutually exclusive. When all are omitted, ``auto="light"`` applies.
``None`` leaves a mode unset. Boolean, zero, negative and fractional limits are
rejected. One full evaluation always means one validation-set equivalent of
metric calls, including for a custom strategy; it does not mean one trial.
The 20/50/100 presets are extension defaults, rather than GEPA's budget formula.

``n_trials`` and ``timeout`` in ``compile`` are additional native Optuna limits.
The first applicable stopping condition wins. Timeout is checked at trial
boundaries and does not cancel a running evaluation. If ``n_trials`` is omitted,
the metric-call limit also supplies a finite trial cap, including unsuccessful
or zero-call attempts. A program with no eligible structural choices is
evaluated once.

.. doctest::

   >>> limited = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_metric_calls=12,
   ...     seed=4,
   ... )

   >>> _ = limited.compile(
   ...     dspy.Predict(Transform),
   ...     trainset=dataset(),
   ... )

   >>> limited.budget.limit, limited.budget.used, limited.budget.remaining
   (12, 10, 2)

   >>> len(limited.study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
   2

The two remaining calls cannot fund another complete five-example evaluation.
For default scoring, this is checked before resolving another architecture, so
an unfunded trial does not spend semantic decision-model requests.

What counts and what does not
-----------------------------

Every instrumented metric invocation increments the counter **before** executing
the application metric. A metric exception counts as a call. A program exception
before its metric begins does not count. Native evaluator failure scores and
``dspy.settings.max_errors`` still determine task-error handling; reaching the
configured cancellation threshold raises instead of publishing that score.

A reservation atomically enforces its upper bound under native evaluation
threads. Unused capacity is released in ``finally`` paths. Refused over-budget
work never executes the application metric, and a sticky breach prevents the
optimizer from accepting an apparently successful result after an evaluator
caught the original budget error.

Budget units are metric invocations. They do not cap task-LM calls, semantic-LM
calls, tokens, latency or money. A single metric or program execution may itself
make several provider calls. Conversely, a deterministic program may use none.
Middleware cannot perform extra scoring. Custom scorers are responsible for
instrumenting all evaluation metrics; uninstrumented work is not observable by
the counter.

Implement a custom whole-program scorer
---------------------------------------

Implement ``estimate_metric_calls(context)`` and ``score(program, context)`` on
an ordinary object. The estimator receives active selections and no reservation;
return a conservative positive integer bound for a complete score. ``score``
receives the active reservation in ``context.budget``. Return a ``ScoringResult``
with a finite maximization objective and JSON-compatible observations.

The following strategy evaluates every validation example, with two full passes
for a selected staged implementation and one otherwise. Each result remains the
mean whole-program metric on the same validation examples. In a stochastic task,
different repeat counts change estimation variance; choose a replication policy
appropriate for the experiment and keep its interpretation consistent.

.. doctest::

   >>> class RepeatedScoring:
   ...     def repeat_count(self, context):
   ...         return 2 if "staged" in context.selections.values() else 1
   ...
   ...     def estimate_metric_calls(self, context):
   ...         return self.repeat_count(context) * len(context.valset)
   ...
   ...     def score(self, program, context):
   ...         counted_metric = context.budget.wrap(metric)
   ...         repeats = self.repeat_count(context)
   ...         scores = [
   ...             counted_metric(example, program(**example.inputs()))
   ...             for _ in range(repeats)
   ...             for example in context.valset
   ...         ]
   ...
   ...         return ScoringResult(
   ...             objective=100.0 * sum(scores) / len(scores),
   ...             observations={
   ...                 "repeats": repeats,
   ...                 "samples": len(scores),
   ...             },
   ...         )

For this controlled recipe, the lower-level example ``PairProgram`` uses shared
``ModuleChoice`` placeholders and independent nested offsets. Enqueue a known
configuration so the example verifies accounting without depending on search
convergence:

.. doctest::

   >>> study = optuna.create_study(direction="maximize")

   >>> study.enqueue_trial(
   ...     {
   ...         "shared::strategy": "staged",
   ...         "root.a:first::staged.a:adjuster": "plus_one",
   ...         "root.a:second::staged.a:adjuster": "zero",
   ...     }
   ... )

   >>> custom = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     scoring=RepeatedScoring(),
   ...     study=study,
   ...     max_metric_calls=12,
   ... )

   >>> best = custom.compile(
   ...     PairProgram(),
   ...     trainset=dataset(),
   ...     n_trials=1,
   ... )

   >>> best(x=10).y, study.best_value, custom.budget.used
   (41, 100.0, 10)

   >>> study.best_trial.user_attrs["scoring_observations"]
   {'repeats': 2, 'samples': 10}

Declare an upper bound rather than estimating an average cost. If actual work is
smaller, the reservation releases the difference. If the declared bound cannot
fit, the pending trial is pruned and search stops. If the scorer exceeds its
bound, compilation fails explicitly. Do not catch that breach and return a
partial score. If a metric cannot be wrapped, call ``context.budget.consume()``
immediately before each invocation as equivalent explicit accounting.

Read trial evidence
-------------------

The native study stores the objective as ``trial.value`` and structural decisions
as ``trial.params``. The optimizer records these JSON-compatible user attributes:

.. list-table:: Per-trial accounting and context
   :header-rows: 1

   * - Attribute
     - Meaning
   * - ``metric_calls``
     - Actual permitted metric invocations, including failures.
   * - ``metric_calls_reserved``
     - Bound of the acquired reservation; zero when none was acquired.
   * - ``scoring_observations``
     - Complete scorer observations, retained for later history context.
   * - ``structural_selections``
     - Active parameter-to-component mapping.
   * - ``structural_occurrences``
     - Occurrence-to-parameter mapping, including shared choices.
   * - ``structural_error``
     - Exception type for a failed configuration or scoring operation, when recorded.

Failed or pruned trials do not necessarily have scoring observations or complete
structural mappings. Always inspect ``trial.state`` before interpreting its
objective. Program observations describe joint configurations and do not assign
causal credit to individual components. Default semantic history may present
them to the decision model; keep sensitive data out unless disclosure is intended.

``track_stats=True`` additionally exposes a lightweight summary on
``optimizer.stats`` and ``compiled.structural_stats``. With diagnostics disabled,
``optimizer.stats`` is None. Current-run ``optimizer.budget.used`` and per-trial
counts remain available. Resuming a study starts a fresh expenditure budget;
historical trial counts remain recorded in Optuna.

For search limits and native samplers, see :doc:`search`. For failure diagnosis,
see :doc:`troubleshooting`. Exact API signatures are in
:doc:`../reference/scoring` and :doc:`../reference/parameters`.
