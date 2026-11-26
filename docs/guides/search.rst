Configure structural search
===========================

Search changes implementation identity inside a native DSPy program. It does
not change prompts, demonstrations, model weights, implementation code or the
registered portfolio. By default, ``StructuralOptimizer`` discovers eligible
ordinary typed modules, including ``TypedModule[Signature]`` composites and
``dspy.Predict(Signature)``, and recursively resolves matching registered
implementations. Matching uses the exact nominal
signature class. Equal names or field schemas do not establish compatibility.

``@register`` on a concrete typed class adds it to the package registry by
default; importing its application module executes that explicit opt-in.
Omitting ``StructuralOptimizer.registry`` uses the package registry. Supplying
an explicit registry uses only that isolated portfolio, without merging package
entries. Neither path scans code or automatically enrolls subclasses.

``ModuleChoice`` is a lower-level explicit control for eligible candidate
subsets and shared selection keys. Existing placeholder-based programs remain
supported. Set ``auto_discover=False`` when only explicitly embedded choices
should be optimized. Declare a composite's external contract with
``TypedModule[Signature]``. Legacy metadata and unchanged-forwarding inference
are deprecated migration routes; arbitrary internal predictors do not determine a
composite's external contract. The optimizer does not reconstruct the original
contract of a ``ChainOfThought`` from its transformed predictor signature.

Choose a native sampler
-----------------------

Native Optuna Random and TPE operate on the same conditional structural space
as ``DecisionSampler``. No sampler change requires rewriting the registry,
student, metric or scorer. Candidate factories are fixed before compilation;
only selected implementations are instantiated. Child choices appear only
inside their selected parent branch.

This example starts with a normal predictor. Its exact ``Transform`` signature
has a registered portfolio, so compilation can select deterministic task
implementations without making an LM call:

.. doctest:: search_random

   >>> import dspy
   >>> import optuna
   >>> from dspy_structure import StructuralOptimizer
   >>> from examples.conditional import Transform, dataset, make_registry, metric

   >>> random_sampler = optuna.samplers.RandomSampler(seed=7)

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     sampler=random_sampler,
   ...     max_full_evals=3,
   ... )

   >>> compiled = optimizer.compile(
   ...     dspy.Predict(Transform),
   ...     trainset=dataset(),
   ...     n_trials=2,
   ... )

   >>> optimizer.study.sampler is random_sampler
   True

   >>> len(optimizer.study.trials), optimizer.budget.used
   (2, 10)

   >>> isinstance(compiled, dspy.Module)
   True

The example's five validation examples cost five metric calls per complete
evaluation. Here ``n_trials=2`` stops before the three-evaluation budget is
spent. Omitting ``valset`` reuses ``trainset`` for selection; a held-out test
set remains the application's responsibility.

TPE controls belong to Optuna
-----------------------------

Configure TPE by constructing its native sampler and passing it to the
optimizer. For example, ``n_startup_trials`` controls how many initial trials
use startup sampling, and ``n_ei_candidates`` configures native acquisition
candidate sampling. The extension does not reinterpret those controls.

.. doctest:: search_tpe

   >>> import optuna
   >>> from dspy_structure import StructuralOptimizer
   >>> from examples.conditional import make_registry, metric

   >>> tpe = optuna.samplers.TPESampler(
   ...     seed=19,
   ...     n_startup_trials=3,
   ...     n_ei_candidates=24,
   ... )

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     sampler=tpe,
   ...     max_full_evals=8,
   ... )

   >>> optimizer.sampler is tpe
   True

When appropriate for an application's conditional space, Optuna also supports
``TPESampler(seed=19, multivariate=True, group=True)``. Grouped multivariate
search is an upstream experimental option at the pinned version and may emit
an ``ExperimentalWarning``. The default TPE startup count is ten; a benchmark
with fewer than ten trials primarily measures startup sampling, rather than
post-startup TPE adaptation.

If neither ``sampler`` nor ``study`` is supplied, the optimizer constructs a
native ``TPESampler(seed=seed)``. The optimizer's ``seed`` configures only this
default sampler. If you supply a sampler, configure its own ``seed``. If you
supply a study, that study already owns the sampler and its RNG state. None of
these seeds controls task-LM output, provider sampling, arbitrary factory state
or external resources.

A supplied study owns its sampler
---------------------------------

Provide an ordinary single-objective **maximize** study when you need native
trial history, storage, enqueued configurations, callbacks outside compilation,
or later resumption. Do not also pass ``sampler`` to the structural optimizer.
The study's own sampler is used; the optimizer's default seed does not replace
it.

.. doctest:: search_study

   >>> import dspy
   >>> import optuna
   >>> from dspy_structure import StructuralOptimizer
   >>> from examples.conditional import Transform, dataset, make_registry, metric

   >>> owned_sampler = optuna.samplers.RandomSampler(seed=23)

   >>> study = optuna.create_study(
   ...     direction="maximize",
   ...     sampler=owned_sampler,
   ... )

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     study=study,
   ...     max_full_evals=1,
   ...     seed=999,
   ... )

   >>> compiled = optimizer.compile(
   ...     dspy.Predict(Transform),
   ...     trainset=dataset(),
   ... )

   >>> optimizer.study is study and study.sampler is owned_sampler
   True

   >>> len(study.trials)
   1

For durable studies, use Optuna's native ``storage`` and ``study_name``
arguments when creating or loading the study. An SQLite storage URL, for
example, has the form ``sqlite:///study.db``. The extension stores compatibility
metadata and native trial user attributes in the same study; it adds no history
database. Reuse a consistent student, nominal contracts, registry order, code,
model configuration, datasets and objective. ``study_identity`` lets the caller
record a data/code/model/metric revision. Known incompatibilities fail rather
than silently replaying a different search space. Unchanged arbitrary closures
and external resources remain the caller's responsibility.

Budgets and execution limits
----------------------------

Choose one evaluation-budget mode:

* ``max_metric_calls`` limits counted metric invocations.
* ``max_full_evals`` expresses the same limit in validation-set equivalents.
* ``auto="light"``, ``"medium"`` or ``"heavy"`` allocates 20, 50 or 100
  validation-set equivalents. ``"light"`` is the default when no mode is set.

Each scoring operation declares a positive conservative metric-call bound.
The optimizer reserves that capacity before scoring, counts actual invocations
including metric exceptions, and releases unused capacity. It never launches a
full evaluation that cannot fit the declared bound. A reservation breach fails
explicitly even if a native evaluator catches the original exception. Partial
evaluations are not published as equivalent full scores. Custom scorers must
use the common reservation accounting for their metrics.

These units count metrics, not model calls, tokens, seconds or money. On resume,
the budget covers additional expenditure for the current compilation, while
historical trial consumption remains available. ``max_full_evals`` counts
validation-set equivalents rather than a trial count when a custom scorer has
a different per-score cost.

``compile(..., n_trials=..., timeout=...)`` adds native Optuna stopping limits.
Timeout is checked at trial boundaries and does not forcibly cancel an active
DSPy evaluation. Architecture trials always use ``n_jobs=1``. ``num_threads``
controls example concurrency inside native DSPy evaluation, not concurrent
architecture trials. A finite native trial cap also prevents endless attempts
when a failing task never reaches its metric.

Inspect results and replay
--------------------------

``optimizer.study`` exposes the native best trial, objective values,
conditional parameters and history. The returned program is the best completed
trial's concrete native DSPy module, preserving the evaluated copy when
available. Its inference does not need the registry, sampler or decision model.
Whole-program DSPy save/load is the deployment path for the actual selected
state; load executable artifacts only from trusted sources.

Replay through ``optimizer.reconstruct(student, params=...)`` or
``trial_number=...`` uses native ``FixedTrial`` and the same resolver without
evaluation or model sampling. Supply exactly one reconstruction source and
unchanged compatible factories. Structural replay reproduces selections; it
does not promise identical stochastic outputs or accumulated execution state.

When ``track_stats=True``, the optimizer retains a small summary and semantic
decision probability diagnostics. Scoring observations used by history remain
on native trials even without optional diagnostics. No live optimizer or study
object is attached to the returned program.

Run the synthetic benchmark
---------------------------

.. code-block:: console

   uv run python -m benchmarks.run --seeds 0 1 --budget 8 --output evidence/benchmark.json

The bounded offline harness compares native Random, TPE, grouped multivariate
TPE, and semantic mock prior/history/description/source configurations on one
small conditional space with an exhaustive reference. It writes raw JSON and
CSV with per-trial parameters, scores, best-so-far score versus counted metric
calls, unique completed architectures, decision calls and elapsed time.

Mock probability evidence is uniform and deliberately ignores semantics.
The semantic context ablations therefore test plumbing and reproducibility,
rather than semantic quality. An eight-trial smoke run is also below native
TPE's default ten-trial startup window. Use a larger explicit budget to measure
post-startup behavior, and report live semantic calls and comparable evaluation
conditions before making any real-model performance claim. Live provider
benchmarks are optional and are not run by offline tests or documentation.

See :doc:`semantic` for middleware, privacy, context bounds, and explicitly
configured live decision models.
