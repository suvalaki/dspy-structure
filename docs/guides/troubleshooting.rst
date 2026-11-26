Troubleshooting and supported limits
====================================

Start with the exception and native study state. Configuration errors fail
explicitly; budget exhaustion and bounded recursive-architecture overflow are
stop/pruning conditions. They are not task scores. Live provider checks are
optional: the default examples and documentation tests run without credentials.

Inspect the study and accounting
--------------------------------

Use native Optuna trials to distinguish complete scores from failed or pruned
attempts. ``trial.value`` is meaningful for completed evaluations. Accounting
attributes are recorded in failure paths when a trial has started.

.. doctest::

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_metric_calls=10,
   ...     seed=2,
   ... )

   >>> _ = optimizer.compile(
   ...     dspy.Predict(Transform),
   ...     trainset=dataset(),
   ... )

   >>> summary = [
   ...     (t.number, t.state.name, t.user_attrs.get("metric_calls", 0))
   ...     for t in optimizer.study.trials
   ... ]

   >>> summary
   [(0, 'COMPLETE', 5), (1, 'COMPLETE', 5)]

   >>> optimizer.study.best_trial.number in {0, 1}
   True

When ``track_stats=True``, the small optimizer/winner summary is convenient for
display. The native study is the source of full trial history. See
:doc:`scoring` for the meaning of ``metric_calls``, reservations and observations.

Registration, discovery and resolution
--------------------------------------

.. list-table:: Structural configuration problems
   :header-rows: 1
   :widths: 24 36 40

   * - Symptom
     - Likely cause
     - Recovery
   * - A normal predictor is unchanged
     - Its exact nominal signature has no matching registered portfolio, or automatic discovery is disabled.
     - Reuse the original signature class in registration; check ``auto_discover`` and native/TypedModule contracts.
   * - ``TypedModule`` generic parameter is unresolved
     - The runtime class is generic or the object was created directly with ``TypedModule[Signature]()``.
     - Define and instantiate a concrete subclass with all contract type variables bound. Instance ``__orig_class__`` is not a declaration.
   * - Invalid or conflicting generic contract
     - A type argument is not a DSPy signature, or inherited branches establish different nominal classes.
     - Use one exact signature class throughout concrete generic inheritance. Same-schema classes are still distinct.
   * - Factory's generic contract differs from registration
     - The selected typed implementation explicitly declares another external signature.
     - Correct the registration or the class's generic declaration. It fails before evaluation rather than overriding the type.
   * - ``ContractError`` before execution
     - An active replaceable composite has no native/TypedModule contract.
     - Read the module path and reason. Use ``TypedModule[Signature]`` or ``fixed`` scaffolding; manual ``ModuleChoice`` controls remain supported.
   * - Contradictory contract declarations
     - Contract declarations identify different nominal classes; deprecated metadata is still checked during migration.
     - Correct the declaration at the reported module path. Equal schemas do not resolve a nominal contradiction.
   * - A wrapper has ``root`` parameters instead of child parameters
     - The wrapper's declared contract has a registered portfolio.
     - Use the actual completed trial's active parameters. Use ``fixed`` to retain an outer implementation; use manual mode when only placeholders should change.
   * - ``No eligible components``
     - An explicit placeholder has no matching candidates, or its subset excludes all valid candidates.
     - Register the exact signature class and inspect the subset and registry order.
   * - ``Unknown component ID`` or incompatible nominal signature
     - A candidate ID is missing or belongs to another signature.
     - Correct the ID or registration. Schema equality does not establish compatibility.
   * - Duplicate component ID
     - Two registrations or re-executed decorators use the same ID, including on module reload.
     - Choose unique stable IDs. For a deliberate independent-run reset use clear(), then explicitly repopulate; cached imports do not rerun decorators.
   * - Default optimizer has no alternatives
     - Modules defining @register classes have not been imported, or the package registry was cleared.
     - Import application implementations before compilation, or explicitly register existing classes after reset. The package performs no scanning or automatic subclass enrollment.
   * - Decorated alternative is absent from an explicit registry
     - Decoration used the package registry while the optimizer uses an isolated registry.
     - Pass the same explicit registry to both decorator and optimizer. Package entries are never merged automatically.
   * - Incompatible shared choice portfolio
     - Equal ``shared_key`` values have different nominal signatures or eligible portfolios.
     - Use the same contract and canonical eligible portfolio, or separate keys.
   * - Factory does not return a DSPy Module
     - A registered callable returns a value, a class, or another unsupported object.
     - Return a fresh native module from a no-required-arguments factory.
   * - Mutable copy state or broken shared reference
     - Native DSPy copying fell back to sharing mutable state or splitting aliases.
     - Make the application state safely copyable; do not remove the isolation check.
   * - Unsupported container location
     - A choice is hidden in an arbitrary custom container or unsupported dictionary key.
     - Use module attributes, lists, tuples, or dictionaries with supported string/non-boolean integer keys.
   * - Architecture exceeded expansion limits
     - A selected implementation repeatedly introduces choices without terminating.
     - Add a finite leaf implementation or correct the recursive composition; inspect pruned trials.

Different Python signature classes remain different contracts even if they have
identical fields and instructions. String signatures can create new classes;
keep an explicit named class when identity needs to match.

Unknown ordinary contracts are errors in automatic mode. The optimizer does
not run the program to discover their shape or silently treat them as fixed.
This example's undeclared composite is rejected without executing its forward:

.. doctest::

   >>> from dspy_structure import ContractError

   >>> executions = []

   >>> class Undeclared(dspy.Module):
   ...     def forward(self, x):
   ...         executions.append(x)
   ...         return dspy.Prediction(y=x + 1)

   >>> strict = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> try:
   ...     strict.reconstruct(Undeclared(), params={})
   ... except ContractError as error:
   ...     print(error.path)
   root

   >>> executions
   []

Declare ``TypedModule[Signature]`` for replaceable custom composites, or use
``fixed`` for retained scaffolding. The native compiled flag alone does not
establish a contract. Legacy Annotated/attribute/source contracts are deprecated;
see :doc:`migration` for replacements and warning checks.

Do not execute an unresolved lower-level placeholder. Compile it first:

.. doctest::

   >>> unresolved = ModuleChoice(Transform)

   >>> try:
   ...     unresolved(x=1)
   ... except RuntimeError as error:
   ...     print(type(error).__name__)
   UnresolvedModuleChoiceError

An ordinary typed program is the default high-level interface. ``ModuleChoice``
remains useful when a particular occurrence needs a candidate restriction or a
shared selection key. Modules created dynamically inside ``forward`` are not
compile-time structural choices. The optimizer does not execute forward to
discover runtime-created objects.

Scoring and budgets
-------------------

.. list-table:: Evaluation problems
   :header-rows: 1
   :widths: 24 36 40

   * - Symptom
     - Meaning
     - Recovery
   * - Empty validation set
     - There is no complete evaluation to compare.
     - Provide nonempty ``valset`` or nonempty ``trainset`` when reusing it.
   * - Mutually exclusive budget modes
     - Several of ``auto``, ``max_full_evals`` and ``max_metric_calls`` are set.
     - Supply one mode; leaving all unset uses light auto.
   * - Budget cannot fund one complete evaluation
     - The declared upper bound is larger than the available metric budget and no historical winner is available.
     - Increase the metric-call budget or use a justified smaller fixed validation set.
   * - Search stops with some calls remaining
     - The remaining capacity cannot fund another complete evaluation.
     - This is expected reservation behavior; inspect actual and reserved counts.
   * - ``BudgetContractError``
     - A scorer attempted metrics beyond its reservation, after closing, or without a reservation.
     - Declare a conservative upper bound and route every metric through the supplied accounting boundary.
   * - Scorer must return ``ScoringResult``
     - A custom scorer returned a bare numeric value or another object.
     - Return ``ScoringResult(objective=..., observations=...)``.
   * - Objective or observations rejected
     - The score is not a finite real scalar, or observations contain objects, sets or non-finite JSON values.
     - Convert to finite scalars and JSON-compatible mappings; preserve a consistent objective scale.
   * - Native ``Execution cancelled``
     - DSPy's configured error threshold or interruption cancelled evaluation.
     - Diagnose the task/metric failure first; retain native failure policy and inspect actual consumed calls.
   * - Metric count is smaller than the validation size
     - Some program executions failed before reaching the metric, or a custom scorer used less than its bound.
     - Inspect native failure results and the scorer's documented work; compare complete scores only.

Reservation breach remains an error even when a native evaluator catches the
original exception. Do not turn it into zero or return a partial score. Native
task failures may receive DSPy's configured failure score, which is separate
from a budget/configuration error.

A positive trial cap bounds repeated zero-cost or failed attempts. Timeout is
checked at native trial boundaries, so a running task call may outlast it.
Metric budgets do not measure provider calls, tokens or monetary cost.

Semantic decision evidence
--------------------------

``DecisionSampler`` requires a native ``dspy.LM`` independent of the application's
task LM. Supported native decision routes are Jev and a generative backend that
returns rich ``Choice`` probability evidence. The selector validates exactly the
eligible label set, finite nonnegative probabilities and positive total mass.
Invalid evidence fails; there is no silent uniform fallback.

.. list-table:: Semantic sampling problems
   :header-rows: 1
   :widths: 24 36 40

   * - Symptom
     - Meaning
     - Recovery
   * - Provider error before probability validation
     - Native DSPy rejected malformed provider evidence, authentication or transport behavior.
     - Check the native exception and provider configuration; do not bypass DSPy's adapter.
   * - Wrong labels, NaN, negative or zero total evidence
     - The probability vector does not describe the current portfolio.
     - Correct model/adapter output. Preserve exact component IDs and normalized usable mass.
   * - Some eligible candidates never appear
     - Their returned probability is zero, or a finite stochastic run did not sample them.
     - Inspect optional diagnostics; compare with native Random/TPE if exploration is required.
   * - Missing structural decision metadata
     - The semantic sampler was invoked outside the resolver's registered decision session.
     - Use the sampler through ``StructuralOptimizer``; do not manually sample structural parameter names without the bridge.
   * - Sampler already bound
     - The same semantic sampler is being reused by simultaneous compilations.
     - Finish the current compilation or use distinct sampler instances. Architecture trials are serial.
   * - Middleware changed mandatory decision contract
     - Custom enrichment modified candidate IDs or other immutable core context.
     - Add namespaced extension data while preserving the core contract.
   * - Context exceeds size bound
     - Serialized history, source or custom extensions exceed the configured limit.
     - Bound custom context and optional source/history disclosure; mandatory context is not silently truncated.
   * - Source unavailable
     - Python inspection cannot retrieve source for a candidate factory.
     - Use descriptions or custom context. Source middleware reports unavailable source rather than fabricating it.

Singleton portfolios may bypass the model. Enqueued native trial selections also
do not require a fresh semantic decision. History records whole configurations;
it does not prove an implementation's causal contribution. An offline mock proves
the mechanics, not semantic superiority. See :doc:`semantic` for backend setup,
history ablations, disclosure controls and executable HTTP mock recipes.

Resume, replay and loading
--------------------------

.. list-table:: Persistence problems
   :header-rows: 1
   :widths: 24 36 40

   * - Symptom
     - Meaning
     - Recovery
   * - Incompatible study metadata
     - Known registry, typed student, discovery, dependency, objective or revision settings changed.
     - Restore matching settings or create a new study. Import the same decorated implementations before fresh-process replay; do not edit metadata to conceal drift.
   * - Study has no structural metadata
     - Existing completed trials were not created by this compatible structural optimizer.
     - Use a fresh native study rather than treating unrelated scores as architecture evidence.
   * - Study is minimize or multi-objective
     - The extension supports one scalar maximization objective.
     - Create a single maximize study and define a consistent scalar metric.
   * - Extra, inactive or missing replay parameters
     - Parameters do not identify exactly the active architecture.
     - Use a completed compatible native trial's ``params`` and unchanged factories.
   * - Trial number is not completed
     - Replay was requested for a nonexistent, failed, waiting or pruned trial.
     - Choose a completed trial or supply a valid complete parameter mapping.
   * - Native pickle loading is not allowed
     - Whole-program load requires explicit trust authorization in pinned DSPy.
     - For a trusted artifact, use ``dspy.load(path, allow_pickle=True)``.
   * - Missing application module on load
     - Native serialization references application-defined code unavailable in deployment.
     - Install that application code and compatible dependencies; use native DSPy serialization conventions.
   * - State-only file does not recreate topology
     - Predictor state was loaded without reconstructing the selected modules.
     - Replay architecture first, then native ``load(state_path)``, or save the whole program.

Resumed budgets cover only additional expenditure. Historical winners are rebuilt
from unchanged factories unless the actual native winner was separately saved.
SQLite users should close native RDB sessions and dispose engines they own when
finished. The executable cleanup pattern is in :doc:`persistence`.

Supported boundaries
--------------------

Canonical discovery uses ``TypedModule[Signature]`` and native predictor/placeholder
contracts. Deprecated compatibility adapters are isolated and emit migration warnings. It does not perform general Python shape inference, discover a
codebase, invent candidate implementations, learn signature adapters, mutate
code, expand portfolios, or choose modules at inference time. Registration
remains explicit and application-owned. A registered implementation's root
contract is asserted by its registration; its implementation body can be arbitrary.
Active children need canonical contracts or explicit fixed boundaries. Arbitrary behavioral compatibility remains the application's
assertion; native validation measures task correctness.

This release supports fixed portfolios, conditional composition, serial
architecture trials, one scalar objective, native DSPy scoring, and native
Random/TPE or semantic probability sampling. Dynamic candidate growth, concurrent
architecture optimization, local component scoring/caching, nested prompt
optimization, model training and runtime routing remain outside this scope.

For a minimal starting point, use :doc:`../quickstart`. For exact parameters and
generated Python signatures, use :doc:`../reference/parameters` and
:doc:`../reference/index`.
