Parameter selection guide
==========================

Exact Python signatures, data fields, return types and raised errors are in the
:doc:`index`. This page explains how the main settings work together.

StructuralOptimizer construction
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Parameter
     - Default
     - Meaning and interactions
   * - ``registry``
     - Required
     - Explicit fixed implementations keyed by exact signature class; snapshotted per compile.
   * - ``metric`` / ``scoring``
     - Exactly one required
     - Whole-program native metric or custom strategy with a positive declared call bound.
   * - ``auto_discover``
     - ``True``
     - Discover ordinary typed modules. False resolves only explicit placeholders.
   * - ``sampler``
     - Native TPE
     - Supply Random, TPE or DecisionSampler. Conflicts with a supplied study.
   * - ``study``
     - ``None``
     - Native single-objective maximize study; owns its sampler, storage and history.
   * - ``auto``
     - ``light`` if no budget mode is set
     - Light/medium/heavy mean 20/50/100 validation-set equivalents.
   * - ``max_full_evals``
     - ``None``
     - Positive integer multiplied by validation-set length, including with custom scoring.
   * - ``max_metric_calls``
     - ``None``
     - Positive hard limit on additional actual metric invocations for this compile.
   * - ``num_threads``
     - ``None``
     - Native Evaluate example concurrency when using metric; custom scoring owns its concurrency.
   * - ``seed``
     - ``None``
     - Seeds default TPE only. Seed a supplied sampler on that sampler itself.
   * - ``track_stats``
     - ``False``
     - Adds lightweight winner/optimizer stats and semantic probability diagnostics. Required trial accounting remains available regardless.
   * - ``study_identity``
     - ``None``
     - Caller revision for code, factories, model, data and metric. Change when any evaluation condition changes.
   * - ``objective_description``
     - Maximize whole-program validation metric
     - Mandatory nonempty semantic context describing the objective; also stored in study identity.

Budget modes ``auto``, ``max_full_evals`` and ``max_metric_calls`` are mutually
exclusive. None measures LM requests, tokens, dollars or hard wall-clock time.
Native task failures can consume zero metric calls. A default finite attempt cap
prevents endlessly evaluating zero-call failures.

Compile and reconstruct
------------------------

``compile(student, *, trainset, valset=None, n_trials=None, timeout=None)`` takes
a native DSPy module. ``trainset`` is required and retained in evaluation context.
``valset=None`` reuses trainset; explicit validation data must be nonempty.
``n_trials`` is a positive native attempt cap. If omitted, the metric-call limit
also caps attempts. A program without active choices gets one trial.
``timeout`` must be positive and finite and is checked at trial boundaries.

``reconstruct(student, *, trial_number=None, params=None)`` requires exactly one
source. Trial numbers must identify a completed trial. Params must contain exactly
the active selections. Reconstruction samples nothing and evaluates nothing.
Use unchanged contracts, factories, initial states and discovery mode.

Registry and explicit placeholders
----------------------------------

``register(signature, factory, *, id, description='', metadata=None)`` requires
an actual DSPy signature class, a zero-argument callable and a globally unique,
nonempty ID. Registration does not call the factory. ``register_module`` takes a
native module prototype in place of factory and preserves its copied state.
``description`` is optional semantic context; ``metadata`` is copied/frozen
application data. Factories and external resources cannot be frozen automatically.

``ModuleChoice(signature, *, candidates=None, shared_key=None)`` is the explicit
lower-level interface. None selects from all registered implementations. A subset
must be nonempty, unique and nominally compatible; registry order is canonical.
``shared_key`` ties IDs across occurrences, with separate concrete instances.
It requires identical contracts and portfolios. Exact object aliases share an
instance independently of whether a sharing key is supplied.

DecisionSampler and middleware
------------------------------

``lm`` is a required native DSPy LM dedicated to structural decisions.
``seed`` seeds local NumPy weighted sampling and native nonstructural fallback.
``history=True`` prepends ``OptunaHistoryMiddleware(max_trials=20)``;
``history=False`` disables that default, allowing a custom history window to be
provided in ``middleware``. Middleware runs in supplied order after the default.
``max_context_chars=65536`` bounds serialized character count; overflow fails
instead of silently losing mandatory data. ``decision_calls`` reports actual
selector invocations in the current/most recent compilation; binding resets it.

``OptunaHistoryMiddleware(max_trials=20)`` requires a positive bound on recent
completed trials and includes the best once if absent. Source middleware's
``max_chars=4000`` bounds inspected factory source per candidate. Descriptions and
source are explicit opt-ins; source may be unavailable or incomplete. All
enrichments must be JSON-compatible and leave the decision contract unchanged.

Scoring and result fields
-------------------------

``ProgramScoring(metric, num_threads=None)`` returns the native percentage score.
``ScoringResult(objective, observations={})`` accepts a finite real scalar
(excluding booleans) and a JSON-compatible mapping. Values are validated again at
the storage boundary. ``EvaluationContext`` contains ``trainset``, ``valset``,
``selections``, ``occurrences`` and ``budget``. Budget is None during estimation,
then the active reservation during scoring. Custom scorers must route each metric
invocation through it and declare a conservative positive bound first.
