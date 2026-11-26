Parameter selection guide
=========================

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
     - Establish ordinary module contracts from metadata, then restricted static forwarding inference. Unknown contracts fail before execution. False resolves only explicit placeholders.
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

Automatic contracts and inference
---------------------------------

Automatic mode uses a concrete ``TypedModule[Signature]`` or native/module ``signature`` first, class-level
``Annotated[dspy.Module, Signature]`` occurrence metadata next, and a
``forward`` return annotation of ``Annotated[dspy.Prediction, Signature]`` next.
Contradictions are errors; these declarations do not enable schema/name matching.
For still-undetermined composites, restricted AST inference accepts an unchanged
direct delegated return, or a delegated-call assignment immediately returned by
name. Inputs must be passed by their original keywords without renaming,
calculation or defaults. A pure unchanged ``**kwargs`` passthrough is supported.

Inference never executes ``forward``, invokes a model, or evaluates examples.
Unknown source, branches, loops, result rewriting, positional call arguments,
dynamic targets, properties, decorators and async methods require an explicit
contract instead. ``StaticInferenceError`` reports an actionable ``path`` and
``reason`` when the contract cannot be established safely. The compiled flag
alone does not declare a composite's external contract.

A newly inferred wrapper is itself eligible when its established signature has
a registered portfolio. Consequently a pure ordinary forwarding wrapper may
have an active ``root`` parameter instead of a child parameter. Registration
asserts a selected candidate's external contract, so its own implementation body
can be arbitrary; its ordinary children are analyzed recursively. For fully
manual control, set ``auto_discover=False`` and use explicit placeholders. See
:doc:`../guides/composition` for executable recipes and exact limits.

TypedModule and native callbacks
--------------------------------

``TypedModule[Signature]`` declares a composite's exact external nominal
contract. Instantiate a concrete subclass, with all inherited type variables
bound to one actual DSPy signature class. Directly instantiating
``TypedModule[Signature]()`` leaves its runtime class unbound for discovery;
instance ``__orig_class__`` is deliberately ignored. Missing, invalid or
conflicting generic bindings raise ``TypeError``. A selected factory's explicit
generic contract must agree with its registered signature.

``callbacks=None`` is the inherited native DSPy initializer option. Supply native
DSPy callback objects to observe normal module events. It neither configures
Optuna study callbacks nor changes structural selection. A subclass that defines
its own initializer must explicitly accept and forward ``callbacks`` if it
wants to expose that option. Forward inputs and other initializer arguments
belong to the application module, not to the generic helper.

Generic declarations, native signatures, class-level occurrence annotations and
forward-return annotations must agree when several identify the same module.
Typing does not synthesize a ``signature`` attribute or prove behavior. Native
inference/save/load remain in use; deployed typed classes need the extension
installed for their base class, while registry/study/sampler objects are not
inference dependencies.

Compile and reconstruct
-----------------------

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
