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
     - ``None``
     - Use the package registry populated by explicit decorators/registrations. An explicit ComponentRegistry stays isolated and is never merged. Frozen when the optimizer first binds its study.
   * - ``metric`` / ``scoring``
     - Exactly one required
     - Whole-program native metric or custom strategy with a positive declared call bound.
   * - ``auto_discover``
     - ``True``
     - Discover choices from native predictors and TypedModule contracts. Unknown active contracts fail before execution; deprecated compatibility routes warn. False resolves only explicit placeholders.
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

Canonical contracts and compatibility
-------------------------------------

Native ``dspy.Predict(Signature)`` and explicit ``ModuleChoice(Signature)`` retain
upstream/placeholder signature metadata. Custom composites use
``TypedModule[Signature]``. Matching uses exact nominal class identity, never
schema/name equality. Registration asserts a selected candidate's external
contract; its body can be arbitrary. Active children use typed/native contracts
or explicit fixed boundaries.

Old composite signature attributes, parent/return Annotated contracts and source
forwarding inference are deprecated and emit ``LegacyAPIWarning``. They remain
only for migration; see :doc:`../guides/migration`. Unknown active contracts raise
``ContractError`` with ``path`` and ``reason``. For manual choice placement,
``auto_discover=False`` and ``ModuleChoice`` remain fully supported.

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

Generic declarations and native contracts must agree. Deprecated declarations
are still checked for contradictions during migration.
Typing does not synthesize a ``signature`` attribute or prove behavior. Native
inference/save/load remain in use; deployed typed classes need the extension
installed for their base class, while registry/study/sampler objects are not
inference dependencies.

Compile and reconstruct
-----------------------

``compile(student, *, trainset=None, valset=None, n_trials=None, timeout=None)`` takes
a native DSPy module. Supply nonempty validation data, or training data to reuse
for selection. Omitted training data defaults to the validation sequence in the
scoring context. Explicit validation data must be nonempty.
``n_trials`` is a positive native attempt cap. If omitted, the metric-call limit
also caps attempts. A program without active choices gets one trial.
``timeout`` must be positive and finite and is checked at trial boundaries.

``reconstruct(student, *, trial_number=None, params=None)`` requires exactly one
source. Trial numbers must identify a completed trial. Params must contain exactly
the active selections. Reconstruction samples nothing and evaluates nothing.
Use unchanged contracts, factories, initial states and discovery mode.

Registry and explicit placeholders
----------------------------------

``@register`` and ``@register(id='stable', description='', metadata=None,
registry=None, init_args=(), init_kwargs=None)`` enroll a concrete ``TypedModule[Signature]`` class. The optional
``module_class`` argument is the class supplied by bare decoration; when None,
the function returns a configured decorator. Both forms return the same class
object and never instantiate it. ``id=None`` derives ``module + '.' + qualname``;
explicit nonempty stable IDs are recommended across imports, renames and replay.
``description`` and copied/frozen ``metadata`` follow normal registry semantics.
``registry=None`` targets the process-local package registry; an explicit registry
is used alone. ``init_args`` accepts a non-string sequence of positional arguments;
``init_kwargs`` accepts a mapping with string keys, or None. Outer containers are
captured shallowly; values remain references. Constructor bindings may remain
incomplete until an occurrence supplies the required values. Partial binding is checked without calling the class,
including inspectable native ``__new__`` and ``__init__`` signatures. Configured
registrations use standard partial factories; unconfigured ones retain the class
as their factory. Neither form changes manual class construction. Invalid
classes/contracts/registries/argument containers/constructor bindings raise
``TypeError``; duplicate or invalid IDs raise ``ValueError``, including on reload.

Constructor settings are fixed per registration. Stack configured decorators with
distinct IDs for multiple alternatives of one class. No dependency injection,
parent-argument transfer or configuration search occurs. ``configure`` below can
override defaults locally without creating new registration IDs. Keep values stable for a study and replay; use explicit factories for
per-instance dependency creation. See :doc:`../guides/composition` for executable
configured, positional-only and multiple-variant examples.

``get_default_registry()`` returns the active ``registry_scope`` target, or the
same process-local mutable ``ComponentRegistry`` outside scopes. Only explicit registration and executed decorators add
classes; ordinary subclassing does not. ``clear()`` removes current entries for
an explicit lifecycle reset, preserving existing snapshots and optimizer-bound
portfolios. Create a new optimizer to use the changed registry; a new optimizer
resuming an existing study validates compatibility. Schema 5 includes fixed/atomic
policies and active occurrence configuration digests, and rejects older identities explicitly. Import matching
application implementations before fresh-process replay.

``ComponentRegistry.register(signature, factory, *, id, description='', metadata=None)`` requires
an actual DSPy signature class, a zero-argument callable and a globally unique,
nonempty ID. Registration does not call the factory. ``register_module`` takes a
native module prototype in place of factory and preserves its copied state.
``description`` is optional semantic context; ``metadata`` is copied/frozen
application data. Factories and external resources cannot be frozen automatically.

``configure(module, *, init_args=None, init_kwargs=None)`` returns the same ordinary
native module with local constructor settings. Keyword values override registered
defaults; None positional arguments retain defaults, whereas a supplied sequence
replaces them (including an empty sequence to clear them). Settings apply to this
occurrence alone. All eligible constructors bind fully before that occurrence is
sampled. Configurable implementations are module classes or standard partials of
module classes; opaque factories/prototypes reject local overrides. Config payloads
are excluded from structural discovery and semantic context but remain native
copyable state. Builtin configuration changes participate in schema-5 compatibility
digests; opaque resources and factory-created settings still require consistent
caller revisions. See :doc:`../guides/composition` for executable examples.

``constructor_defaults(*, init_args=None, init_kwargs=None)`` is a context manager
supplying defaults only to explicit ``configure`` calls. Nested keywords merge;
explicit configure values override scope defaults. None positional arguments
inherit, while supplied sequences replace. Modules capture their metadata before
scope exit, so later compilation/replay is independent of ambient settings.

``registry_scope(registry=None)`` is a context manager yielding a fresh isolated
registry by default, or a supplied ComponentRegistry. Omitted registry arguments
on decorators/optimizers use that context-local target; explicit ones override it.
An optimizer captures the registry on construction. Exiting restores prior defaults
without clearing registrations or changing existing optimizers. Both context
managers use context variables, nest safely, and restore defaults on exceptions.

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

Cookbook application settings and reports
-----------------------------------------

The cookbook libraries have a separate application interface. Recipe-owned
Pydantic settings and native ``CliApp`` entry points configure data sizes,
independent task/decision endpoints, explicit environment/dotenv sources,
artifacts and logging. ``ExperimentDriver`` supplies visible lifecycle phases,
ordinary observational callbacks and typed JSON reports around the same core
optimizer. These settings do not change registry contracts or enlarge the
structural search space. See :doc:`../cookbook/configuration` for defaults,
precedence, a complete library example and the report schema.
