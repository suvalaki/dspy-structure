Typed discovery and hierarchical composition
============================================

Automatic discovery is the high-level API
-----------------------------------------

``StructuralOptimizer(auto_discover=True)`` is the default. Before evaluation,
the optimizer establishes nominal contracts for ordinary DSPy modules and
turns contracts with registered implementations into structural choices.
Unregistered, established contracts remain fixed. Registration stays explicit:
the optimizer discovers choice locations, not implementations in a codebase.

Native ``dspy.Predict(MySignature)`` retains the exact ``MySignature`` class.
String signatures create a different class; equal names or schemas do not
establish nominal compatibility. A registered candidate's external contract is
the contract asserted by its registration. Its root is already selected and is
not immediately selected again. Its eligible children are analyzed recursively.

Register typed classes with a decorator
---------------------------------------

Use ``@register`` on a concrete ``TypedModule[Signature]`` implementation.
The decorator reads its exact generic contract and, without constructor bindings,
stores the **same class** as a zero-argument factory. It does not construct an instance, call forward, wrap
execution, or enroll undecorated subclasses.

Without an explicit target registry, registration goes to the process-local
package registry returned by ``get_default_registry()``. ``StructuralOptimizer``
uses that registry when its ``registry`` argument is omitted or ``None``:

.. doctest::

   >>> from dspy_structure import TypedModule, get_default_registry, register

   >>> class DecoratorContract(dspy.Signature):
   ...     x: int = dspy.InputField()
   ...     y: int = dspy.OutputField()

   >>> constructions = []

   >>> @register(id="docs.increment", description="Add one.", metadata={"owner": "example"})
   ... class Increment(TypedModule[DecoratorContract]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         constructions.append("increment")
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + 1)

   >>> @register
   ... class Alternate(TypedModule[DecoratorContract]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + 2)

   >>> package_registry = get_default_registry()

   >>> package_registry.get("docs.increment").factory is Increment
   True

   >>> package_registry.find(DecoratorContract)[1].id.endswith(".Alternate")
   True

   >>> constructions
   []

   >>> default_optimizer = StructuralOptimizer(
   ...     metric=metric,
   ...     sampler=optuna.samplers.RandomSampler(seed=3),
   ...     max_full_evals=2,
   ... )

   >>> default_optimizer.registry is package_registry
   True

   >>> data = [dspy.Example(x=1, y=2).with_inputs("x")]

   >>> compiled = default_optimizer.compile(dspy.Predict(DecoratorContract), trainset=data)

   >>> compiled(x=3).y in {4, 5}
   True

Decoration is explicit opt-in through ordinary Python imports and class
definitions. The package does not scan files or register every subclass. Import
the application modules containing your decorated implementations before
compilation. A normal cached import does not execute their decorators again.

Bare ``@register`` derives ``class.__module__ + "." + class.__qualname__``.
Prefer an explicit stable ``id`` for saved/replayed studies: ``__main__`` versus
normal import paths, renames and local ``<locals>`` class names can change IDs or
make repeated definitions collide. IDs are unique across the target registry.
Reapplying a decorator or reloading a module with the same ID raises an error;
entries are never silently replaced.

Isolated registries and configured factories
--------------------------------------------

Pass ``registry=local`` to a decorator and optimizer for isolation. An explicit
registry is used alone and is never merged with the package registry:

.. doctest::

   >>> local = ComponentRegistry()

   >>> @register(registry=local, id="docs.local")
   ... class LocalIncrement(TypedModule[DecoratorContract]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + 10)

   >>> [spec.id for spec in local.components]
   ['docs.local']

   >>> any(spec.id == "docs.local" for spec in package_registry.components)
   False

   >>> isolated = StructuralOptimizer(registry=local, metric=metric, max_full_evals=1)

   >>> isolated.reconstruct(
   ...     dspy.Predict(DecoratorContract),
   ...     params={"root": "docs.local"},
   ... )(x=3).y
   13

Bind constructor arguments on the decorator
-------------------------------------------

Decorated classes must have a concrete generic contract. Bind required constructor
arguments with ``init_args`` and ``init_kwargs``. The decorator registers a lazy
standard ``functools.partial`` factory and returns the original native class.
It validates inspectable bindings, including native DSPy initializers/allocators,
without constructing the module or executing ``forward``.

Different configurations of the same class can be separate alternatives. Use
distinct explicit IDs and useful descriptions; the configuration itself is fixed
rather than optimized:

.. doctest::

   >>> @register(
   ...     registry=local,
   ...     id="docs.configured.seven",
   ...     init_kwargs={"delta": 7},
   ... )
   ... @register(
   ...     registry=local,
   ...     id="docs.configured",
   ...     init_kwargs={"delta": 3},
   ... )
   ... class Configured(TypedModule[DecoratorContract]):
   ...     def __init__(self, delta):
   ...         super().__init__()
   ...         self.delta = delta
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + self.delta)

   >>> isolated.reconstruct(
   ...     dspy.Predict(DecoratorContract),
   ...     params={"root": "docs.configured"},
   ... )(x=3).y
   6

   >>> isolated.reconstruct(
   ...     dspy.Predict(DecoratorContract),
   ...     params={"root": "docs.configured.seven"},
   ... )(x=3).y
   10

Ordinary construction still uses the class's actual constructor. Registration
does not install defaults or wrap ``__init__``:

.. doctest::

   >>> Configured(5)(x=2).y
   7

Use positional arguments for positional-only parameters, and keyword arguments
for named/keyword-only parameters. Constructor parameter names such as ``id`` or
``registry`` belong inside ``init_kwargs`` and do not conflict with decorator
options:

.. doctest::

   >>> @register(
   ...     registry=local,
   ...     id="docs.scaled",
   ...     init_args=(3,),
   ...     init_kwargs={"scale": 2},
   ... )
   ... class Scaled(TypedModule[DecoratorContract]):
   ...     def __init__(self, delta, /, *, scale):
   ...         super().__init__()
   ...         self.delta = delta
   ...         self.scale = scale
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x * self.scale + self.delta)

   >>> isolated.reconstruct(
   ...     dspy.Predict(DecoratorContract),
   ...     params={"root": "docs.scaled"},
   ... )(x=3).y
   9

Omitting ``registry`` targets the package registry just as with ordinary
``@register``. Required arguments may remain unbound until an occurrence supplies
them through ``configure`` below. Unknown or duplicate arguments fail at
registration when the constructor is inspectable. Missing arguments fail before
sampling an active occurrence; registered classes are never called to discover
their constructor requirements. Native optional ``callbacks=None`` continues to
work. Exceptions raised inside a valid constructor propagate when it is selected.

The outer argument containers are captured shallowly: positional arguments become
a tuple and keyword arguments a copied dictionary. Their values retain normal
Python reference semantics. Models, service clients and nested mutable values
are not deep-copied by decoration; keep their configuration stable throughout
optimization and replay. Native module copying still requires supported state.
Use an explicit factory when each instance needs a fresh mutable dependency.
``register_module`` remains available for copied, preconfigured native prototypes.

This is fixed construction configuration, not dependency injection. Replacements
do not inherit arguments from the old child or its parent. Import matching
registrations before replay; changes to bound values require compatible code and
``study_identity`` just as changes to an explicit factory do. Configuration is not
automatically hashed or added to semantic decision context. Source disclosure is
still opt-in and may naturally include literals written in decorator source.

Different settings at ordinary module occurrences
-------------------------------------------------

Use ``configure`` on an ordinary native module instance. The function returns
that same object with local constructor metadata; it does not wrap execution or
introduce a placeholder. This example uses the exact same signature and candidate
IDs at both locations, with different constructor values:

.. doctest::

   >>> from dspy_structure import configure, resolve_program
   >>> occurrence_registry = ComponentRegistry()

   >>> @register(id="offset", registry=occurrence_registry)
   ... class OccurrenceOffset(TypedModule[DecoratorContract]):
   ...     def __init__(self, *, delta):
   ...         super().__init__()
   ...         self.delta = delta
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + self.delta)

   >>> class PairResult(dspy.Signature):
   ...     x: int = dspy.InputField()
   ...     left: int = dspy.OutputField()
   ...     right: int = dspy.OutputField()

   >>> class OccurrencePair(TypedModule[PairResult]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.left = configure(
   ...             dspy.Predict(DecoratorContract),
   ...             init_kwargs={"delta": 3},
   ...         )
   ...         self.right = configure(
   ...             dspy.Predict(DecoratorContract),
   ...             init_kwargs={"delta": 7},
   ...         )
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(
   ...             left=self.left(x=x).y,
   ...             right=self.right(x=x).y,
   ...         )

   >>> original = OccurrencePair()
   >>> resolved = resolve_program(
   ...     original,
   ...     registry=occurrence_registry,
   ...     params={"root.a:left": "offset", "root.a:right": "offset"},
   ... )

   >>> resolved(x=2).toDict()
   {'left': 5, 'right': 9}

   >>> resolved.left is resolved.right
   False

   >>> isinstance(original.left, dspy.Predict)
   True

``StructuralOptimizer.compile`` uses the same automatic discovery and binding.
It can choose different implementation IDs at the two locations while retaining
the local settings. All eligible configurable classes must accept the supplied
arguments; a matching forward signature does not imply compatible constructors.
Incompatible bindings fail explicitly before that occurrence's sampling or
construction. A source module with an established contract but no registered
alternatives retains its implementation as usual.

Local keyword arguments override decorator-bound defaults by name. Omitted
``init_args=None`` retains the registered positional arguments; supplying a
sequence replaces them completely, and ``init_args=()`` clears them. Positional
arguments are not silently converted into keyword arguments: normal Python
duplicate/positional-only binding rules apply. Settings are local to this module,
not inherited by its children. Each nested child can carry its own configuration,
including children introduced by selected implementations.

Configurations work with registered module classes and standard partials of
module classes. An opaque zero-argument factory or copied prototype still works
without local overrides. Applying local constructor overrides to one fails rather
than running it to guess its implementation. Use class-based registrations when
occurrence-specific construction is needed.

``configure`` snapshots the outer containers shallowly. The metadata then belongs
to the native program and follows normal copying/isolation and trusted saving.
Repeated annotation of one instance replaces its prior annotation. Two references
to the same module remain aliases of one configured instance; use distinct module
instances for independent configurations. Explicit shared selection keys still
tie implementation IDs while allowing distinct instances and local settings.
``fixed`` continues to take precedence over replacement at a fixed occurrence.

Selected native roots retain the occurrence metadata for subsequent optimization;
it is excluded from structural child discovery and semantic context. Schema 5
stores configuration digests for the active source frontier, without raw values.
Builtin values/containers are fingerprinted; opaque resources, dynamically created
branch settings and implementation code still require caller-managed stability
and ``study_identity`` revisions. Digests compare builtin values; noncyclic shared
references inside configuration payloads are compared by value. Keep that sharing
and dependency behavior stable as part of the caller's revision. Older study
identities reject explicitly.

Run ``uv run python -m examples.occurrence_config`` for two required-argument
implementations, two ordinary native predictors, independent limits, actual
optimization and exact replay. It enqueues one reference architecture and needs
no task or decision LM.

Imports, snapshots and explicit resets
--------------------------------------

Scoped setup with ``with`` blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``constructor_defaults`` supplies defaults to explicit ``configure(module)``
calls inside the block. It does not intercept DSPy constructors, change existing
modules or affect ``@register``. Nested scopes merge keywords and restore previous
settings on exit, including exceptions. Explicit ``configure`` keywords win;
supplied positional sequences replace scoped positional defaults.

.. doctest::

   >>> from dspy_structure import constructor_defaults, registry_scope

   >>> with constructor_defaults(init_kwargs={"delta": 3}):
   ...     scoped_left = configure(dspy.Predict(DecoratorContract))
   ...     with constructor_defaults(init_kwargs={"delta": 7}):
   ...         scoped_right = configure(dspy.Predict(DecoratorContract))

   >>> resolve_program(
   ...     scoped_left,
   ...     registry=occurrence_registry,
   ...     params={"root": "offset"},
   ... )(x=2).y
   5

   >>> resolve_program(
   ...     scoped_right,
   ...     registry=occurrence_registry,
   ...     params={"root": "offset"},
   ... )(x=2).y
   9

Settings are captured on each configured object. Optimization and replay can
happen after the block exits; inference needs no active scope.

``registry_scope`` changes the context-local default target for ``@register``,
``get_default_registry`` and optimizers created inside the block. Omit its argument
to create a fresh isolated registry, or supply an existing ComponentRegistry.
Explicit registry arguments always take precedence.

.. doctest::

   >>> package_default = get_default_registry()

   >>> with registry_scope() as scoped_registry:
   ...     @register(id="scoped.increment", init_kwargs={"delta": 1})
   ...     class ScopedIncrement(Configured):
   ...         pass
   ...     scoped_optimizer = StructuralOptimizer(metric=metric, max_full_evals=1)
   ...     target_was_scoped = get_default_registry() is scoped_registry

   >>> target_was_scoped and scoped_optimizer.registry is scoped_registry
   True

   >>> get_default_registry() is package_default
   True

   >>> scoped_optimizer.reconstruct(
   ...     dspy.Predict(DecoratorContract),
   ...     params={"root": "scoped.increment"},
   ... )(x=2).y
   3

Exiting restores the previous default target. It does not clear the registry or
roll back entries, and it does not change an optimizer's already captured registry
or frozen portfolio. A configured decorator chooses its default registry when it
is applied to a class. Importing an already cached module does not rerun its
decorators or populate a fresh registry scope. Context variables isolate concurrent tasks and independent
contexts; they do not mutate the process-global registry. Ordinary Python task
context inheritance applies. These setup scopes do not expose compiler-owned
sampler session operations.

An optimizer snapshots its registry when first binding its study. Imports and
registrations completed before that snapshot are included, even after the
optimizer was constructed. Later registrations or ``clear()`` do not alter that
optimizer's portfolio, replay or returned programs. Create a new optimizer to
use the current registry. A new optimizer resuming an existing study must still
provide a compatible portfolio and source policies.

``clear()`` explicitly resets registrations between independent runs and tests:

.. doctest::

   >>> frozen = package_registry.snapshot()

   >>> package_registry.clear()

   >>> package_registry.components
   ()

   >>> len(frozen.find(DecoratorContract))
   2

   >>> compiled(x=3).y in {4, 5}
   True

Clearing does not unload modules or replay cached decorators. Populate again by
explicitly registering existing classes, re-executing definitions after reset,
or starting a fresh process and importing their application modules. Avoid
resets while coordinating active application runs.

Before fresh-process trial replay, import the same implementations with the same
IDs and nominal contracts. The registry is not a persistence format: native
study history stores selections, while application code supplies compatible
factories. Whole-program native DSPy save/load preserves the actual winner
independently of registry contents.

Contracts and replacement policies are separate. Use ``fixed(module)`` to retain
a particular module while optimizing its children, or ``fixed(module,
descend=False)`` for an atomic subtree. This supports internal predictors of the
same contract without forcing recursive replacement. Pure ``resolve_program``
can replay selections without a scorer or study. See :doc:`api_layers` for
executable recipes; normal ``TypedModule``/decorator usage needs no extra policy.

Run the complete decorated nested example in a fresh process:

.. code-block:: console

   uv run python -m examples.decorated --budget 8 --seed 7

It uses decorated subclasses of existing typed implementations and compiles
without passing a registry. Importing the old ``examples.typed_nested`` module
still performs no package-registry enrollment. The new application replays two
branches and enqueues one complete reference architecture, using deterministic
task modules and no LM. It is not imported by documentation tests in-process.

Declare composites with TypedModule
-----------------------------------

Use ``TypedModule[YourSignature]`` as the normal interface for application
composites. It is a thin subclass of native ``dspy.Module`` with a generic
nominal contract. Write an ordinary forward method; generic typing changes
neither execution nor prediction values and does not add runtime routing.
Contract discovery reads the class's generic binding without calling forward
or synthesizing a ``signature`` attribute.

The isolated ``examples.typed_nested`` application below retains an explicit
registry for inspecting its portfolios; ``examples.decorated`` uses the same
topology with decorators and package defaults. The typed application has an unregistered outer
``PipelineSignature``. Its ``ExtractionSignature`` child has registered
alternatives ``Impl1`` and ``Impl2``. Both are ordinary typed composites:

.. literalinclude:: ../../examples/typed_nested.py
   :language: python
   :pyobject: Pipeline

.. literalinclude:: ../../examples/typed_nested.py
   :language: python
   :pyobject: Impl1

.. literalinclude:: ../../examples/typed_nested.py
   :language: python
   :pyobject: Impl2

``Impl1`` introduces an ordinary native normalizer predictor. ``Impl2``
introduces a typed token-selector choice, whose selected implementation in turn
contains a native normalizer choice. All those lower-level contracts have
registered portfolios. Discovery therefore continues at every active nested
level in supported native module attributes, lists, dictionaries and ordinary
tuples; typing is not limited to the outermost module. Only the chosen
registered branch is instantiated. Arbitrary custom holder objects are not
traversed for replacement; an eligible choice hidden there fails clearly.

.. doctest::

   >>> from examples.typed_nested import (
   ...     Pipeline,
   ...     make_registry as make_typed_registry,
   ...     replay_parameters,
   ... )

   >>> typed_optimizer = StructuralOptimizer(
   ...     registry=make_typed_registry(),
   ...     metric=lambda example, prediction: float(example.result == prediction.result),
   ...     max_full_evals=1,
   ... )

   >>> first_params, second_params = replay_parameters()

   >>> for name, candidate_id in first_params.items():
   ...     print(name, "=", candidate_id)
   root.a:extractor = impl1
   root.a:extractor::impl1.a:normalizer = lower

   >>> for name, candidate_id in second_params.items():
   ...     print(name, "=", candidate_id)
   root.a:extractor = impl2
   root.a:extractor::impl2.a:selector = last
   root.a:extractor::impl2.a:selector::last.a:normalizer = lower

   >>> first = typed_optimizer.reconstruct(Pipeline(), params=first_params)

   >>> second = typed_optimizer.reconstruct(Pipeline(), params=second_params)

   >>> first(text="ALPHA beta").result, second(text="ALPHA beta").result
   ('alpha', 'beta')

The pipeline's own established contract has no registered portfolio, so the
pipeline remains fixed and the first parameter is ``root.a:extractor``. If its
outer contract also had registered alternatives, the outer module would be a
choice too. ``ExtractionSignature`` and the lower-level ``TokenSignature`` have
the same field schema in this example but remain different nominal classes.
Their portfolios are not interchangeable.

Run the complete bounded offline application, including native optimization:

.. code-block:: console

   uv run python -m examples.typed_nested --budget 8 --seed 7

It prints both replayed branch architectures and actual trial history. All task
modules return deterministic native ``dspy.Prediction`` values; no LM is needed.
One complete reference architecture is explicitly enqueued. This demonstrates
the API and budget accounting rather than search superiority.

Inheritance, generic binding and callbacks
------------------------------------------

A concrete subclass keeps its inherited nominal contract. Generic intermediate
classes are also supported, including rebinding through another type variable;
bind the runtime class to one actual DSPy signature before discovery:

.. doctest::

   >>> from typing import Generic, TypeVar
   >>> from dspy_structure import TypedModule

   >>> S = TypeVar("S", bound=dspy.Signature)

   >>> class GenericStage(TypedModule[S], Generic[S]):
   ...     pass

   >>> class ConcreteStage(GenericStage[Transform]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x)

   >>> class InheritedStage(ConcreteStage):
   ...     pass

   >>> generic_optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> generic_optimizer.reconstruct(
   ...     InheritedStage(),
   ...     params={"root": "double"},
   ... )(x=4).y
   8

   >>> hasattr(ConcreteStage(), "signature")
   False

   >>> try:
   ...     generic_optimizer.reconstruct(GenericStage(), params={})
   ... except TypeError as error:
   ...     print("unresolved" in str(error))
   True

A missing or unbound type variable, a non-signature type argument, or conflicting
nominal contracts inherited through multiple bases raises ``TypeError``. A
type-variable bound is not a concrete selection. A diamond carrying the same
signature class is allowed; two same-schema but distinct signature classes
conflict. Instantiate a concrete subclass such as ``ConcreteStage()`` rather
than ``TypedModule[Transform]()``: instance ``__orig_class__`` metadata is not
used to recover a missing class declaration.

``TypedModule`` retains DSPy's inherited constructor, including
``callbacks=None``. These are native module callbacks, not Optuna study
callbacks. Subclasses with their own initializer should forward that option to
``super().__init__(callbacks=callbacks)`` when they expose it:

.. doctest::

   >>> from dspy.utils.callback import BaseCallback

   >>> callback = BaseCallback()

   >>> module = ConcreteStage(callbacks=[callback])

   >>> module.callbacks == [callback]
   True

The type argument asserts behavioral compatibility; it does not verify arbitrary
implementation semantics. A selected factory returning a typed module with a
different generic contract fails with ``TypeError`` before evaluation. A generic
contract contradicting an explicit ``signature``, occurrence annotation or
forward-return contract also fails rather than being overwritten. Legacy
metadata remains available for existing application modules, as described next.

Deployment stays native DSPy. The compiled result has ordinary execution,
copying, callbacks, compile flags and save/load behavior. If deployed classes
inherit ``TypedModule``, install ``dspy_structure`` alongside DSPy and your
application code so that Python can import their base class. No registry,
Optuna study, sampler or decision model is needed for compiled inference.

Canonical contracts and fixed scaffolding
------------------------------------------

Use a concrete ``TypedModule[Signature]`` base for custom composites and native
``dspy.Predict(Signature)`` for predictors. Exact signature class identity
establishes compatibility. ``ModuleChoice(Signature)`` retains its explicit
contract for advanced selection controls. No source recognizer is needed for
these APIs, including in interactive sessions.

An orchestration module that should retain its implementation can be marked
``fixed`` while its typed children remain eligible. An atomic subtree uses
``fixed(..., descend=False)``. See :doc:`api_layers` for executable examples.
The native compiled flag preserves optimization state and does not establish a
missing external contract.

Composite ``signature = ...``, parent/return ``Annotated`` contract declarations
and source-based forwarding inference are deprecated. They are retained only
for migration and emit ``LegacyAPIWarning`` when used. They are not alternative
recommended interfaces. See :doc:`migration` for exact replacements and warning
checks. Native predictor and explicit placeholder signature attributes remain
fully supported.

.. doctest::

   >>> class ProgramOutput(dspy.Signature):
   ...     x: int = dspy.InputField()
   ...     y: int = dspy.OutputField()

   >>> class Program(TypedModule[ProgramOutput]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = dspy.Predict(Transform)
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> optimizer.reconstruct(
   ...     Program(),
   ...     params={"root.a:operation": "double"},
   ... )(x=5).y
   10

A native ``ChainOfThought`` extends its internal predictor signature. Wrap that
implementation in ``TypedModule[YourExternalSignature]`` and mark its internals
atomic when they should not participate in structural search:

.. doctest::

   >>> from dspy_structure import fixed

   >>> class Reasoner(TypedModule[Transform]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.chain = fixed(dspy.ChainOfThought(Transform), descend=False)
   ...
   ...     def forward(self, x):
   ...         return self.chain(x=x)

This is an ordinary typed implementation suitable for explicit registration or
``@register``. Executing its native chain still requires a configured task LM.
Typing asserts behavioral compatibility; validation measures task correctness.

Registered implementations and conditional children
---------------------------------------------------

Registration asserts the chosen implementation's external contract. Therefore
its root may contain arbitrary application implementation code; it does not
need source inference. Active ordinary children declare their contracts through
TypedModule/native predictors, or use explicit fixed boundaries.

.. doctest::

   >>> class Hierarchical(TypedModule[Transform]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.adjust = dspy.Predict(Adjust)
   ...
   ...     def forward(self, x):
   ...         return self.adjust(x=2 * x)

   >>> class FixedOuter(TypedModule[ProgramOutput]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = dspy.Predict(Transform)
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> registry = ComponentRegistry()

   >>> _ = registry.register(Transform, Hierarchical, id="hierarchical")

   >>> _ = registry.register(Adjust, lambda: Offset(1), id="plus_one")

   >>> hierarchical_optimizer = StructuralOptimizer(
   ...     registry=registry,
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> params = {
   ...     "root.a:operation": "hierarchical",
   ...     "root.a:operation::hierarchical.a:adjust": "plus_one",
   ... }

   >>> compiled = hierarchical_optimizer.reconstruct(FixedOuter(), params=params)

   >>> compiled(x=10).y
   21

Only active branches are instantiated. Recursion is bounded to 32 expansion
levels and 256 choice occurrences. Overflow prunes that architecture during
optimization; it is not a low task score.

Explicit choices and manual opt-out
-----------------------------------

``ModuleChoice`` remains a lower-level control for candidate restrictions and
shared selection keys. Set ``auto_discover=False`` to resolve only explicit
placeholders and leave ordinary application code outside contract inference.
This is useful when only explicitly embedded choices should be optimized:

.. doctest::

   >>> class Restricted(dspy.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = ModuleChoice(Transform, candidates=["double"])
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> manual = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     auto_discover=False,
   ...     max_full_evals=1,
   ... )

   >>> manual.reconstruct(
   ...     Restricted(),
   ...     params={"root.a:operation": "double"},
   ... )(x=3).y
   6

An unknown ordinary contract in automatic mode is an error; it is not silently
treated as fixed code. Declare it with TypedModule, mark fixed scaffolding, or opt out and put explicit
placeholders at the intended locations.
Discovery mode and established contracts are part of study compatibility.

``PairProgram`` demonstrates shared selection across distinct placeholders:

.. doctest::

   >>> params = {
   ...     "shared::strategy": "staged",
   ...     "root.a:first::staged.a:adjuster": "zero",
   ...     "root.a:second::staged.a:adjuster": "plus_one",
   ... }

   >>> result = manual.reconstruct(PairProgram(), params=params)

   >>> result(x=10).y
   41

   >>> result.first is result.second
   False

Equal shared keys select the same ID but create separate module instances.
Their nested choices remain independent. Exact object aliases share both
selection and concrete instance. Repeated runtime calls reuse selected modules
and introduce no extra structural parameters.

Containers, copying and identities
----------------------------------

Supported structural locations are instance attributes, nested modules, lists,
dictionaries with string/non-boolean integer keys, and ordinary tuples. Aliases
and safely copied preoptimized state are preserved. Custom containers holding
choices, structural tuple cycles, unsafe copying fallbacks and mutable unordered
members fail clearly. Factories must return fresh, equivalently initialized
modules.

Parameter paths begin with ``root``. Attributes append ``.a:name``;
list/tuple indices use ``.i:0``; dictionary keys use ``.k:s:key`` or ``.k:i:1``.
A chosen implementation appends ``::id`` before its child path. Shared
selections use ``shared::key``. Names and IDs are percent-escaped, including
dots. The first depth-first alias occurrence supplies the canonical identity.
Use compatible native ``best_params`` when replaying real studies. Registered
root contracts are choice points and determine their descendants' branch prefixes.
