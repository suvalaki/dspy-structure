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

Declare composites with TypedModule
-----------------------------------

Use ``TypedModule[YourSignature]`` as the normal interface for application
composites. It is a thin subclass of native ``dspy.Module`` with a generic
nominal contract. Write an ordinary forward method; generic typing changes
neither execution nor prediction values and does not add runtime routing.
Contract discovery reads the class's generic binding without calling forward
or synthesizing a ``signature`` attribute.

The runnable ``examples.typed_nested`` application uses an unregistered outer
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

Contract declarations come first
--------------------------------

The optimizer uses available explicit metadata before restricted source
inference:

1. A concrete ``TypedModule[Signature]`` generic declaration, or a native or
   conventional module ``signature`` attribute containing a DSPy signature
   class. If both are present, they must identify the same nominal class.
2. Class-level occurrence metadata such as
   ``operation: Annotated[dspy.Module, Transform]`` on the containing module.
3. A forward return annotation such as
   ``Annotated[dspy.Prediction, Transform]``.
4. Only when a contract is still undetermined, the restricted static forwarding
   matcher described below.

Declarations assert external behavioral compatibility. They do not prove that
arbitrary Python code implements the declared semantics. Conflicting nominal
declarations fail; the optimizer does not silently pick a same-schema class or
invent an adapter. The native ``_compiled`` flag preserves optimization state
but does not supply a missing external composite contract.

For a simple declared composite, expose ``signature`` directly:

.. doctest::

   >>> class TypedIdentity(dspy.Module):
   ...     signature = Transform
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x)

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> compiled = optimizer.reconstruct(
   ...     TypedIdentity(),
   ...     params={"root": "double"},
   ... )

   >>> compiled(x=5).y
   10

A forward return annotation can declare the same external contract without a
``signature`` attribute. This is metadata, so it does not require inferring the
method's implementation:

.. doctest::

   >>> from typing import Annotated

   >>> class ReturnTyped(dspy.Module):
   ...     def forward(self, x) -> Annotated[dspy.Prediction, Transform]:
   ...         return dspy.Prediction(y=x)

   >>> optimizer.reconstruct(
   ...     ReturnTyped(),
   ...     params={"root": "double"},
   ... )(x=3).y
   6

Restricted inference for an ordinary forwarding wrapper
-------------------------------------------------------

A source-backed ordinary wrapper can inherit its child's exact contract when
its forward is provably an unchanged delegation. For example, the
``examples.automatic.Program`` application has this forward body:

.. code-block:: python

   def forward(self, x):
       return self.operation(x=x)

Its existing ``operation`` is ``dspy.Predict(Transform)``. The matcher reads the
Python AST and the existing delegate's nominal metadata. It never calls
``forward``, invokes the delegate, samples a model, or evaluates an example to
infer a contract.

.. doctest::

   >>> from examples.automatic import Program as ForwardingProgram

   >>> student = ForwardingProgram()

   >>> compiled = optimizer.reconstruct(
   ...     student,
   ...     params={"root": "double"},
   ... )

   >>> isinstance(compiled, Double)
   True

   >>> isinstance(student.operation, dspy.Predict)
   True

The newly established wrapper contract is ``Transform``. Because that contract
has a registered portfolio, the **wrapper root** is the choice point: its
parameter is ``root``, not ``root.a:operation``. The original wrapper is not
implicitly added to the portfolio. Register it explicitly if it should remain
an eligible implementation. If a parent is replaced, only the selected parent
implementation's child choices become active.

Supported undecorated synchronous forwards contain an optional docstring and
one of these two forms:

.. code-block:: python

   def forward(self, x):
       return self.operation(x=x)

   def forward(self, x):
       result = self.operation(x=x)
       return result

Every named input must match the delegate's signature and be passed unchanged
under its existing keyword. No positional delegated arguments, argument
renaming, calculated arguments, defaults, extra statements, branches, loops,
output rewriting, dynamic call targets, properties, decorators or async
methods are inferred. A pure unchanged ``**kwargs`` passthrough is supported;
mixing it with additional named arguments or rebuilding the mapping is not.
The delegate must be an existing native module on a static path rooted at
``self``. Existing instance attributes and constant string/integer indices into
plain lists, dictionaries or tuples may identify it; computed indices and custom
attribute lookup are not supported.

Inspectable source must be available. Interactive or dynamically generated
methods may have no recoverable source. Unknown source, unsupported syntax or
contradictory inference evidence raises ``StaticInferenceError`` with an
actionable module path before program execution. This is deliberately a small
forwarding recognizer, not general Python shape inference. Declare a contract
when a composite does real work.

Class-level occurrence annotations and fixed outer contracts
------------------------------------------------------------

An attribute annotation declares the child's external contract. Put it on the
class and initialize a native DSPy module on the instance. Python does not retain
``self.operation: ...`` annotations written only inside ``__init__`` for this
runtime inspection.

In this example the outer contract is a distinct, unregistered nominal class.
The outer program remains fixed, while its ``Transform`` child is eligible:

.. doctest::

   >>> class ProgramOutput(dspy.Signature):
   ...     x: int = dspy.InputField()
   ...     y: int = dspy.OutputField()

   >>> class Program(dspy.Module):
   ...     signature = ProgramOutput
   ...     operation: Annotated[dspy.Module, Transform]
   ...
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = Identity()
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> compiled = optimizer.reconstruct(
   ...     Program(),
   ...     params={"root.a:operation": "double"},
   ... )

   >>> compiled(x=5).y
   10

This also works for a composite such as ``ChainOfThought`` when its external
contract is explicitly asserted. The pinned DSPy version retains an extended
internal reasoning signature, not the original nominal signature. That internal
signature does not restore the chain's external contract automatically:

.. doctest::

   >>> class ReasoningProgram(dspy.Module):
   ...     signature = ProgramOutput
   ...     operation: Annotated[dspy.Module, Transform]
   ...
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = dspy.ChainOfThought(Transform)
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> optimizer.reconstruct(
   ...     ReasoningProgram(),
   ...     params={"root.a:operation": "double"},
   ... )(x=5).y
   10

Registered implementations and conditional children
---------------------------------------------------

Registration asserts the chosen implementation's external contract. Therefore
its root may contain arbitrary application implementation code; it does not
need to pass the forwarding recognizer. Undeclared ordinary children still
need their own explicit metadata or supported static forwarding evidence.

.. doctest::

   >>> class Hierarchical(dspy.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.adjust = dspy.Predict(Adjust)
   ...
   ...     def forward(self, x):
   ...         return self.adjust(x=2 * x)

   >>> class FixedOuter(dspy.Module):
   ...     signature = ProgramOutput
   ...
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
This is useful when a composite's behavior is intentionally outside the
restricted forwarding subset:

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
treated as fixed code. Either declare that contract, use a supported forwarding
wrapper, or opt out and put explicit placeholders at the intended locations.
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
Use compatible native ``best_params`` when replaying real studies; inference
can make an ordinary wrapper itself a choice and thereby change its active
parameter paths.
