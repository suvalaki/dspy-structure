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

Contract declarations come first
--------------------------------

The optimizer uses available explicit metadata before restricted source
inference:

1. A native or conventional module ``signature`` attribute containing a DSPy
   signature class.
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
