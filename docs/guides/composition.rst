Typed discovery and hierarchical composition
============================================

Automatic discovery is the high-level API
-----------------------------------------

``StructuralOptimizer(auto_discover=True)`` is the default. Ordinary native DSPy
modules are scanned for exact nominal signature contracts, and only contracts
with registered implementations become choice points. Unregistered signatures
remain fixed. The application still explicitly populates its registry; this
feature discovers choice locations, not implementations from a codebase.

Native ``dspy.Predict(MySignature)`` retains ``MySignature``. A string such as
``dspy.Predict("x -> y")`` creates a different signature class and does not match
a separately declared, same-schema class. No name/schema guessing is performed.

Class-level typed composite attributes
--------------------------------------

For arbitrary composites, declare the external contract explicitly. Internal
predictors do not uniquely determine a composite's external inputs and outputs.
Use standard Python ``Annotated`` metadata at class scope:

.. doctest::

   >>> from typing import Annotated

   >>> class Program(dspy.Module):
   ...     operation: Annotated[dspy.Module, Transform]
   ...
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = Identity()
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> compiled = optimizer.reconstruct(
   ...     Program(),
   ...     params={"root.a:operation": "double"},
   ... )

   >>> compiled(x=5).y
   10

An annotation written only inside ``__init__`` as ``self.operation: ...`` is not
retained by Python for runtime inspection. Put it on the class, and assign a
native DSPy module to the corresponding instance attribute. Conflicting nominal
contracts or unresolvable forward references fail explicitly.

A composite can instead expose its own conventional ``signature`` attribute:

.. doctest::

   >>> class TypedIdentity(dspy.Module):
   ...     signature = Transform
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x)

   >>> compiled = optimizer.reconstruct(
   ...     TypedIdentity(),
   ...     params={"root": "double"},
   ... )

   >>> compiled(x=5).y
   10

Either declaration asserts behavioral compatibility; the registry does not prove
that arbitrary Python code implements the declared semantics. In the pinned DSPy
version, ``ChainOfThought`` retains an extended internal reasoning signature,
not its original nominal signature. Annotate the containing attribute to make
the entire chain-of-thought module replaceable under the original contract.

.. doctest::

   >>> class ReasoningProgram(dspy.Module):
   ...     operation: Annotated[dspy.Module, Transform]
   ...
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = dspy.ChainOfThought(Transform)
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> compiled = optimizer.reconstruct(
   ...     ReasoningProgram(),
   ...     params={"root.a:operation": "double"},
   ... )

   >>> compiled(x=5).y
   10

Fully ordinary hierarchical modules
-----------------------------------

A chosen implementation may itself call ordinary native predictors. Those child
contracts introduce additional conditional choices:

.. doctest::

   >>> class Hierarchical(dspy.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.adjust = dspy.Predict(Adjust)
   ...
   ...     def forward(self, x):
   ...         return self.adjust(x=2 * x)

   >>> class OrdinaryProgram(dspy.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = dspy.Predict(Transform)
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> registry = ComponentRegistry()

   >>> _ = registry.register(
   ...     Transform,
   ...     Hierarchical,
   ...     id="hierarchical",
   ... )

   >>> _ = registry.register(
   ...     Adjust,
   ...     lambda: Offset(1),
   ...     id="plus_one",
   ... )

   >>> optimizer = StructuralOptimizer(
   ...     registry=registry,
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> params = {
   ...     "root.a:operation": "hierarchical",
   ...     "root.a:operation::hierarchical.a:adjust": "plus_one",
   ... }

   >>> compiled = optimizer.reconstruct(
   ...     OrdinaryProgram(),
   ...     params=params,
   ... )

   >>> compiled(x=10).y
   21

The selected candidate's root contract is already fulfilled; it is not immediately
selected again. Its children are discovered recursively. Only active branches are
instantiated. Recursion is bounded to 32 expansion levels and 256 choice occurrences.
Overflow is a pruned architecture during optimization.

Explicit choices: restrictions and sharing
------------------------------------------

Use ``ModuleChoice`` when a location needs a restricted candidate subset or an
explicit shared selection key:

.. doctest::

   >>> class Restricted(dspy.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.operation = ModuleChoice(
   ...             Transform,
   ...             candidates=["double"],
   ...         )
   ...
   ...     def forward(self, x):
   ...         return self.operation(x=x)

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> optimizer.reconstruct(
   ...     Restricted(),
   ...     params={"root.a:operation": "double"},
   ... )(x=3).y
   6

``PairProgram`` in the runnable example shares ``strategy`` across two separate
placeholders. Selecting ``staged`` creates two separate modules whose inner
adjustments stay independent:

.. doctest::

   >>> params = {
   ...     "shared::strategy": "staged",
   ...     "root.a:first::staged.a:adjuster": "zero",
   ...     "root.a:second::staged.a:adjuster": "plus_one",
   ... }

   >>> result = optimizer.reconstruct(
   ...     PairProgram(),
   ...     params=params,
   ... )

   >>> result(x=10).y
   41

   >>> result.first is result.second
   False

Exact object aliases share both selection and concrete instance. Distinct
objects with the same contract select independently unless an explicit shared
key ties them. Repeated runtime calls reuse the selected module; they do not
create additional structural parameters.

Containers, copying and manual mode
-----------------------------------

The resolver supports instance attributes, nested modules, lists, dictionaries
with string/non-boolean integer keys, and ordinary tuples. It preserves aliases
and safely copied preoptimized state. Custom containers holding choices,
structural tuple cycles, unsafe copying fallbacks and mutable unordered members
fail clearly. Factories must return fresh, equivalently initialized modules.

Set ``auto_discover=False`` for fully manual control: only explicit
``ModuleChoice`` nodes are resolved, including inside registered implementations.
This also prevents automatically replacing an ordinary predictor that you want
to remain fixed. The discovery mode is part of study compatibility metadata.

Canonical parameter names
-------------------------

Paths begin with ``root``. Attributes append ``.a:name``; list/tuple indices use
``.i:0``; dictionary keys use ``.k:s:key`` or ``.k:i:1``. A selected implementation
appends ``::id`` before its child path. Shared selections use ``shared::key``.
Names and IDs are percent-escaped, including dots. The first depth-first alias
occurrence supplies the canonical identity. Use the native ``best_params`` rather
than inventing architecture IDs by hand when replaying real studies.
