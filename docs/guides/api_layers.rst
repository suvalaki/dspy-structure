High-level programs and explicit controls
=========================================

The normal workflow is deliberately small: write native signatures, subclass
``TypedModule[Signature]`` for composites, decorate implementation classes with
``@register``, and call ``StructuralOptimizer.compile``. The result executes and
saves as an ordinary native DSPy module. Native Optuna owns sampling and history.

.. list-table:: API responsibilities
   :header-rows: 1
   :widths: 24 42 34

   * - Surface
     - Interfaces
     - Purpose
   * - Common program API
     - ``TypedModule``, ``register``, ``configure``, ``StructuralOptimizer.compile``
     - Declare compatibility, enroll alternatives and optimize a whole program.
   * - Explicit composition
     - ``ComponentRegistry``, ``ModuleChoice``, ``fixed``, ``resolve_program``
     - Isolate portfolios, restrict/share choices, protect implementations and replay selections.
   * - Extensions
     - Scoring strategies, decision samplers and context middleware
     - Customize measurements and decision evidence through documented contracts.
   * - Private implementation
     - Contract adapters, graph/state inspection and compilation sessions
     - Preserve aliases, copy isolation and consistent active decisions.

The first two surfaces share the same resolver. There is no separate high-level
execution engine. Native signatures and ``TypedModule`` are the primary contract
interfaces. Legacy attributes, Annotated metadata and restricted source inference
are deprecated compatibility adapters, documented only in :doc:`migration`.
See :doc:`composition` for canonical composition.

Canonical contract analysis reads native and generic metadata without invoking
application annotation expressions, properties or forward methods. Deprecated
source inference is loaded only when needed by compatibility code. Compilation separately
uses native DSPy copying and application factories. Their ordinary Python copy
and construction protocols remain trusted application code. The existing student
must have safely copyable state, including its original children; pruning a
discarded subtree's inference does not replace DSPy's native whole-program copy
with a custom copier.

Keep an implementation while optimizing its children
----------------------------------------------------

A signature states what a module implements. ``fixed`` additionally states that
this particular module should retain its implementation. By default, its eligible
children can still be optimized. The function returns the same object and adds
compile-time metadata; it does not wrap inference.

.. doctest::

   >>> from dspy_structure import fixed, resolve_program

   >>> class Pair(dspy.Module):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.left = dspy.Predict(Transform)
   ...         self.right = dspy.Predict(Transform)
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=self.left(x=x).y + self.right(x=x).y)

   >>> source = Pair()

   >>> fixed(source) is source
   True

   >>> pair = resolve_program(
   ...     source,
   ...     registry=make_registry(),
   ...     params={
   ...         "root.a:left": "double",
   ...         "root.a:right": "identity",
   ...     },
   ... )

   >>> pair(x=3).y
   9

The explicitly fixed outer scaffold does not need an inferred replacement
contract. Its children still require established contracts. Unmarked ambiguous
active modules continue to fail closed. A replacement boundary does not require
proof of discarded implementation interiors; newly selected branches are checked
as they become active.

Protect a predictor inside an implementation
--------------------------------------------

An implementation of a contract often calls a native predictor of that same
contract. Mark that internal predictor fixed to keep it from becoming another
structural choice for the enclosing portfolio:

.. doctest::

   >>> from dspy_structure import ComponentRegistry, TypedModule, register
   >>> from dspy.utils.dummies import DummyLM

   >>> local = ComponentRegistry()

   >>> @register(id="direct", registry=local)
   ... class Direct(TypedModule[Transform]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.predict = fixed(dspy.Predict(Transform))
   ...
   ...     def forward(self, x):
   ...         return self.predict(x=x)

   >>> direct = resolve_program(
   ...     Direct(),
   ...     registry=local,
   ...     params={"root": "direct"},
   ... )

   >>> with dspy.context(lm=DummyLM([{"y": 8}])):
   ...     answer = direct(x=4).y

   >>> answer
   8

This uses DSPy's offline DummyLM only to demonstrate native predictor execution.
Production predictors use their usual configured task LM. The structural resolver
does not call that LM. Intentional recursive decomposition remains supported;
fixed boundaries are explicit rather than a blanket ban on repeated signatures.

Keep an entire subtree atomic
-----------------------------

``fixed(module, descend=False)`` preserves that module and all its nested native
implementations. Use it when the subtree is already compiled or should remain an
indivisible implementation. Active unresolved ``ModuleChoice`` placeholders are
errors; fixing an unresolved placeholder cannot make it executable.

.. doctest::

   >>> atomic = fixed(Direct(), descend=False)

   >>> rebuilt = resolve_program(atomic, registry=local, params={})

   >>> isinstance(rebuilt.predict, dspy.Predict)
   True

   >>> with dspy.context(lm=DummyLM([{"y": 6}])):
   ...     answer = rebuilt(x=3).y

   >>> answer
   6

Boundaries survive native copying and saving as ordinary module metadata. They
add no registry or optimizer dependency to inference. The normal dependency on
the ``TypedModule`` base class remains for classes that inherit it.

Replay without constructing an optimizer
----------------------------------------

``resolve_program`` materializes exact selections using native ``FixedTrial``.
It needs no metric, scorer, study or decision model. Missing, ineligible, extra
and inactive parameters are rejected. For ordinary use, pass a completed trial's
parameter mapping unchanged. Handwritten branch names are an advanced interface;
their grammar is versioned with structural compatibility metadata.

Explicit restrictions and sharing remain available through ``ModuleChoice``:

.. doctest::

   >>> manual = ModuleChoice(Transform, candidates=["double"], shared_key="strategy")

   >>> result = resolve_program(
   ...     manual,
   ...     registry=make_registry(),
   ...     params={"shared::strategy": "double"},
   ...     auto_discover=False,
   ... )

   >>> result(x=4).y
   8

Optimization sessions use frozen portfolios
-------------------------------------------

An optimizer binds a registry snapshot when it first binds its study. Later
package imports, registrations or ``clear()`` calls do not change that optimizer's
portfolio, winner restoration or replay. Create a new optimizer to use a new
portfolio. A new optimizer resuming an existing study must still provide compatible
registrations, source policies, dependencies and evaluation conditions.

Compatibility schema 5 records fixed/atomic policies and active occurrence
constructor configuration digests. Studies using an older
identity are rejected rather than silently reinterpreted. Native whole-program
artifacts remain governed by DSPy's normal serialization compatibility.

Validation-only compilation is supported:

.. doctest::

   >>> optimizer = StructuralOptimizer(
   ...     registry=make_registry(),
   ...     metric=metric,
   ...     max_full_evals=1,
   ... )

   >>> compiled = optimizer.compile(dspy.Predict(Transform), valset=dataset())

   >>> optimizer.budget.used
   5

When training data is omitted, validation data is also supplied as the training
sequence in the scoring context. Custom scorers retain their own declared cost
bound, including when subclassing ``ProgramScoring``. Budgets continue to count
metric invocations, not task-model requests, tokens or monetary cost.
