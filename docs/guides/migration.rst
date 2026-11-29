Breaking API migrations
=======================

0.2.0rc2 removes the rc1 factory-registration API. There are no aliases, warning
adapters or compatibility facade. Keep the class's identity/dependency declaration
separate from its explicit construction adapter.

From rc1 factories to declarations and adapters
-----------------------------------------------

The earlier ``register(Signature, callable_builder, ...)`` form is removed.
Register the pre-existing implementation class and declare its direct child slots.
Then attach an explicit adapter for every leaf and parent:

The :doc:`construction` guide builds this progressively with executable Before
and After adapters: declare the shift slot, request its selected child and supply
ordinary constructor inputs. It also separates fixed/root settings from
parent-derived values before adding heterogeneous implementations.

``Build.child`` no longer accepts a Signature argument. The slot's contract comes
from registration. Exact-child adapter patterns handle genuinely different
construction interfaces. Selection/dispatch completes for the whole active
program before adapter execution. See :doc:`construction` for Before/After,
Add/Subtract/FancyShift, default IDs, exact matching and ambiguity rules.

Native objective, Evaluate, trial/time limits, observations, winning-state
retention and FixedTrial replay remain application-owned. Begin a fresh study
when declarations, IDs, adapter initialization or objective/data change. The
library does not silently translate persisted studies or historical reports.

Removed 0.1 surfaces
--------------------

* ``StructuralOptimizer`` and the scorer/budget abstraction. Write a native
  Optuna objective around ``Registry.build`` and ``dspy.Evaluate``; use native
  trial/time limits and explicit application cost accounting.
* ``ComponentRegistry``, global/default registration, ``@register`` and registry
  scopes. Use an explicitly populated Registry and its instance adapter decorator.
* ``ModuleChoice``, automatic graph discovery/replacement, ``fixed`` occurrence
  policies, alias/container rewriting and ``resolve_program``. Declare slots,
  construct them explicitly and replay through native ``FixedTrial``.
* ``configure``, ``constructor_defaults`` and constructor metadata overlays.
  Explicit adapters map each selected child's own arguments to its constructor.
* Static forwarding inference, legacy contract adapters, ``LegacyAPIWarning``
  and compatibility exception aliases. Nominal contracts use concrete TypedModule
  bindings or the supported native Predict contract.
* Middleware classes, semantic compilation sessions and schema-5 compatibility
  metadata. A small JSON context callback enriches native attributes/history.

The package no longer copies arbitrary students or preserves arbitrary existing
object graphs. Adapters own fresh equivalent initialization and trusted resources.
Keep the actual best evaluated object when state matters; replay initializes a
new graph through the same selected adapters. Historical reports/source snapshots
remain unchanged and retain their original API and execution environments.
