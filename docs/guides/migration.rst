Breaking API migrations
=======================

Typed decision middleware replaces the JSON callback
----------------------------------------------------

``DecisionSampler(context=..., history=...)`` is removed. Compose typed core
stages through ``middleware=(...)``. ``DecisionCall`` contains a native
``dspy.Predict`` and typed evidence; middleware receives a detached
``DecisionContext`` and returns the prepared call. ``TrialHistory(recent=...)``
owns the history bound, and ``TrialObservations`` explicitly selects recorded
observations. The context/evidence helpers are provided by
``dspy_structure.decision``; the four top-level exports remain unchanged.

Evidence is now structured native ``state.inputs.evidence``, replacing the
application-encoded JSON string. DSPy still owns Signature-to-native translation.
There are no compatibility callbacks, request adapters or old argument aliases.
Begin a new experiment condition when changing preparation; historical recorded
requests retain their original shape and meaning. See :doc:`middleware`.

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
* The earlier graph-replacement middleware, semantic compilation sessions and
  schema-5 compatibility metadata. Current typed decision preparation is a
  separate, smaller interface; it does not restore these removed surfaces.

The package no longer copies arbitrary students or preserves arbitrary existing
object graphs. Adapters own fresh equivalent initialization and trusted resources.
Keep the actual best evaluated object when state matters; replay initializes a
new graph through the same selected adapters. Historical reports/source snapshots
remain unchanged and retain their original API and execution environments.
