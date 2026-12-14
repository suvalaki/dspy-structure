Public API
==========

The package has four public exports. Registrations declare implementation classes
and direct typed slots. Explicit adapters construct the exact selected class and
contract. Named shared dependencies use separate declarations and Build-only
providers. Native Optuna and DSPy remain the search/execution foundations.

.. autoclass:: dspy_structure.Registry
   :members: register, dependency, adapter, candidates, components, build

.. autoclass:: dspy_structure.Build
   :members: child, shared

.. autoclass:: dspy_structure.TypedModule

.. autoclass:: dspy_structure.DecisionSampler
   :members: reseed_rng, sample_independent

``Registry.components`` and ``candidates`` return ordered immutable candidate
records with ``id``, ``signature``, ``implementation``, ``children`` and
``description``. Candidate is an inspection record, not another exported
constructor layer. The children mapping is the fixed declaration for that
registration; adapters cannot add or change its slots/contracts.

.. _adapter-matching:

Adapter identity, matching and construction rules
-------------------------------------------------

Canonical IDs and references
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Component IDs default to implementation module plus qualified class name; explicit
IDs override that default. Component and dependency IDs share one namespace, so
collisions never overwrite registrations. Signatures match exact nominal class
identity, not field schemas or signature strings. No class, subclass, package or
source scanner enrolls implementations automatically.

Registry.adapter accepts a registered class or canonical ID. Class references
resolve immediately to one actual registration, including an explicit ID. A class
with multiple registrations is ambiguous and needs its intended string ID. Later
enrollment never retargets an already normalized reference. Use stable explicit
IDs when the same Python source runs under different module entrypoints.

Patterns and specificity
~~~~~~~~~~~~~~~~~~~~~~~~

A component adapter's children argument is a partial pattern over its declared
direct slots:

* An omitted slot or its exact declared Signature is a contract wildcard.
* A registered implementation class or its actual ID matches that exact child.
* Implementation types do not mean subclass matching. A wrong-contract candidate
  or Signature, unknown slot/reference, or ambiguous type is an error.

Patterns normalize to canonical IDs and wildcards when declared. For example,
omitting a slot and explicitly naming its declared Signature produce the same
wildcard. Naming an implementation class and its actual string ID produce the
same exact constraint. Duplicate normalized patterns are errors.

Among matching patterns, A dominates B only if A is at least as specific at every
direct slot and strictly more specific at one. An exact constraint is more
specific than a wildcard. A unique maximal match is required; registration order
and the number of exact entries never break ambiguity.

For selected slots ``left=A, right=B, third=C``, these patterns are incomparable:

.. code-block:: text

   first:  {left: A, right: B}
   second: {third: C}

The first has more exact entries, but leaves third unrestricted; the second
leaves left/right unrestricted. An adapter matching all three exact selections
would dominate both. Otherwise that selection fails explicitly. Constructor or
binding errors never trigger a retry with a less-specific adapter.

Selection and failure boundaries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Native Optuna selects a parent and all direct child roots in declaration order,
then the parent's adapter is resolved. Descendant selection/dispatch follows in
declaration order. All active structural selections and component-adapter
resolutions finish before any implementation constructor or component adapter
runs. Missing/ambiguous structural dispatch and finite selection bounds therefore
fail without those application-constructor side effects.

Adapters for one component share its external application construction inputs.
The selected adapter derives child arguments explicitly; normal Python binding
can fail only after those arguments exist. No universal preflight, argument
filtering/routing, parent-state recovery or constructor overlay is promised.

Build.child consumes a preselected direct slot. Unknown/repeated requests fail;
every selected declared child must be successfully materialized before its parent
returns. A caught child-construction failure does not count as consumption and
cannot be retried. Intentional aliases reuse the returned ordinary instance.
Consumption does not prove that arbitrary application code uses it correctly;
the package does not scan object graphs for that purpose.

Results must have the exact registered implementation class, with the exact
nominal TypedModule/native Predict contract. Returning a different subclass is
not an implementation-preserving substitution. Invalid results and constructor
exceptions propagate. Build contexts expire on return/error, and adapters must
not retain them for inference-time use.

Component, dependency and adapter enrollment freeze on the first build. The
max_depth/max_choices limits bound structural selection, not model calls or
monetary cost. Native FixedTrial reconstructs unchanged selected initialization;
it does not restore evaluation-mutated state. Missing/ineligible active IDs fail,
while native replay ignores unused extra parameters. Applications own persisted
study compatibility and actual-winner retention.

.. _shared-dependency-rules:

Named shared-dependency rules
-----------------------------

Identity and kind
~~~~~~~~~~~~~~~~~

Registry.dependency declares a provided class and logical ID, not a Signature
portfolio, structural slot or optimization parameter. Its default ID is provided
type module plus qualified name. Multiple named declarations of the same type
have separate cache entries, such as primary_db and reporting_db.

Build.shared accepts an exact dependency ID or a unique declared provided-type
reference. Type shorthand searches dependency declarations only; it does not
infer subclasses or enroll resources. Registry.adapter type shorthand resolves
across both component and dependency kinds. Unknown/ambiguous references,
component/dependency ID collisions and wrong-kind shared requests fail. Explicit
IDs disambiguate multiple registrations.

Provider calls and validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Providers use Registry.adapter with an omitted or empty children pattern and
receive only their Build context. Root constructor kwargs are not injected.
Settings belong in explicit application closures/defaults. Providers may request
other shared dependencies but cannot consume structural children through
Build.child. Their contexts expire on return/errors just like component contexts.

A result must satisfy isinstance against its declared provided type; subclasses
are accepted. This differs from exact module-class validation for structural
adapters. Values, including valid falsy values, are cached by canonical ID for
one Registry.build call. Requests from siblings, descendants and other providers
share the same entry. A new build/replay starts with an empty cache. A provider
may still deliberately return an application-owned object shared elsewhere;
fresh cache entries do not imply fresh external objects.

Failures and lifetimes
~~~~~~~~~~~~~~~~~~~~~~

Providers are lazy during materialization, after structural selection. Missing
provider adapters, binding errors, invalid types and provider exceptions can
therefore occur after other objects/resources were constructed. Failures are
retained for the current build; explicit repeated requests rethrow without
another provider attempt. Cycles report their dependency path. Cycle members
remain failed even if a provider catches the cycle before returning a value.
A later build can attempt providers anew.

The cache has no ancestor scopes, implicit injection, hoisting, global/contextvar
state or runtime resource router. Resource/configuration values are not automatic
Optuna parameters or semantic metadata. Returned modules keep explicit application
references; the package attaches no live cache, registry or provider context.

Application code owns initialization, resource lifetime, cleanup and serialization
limits. Keep resources open while their programs execute, and clean up failed
builds explicitly, for example with ExitStack. FixedTrial replays structural IDs,
not external resource state. Native cloudpickle does not make pools/clients
portable or remove application-code requirements. See :doc:`../guides/dependencies`
for the progressive resource lesson and :doc:`../guides/persistence` for deployment.

Native APIs used directly
-------------------------

* ``optuna.create_study``, ``Study.optimize`` and native samplers/storage.
* ``Trial.suggest_categorical``, ``Trial.set_user_attr`` and ``FixedTrial``.
* ``dspy.Signature``, fields, ``Module`` and ``Predict``.
* ``dspy.Evaluate`` and native ``Module.save`` / ``dspy.load``.
* Native rich ``dspy.experimental.Choice`` probability evidence.

``DecisionSampler(lm=...)`` requires a separate native DSPy LM declaring
``supports_decision_requests is True``. Ordinary chat LMs fail at construction.
DSPy's native decision transport returns the choice distribution; the sampler
does not elicit confidence numbers from chat or score outcome token likelihoods.

Continue with :doc:`../guides/search` for native objectives/stopping/history and
:doc:`../guides/semantic` for the separate decision-model payload and diagnostics.

.. toctree::
   :maxdepth: 1

   decision
   ensemble
