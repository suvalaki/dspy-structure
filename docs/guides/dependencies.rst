From constructor inputs to named shared resources
=================================================

The :doc:`construction` guide ends with parent adapters explicitly computing
their children's constructor inputs. Constants, closures and ordinary keywords
remain useful for those simple cases. Add a named dependency when selected
modules need the same object, created only if one asks for it.

Structural strategies and ordinary resources are separate declarations.
``Registry.register(Signature, Implementation, children=...)`` defines categorical
module choices. ``Registry.dependency(provided_type, id=None)`` declares one named
lazy resource. It adds no Optuna parameter, child slot or sampler decision.

The runnable :download:`examples/dependencies.py <../../examples/dependencies.py>`
uses deterministic fake pools, never a database or network. Its ordinary paths
keep choices in their nested modules:

.. code-block:: text

   Task -> pair
     left/right: Branch -> local-branch | nested | reporting
       nested.operation: Operation -> sql | local

Sql and Local are pre-existing implementations. A Nested/Sql adapter and its Sql
grandchild each request ``primary_db``. Two SQL branches therefore prove shared
identity across siblings and grandchildren. Reporting requests another named
FakePool, ``reporting_db``. Local-only programs request no resource at all.

Request a resource where it is used
--------------------------------------

The new responsibility is to declare a logical resource name and its provider.
``registry.dependency(FakePool, id="primary_db")`` declares a construction target.

The same instance adapter decorator registers a provider. A provider receives
only Build; application settings belong in its ordinary closure. It has no
structural child pattern (omitted or empty only), and Build.child is forbidden
inside its frame. It may call Build.shared for other declared dependencies.

This excerpt comes from the lesson's ``make_registry(stack, ledger)`` function:

.. literalinclude:: ../../examples/dependencies.py
   :start-at:     @registry.adapter("primary_db")
   :end-at:         return pool
   :dedent: 4
   :language: python

``stack`` and ``ledger`` are ordinary application arguments captured by that
function: an ExitStack owner and a fake creation counter. The pool provider
requests its PoolConfig through another provider; a unique provided type can be
used as shorthand. Settings could also be bound directly in a closure, as in
the previous guide. Root constructor keywords are never injected into providers.

The Sql adapter requests the pool directly, wherever Sql appears in the tree:

.. literalinclude:: ../../examples/dependencies.py
   :start-at:     @registry.adapter(Sql)
   :end-at:         return Sql(build.shared("primary_db"))
   :dedent: 4
   :language: python

Local never requests a pool. Intermediate modules keep their own build.child
calls; the resource owner does not take over descendant choices or forward a
pool through every constructor. All structural selection and component-adapter
dispatch still finishes before construction. Lazy providers run during
construction.

Give separate instances separate names
--------------------------------------

The next responsibility is identity. The lesson declares two logical instances
of the same class:

.. literalinclude:: ../../examples/dependencies.py
   :start-at:     registry.dependency(FakePool, id="primary_db")
   :end-at:     registry.dependency(FakePool, id="reporting_db")
   :dedent: 4
   :language: python

Use ``primary_db`` or ``reporting_db`` explicitly: the names identify the
resources, while FakePool validates their types. ``build.shared(FakePool)`` is
ambiguous here. For a unique provided type, shorthand resolves its actual
registered ID, including an explicit ID. Default IDs use module plus qualified
type name. No class is automatically enrolled.

``build.shared(id_or_type)`` lazily invokes that dependency's provider on its
first request and caches the validated result by canonical ID for the current
Registry.build call. Later requests from any sibling, descendant or other
provider get the same value. Distinct IDs remain separate even when they declare
the same provided type. Provider results use ``isinstance(value, provided_type)``;
subclasses are accepted. This differs from the exact registered class required
of structural module adapters.

With these fake providers, the counts in one Registry.build call are:

.. list-table:: Pools created per build
   :header-rows: 1
   :widths: 55 15 15

   * - Selected branches
     - primary_db
     - reporting_db
   * - Local only
     - 0
     - 0
   * - One nested Sql, one local branch
     - 1
     - 0
   * - Two nested Sql branches
     - 1
     - 0
   * - Nested Sql and Reporting
     - 1
     - 1

Resources are not trial parameters or automatically exposed to the decision LM.
See :ref:`shared-dependency-rules` for ID, ambiguity and provider restrictions.

Keep the application's owner alive through use
-------------------------------------------------

The final responsibility is lifetime. A construction cache is temporary, but
modules may retain its resource objects for inference. The library does not
close them at adapter return or build return. An application-owned ExitStack can
surround both construction and use:

.. testcode::

   import optuna
   from contextlib import ExitStack
   from examples.dependencies import Ledger, Task, make_registry, parameters

   ledger = Ledger()
   with ExitStack() as stack:
       registry = make_registry(stack, ledger)
       local = registry.build(Task, optuna.trial.FixedTrial(parameters(
           right="local-branch", left_operation="local",
       )))
       assert local(x=2).y == 6 and ledger.calls == {}
       one_sql = registry.build(Task, optuna.trial.FixedTrial(parameters(right="local-branch")))
       assert ledger.calls == {"primary_db": 1, "config": 1}
       first = registry.build(Task, optuna.trial.FixedTrial(parameters()))
       assert first.left.pool is first.left.operation.pool is first.right.pool is first.right.operation.pool
       assert first.left.pool is not one_sql.left.pool
       assert ledger.calls == {"primary_db": 2, "config": 2}
       second = registry.build(Task, optuna.trial.FixedTrial(parameters()))
       assert second.left.pool is second.right.pool
       assert second.left.pool is not first.left.pool
       assert ledger.calls == {"primary_db": 3, "config": 3}
       mixed = registry.build(Task, optuna.trial.FixedTrial(parameters(right="reporting")))
       assert mixed.left.pool is not mixed.right.pool
       assert mixed.left.pool.config is mixed.right.pool.config
       assert ledger.calls == {"primary_db": 4, "config": 4, "reporting_db": 1}
       assert mixed(x=2).y == 6
       assert all(not pool.closed for pool in ledger.opened)
   assert all(pool.closed for pool in ledger.opened)

A new build starts with an empty cache, even on the same frozen Registry.
Providers can deliberately return application-owned objects; the cache itself
does not promise fresh external instances. Equivalent initialization and resource
configuration across trials/policies remain explicit application responsibilities.
No ancestor scope lookup, implicit injection, hoisting or inference-time routing
is added. Build contexts expire on adapter/provider return or error.

Also cover failed construction
------------------------------

All active structural choices and component-adapter dispatch finish before
implementation construction. Resource requests are lazy during materialisation,
so a provider/binding/type/missing-adapter error may occur after other objects or
resources have been constructed. Such failures are retained within that build;
repeated requests do not automatically retry the provider. Cycles fail with the
dependency chain, and catching a cycle cannot turn its members into valid values.
A later build has a fresh cache and may try providers anew.

The core owns no close/dispose policy. The application owns resource lifetimes,
including the period when a returned program executes. ExitStack is ordinary
Python cleanup; the lesson closes every fake pool on success and after a provider
opens another dependency and then fails:

.. testcode::

   from examples.dependencies import run_example

   result = run_example()
   assert result["local_provider_calls"] == 0
   assert result["first_sql_build_calls"] == {"primary_db": 1, "config": 1}
   assert result["separate_build_caches"]
   assert result["failed_provider_attempts"] == 1
   assert result["caller_closed_every_pool"]
   assert result["metric_calls"] == 4

That function also runs a bounded native Optuna objective with controlled queued
local/SQL configurations, retains its actual winning object while resources are
open and reconstructs with FixedTrial without additional scoring. It verifies
mechanics rather than search quality. No task or selector model is required;
the separate decision-model lesson and its portfolios remain unchanged.

Replay and serialization
------------------------

FixedTrial replays structural IDs, not a resource cache. Requested providers run
again in the new build; external resource state and evaluation-mutated module
state are not recovered. Returned modules hold ordinary resource references, not
a registry/provider context. Live pools/clients may be unpicklable, closed or
require application-specific deployment setup. Native DSPy/cloudpickle does not
make them portable. Keep lifetimes open through inference and decide explicitly
what can be saved or reconstructed; see :doc:`persistence`.

Run and continue
----------------

.. code-block:: powershell

   uv run --locked python -m examples.dependencies

Continue with :ref:`native-workflow` to define an objective and bounds, run native
optimization and deliberately retain the actual evaluated winner. The
:doc:`../EXAMPLES` page links the complete runnable sources; the
:doc:`../reference/index` holds detailed construction rules.
