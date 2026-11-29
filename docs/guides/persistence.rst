Replay, winning state and native deployment
============================================

Native Optuna stores IDs and scores, not the evaluated module object. Retain the
actual best object inside the objective when evaluation mutates state. The
:ref:`native-workflow` objective keeps the first strictly improving evaluated
program. Native serialization preserves that object's supported state.

``registry.build(S, FixedTrial(study.best_params), **the_same_arguments)`` rebuilds
initial state using the same trusted adapters. It performs no evaluation or
semantic decision call. Adapter code, supplied arguments and external resources
must remain stable. A new process must construct the same registry explicitly;
there is no automatic study compatibility schema or adapter-code fingerprint.

.. testcode::

   from examples.basic import Transform, make_registry
   import tempfile
   from pathlib import Path

   registry = make_registry()
   winner = registry.build(Transform, optuna.trial.FixedTrial({"root": "double"}))
   with tempfile.TemporaryDirectory() as directory:
       artifact = Path(directory) / "program"
       winner.save(artifact, save_program=True)
       loaded = dspy.load(artifact, allow_pickle=True)
       assert loaded(x=6).y == 12

The returned object is an ordinary application/DSPy graph. It does not need a
live registry, study, trial or selector to run. ``TypedModule`` subclasses retain
their ordinary dependency on that base class. Application adapters must not
retain ``Build`` or native trials on their outputs.

Native full-program saving uses cloudpickle and is for trusted artifacts.
Imported classes may be serialized by reference and require their application
modules at deployment. DSPy's explicit ``modules_to_serialize`` can bundle
application modules by value in supported cases; it is not a universal dependency
removal mechanism. Loading may execute imports and serialization hooks.

State-only JSON saves predictor state, not ordinary custom Python topology.
Reconstruct the same architecture before loading such state. Flex's source-bearing
state is a separate DSPy representation and is not used by this construction API.
Ordinary loading generally restores instances without rerunning their usual
constructors; external services/resources remain application-owned.

Resource references and replay
------------------------------

Each build, including FixedTrial replay, starts with an empty shared-dependency
cache. Requested providers run again; replay does not recover an old pool or
external service state. Keep resource configuration/provider behavior stable for
comparable executions. A provider can deliberately return an application-owned
object; fresh cache entries alone do not promise fresh external objects.

A returned module may retain the actual resource it was given, but no registry
or provider context is attached by the package. Keep the application's resource
lifetime open while evaluating/using that program. ExitStack cleanup is explicit,
including on build failure. Live pools, clients and other handles may be
unpicklable or require application-specific deployment setup; native cloudpickle
does not make external resources portable. The package adds no lifecycle manager
or automatic reconstruction/import hooks.
