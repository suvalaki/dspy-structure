Replay, save and resume
=======================

There are three different artifacts: an architecture's selected component IDs,
the actual evaluated native DSPy module, and the Optuna study. Choose the one
that preserves the information needed for your next step.

Typed composites still use native DSPy inference and serialization. When a
saved application's classes inherit ``TypedModule``, install ``dspy_structure``
with DSPy and the application code at deployment so Python can import that
base class. This is a class dependency, not an inference dependency on a
registry, Optuna study, sampler or decision model.

.. list-table:: Choose an artifact
   :header-rows: 1
   :widths: 25 35 40

   * - Need
     - Native API
     - What must remain available
   * - Rebuild a selected architecture
     - ``optimizer.reconstruct(..., params=...)`` or ``trial_number=...``
     - Compatible student, registry, factories and initial component state.
   * - Keep the actual winner and its state
     - ``compiled.save(path, save_program=True)``; ``dspy.load``
     - Trusted artifact and compatible Python, DSPy and application dependencies.
   * - Keep predictor state after rebuilding topology
     - Native ``save("state.json")`` and ``load("state.json")``
     - Already reconstructed matching architecture; JSON does not rebuild it.
   * - Continue structural search and history
     - Native Optuna storage and ``load_study``
     - Compatible code, contracts, candidates, datasets, task LM and objective.

Reconstruct without sampling or scoring
---------------------------------------

This example uses the default automatic discovery API: a normal
``dspy.Predict(Transform)`` exposes its nominal contract. Registered alternatives
replace it. Enqueuing one known selection makes the persistence recipe
deterministic; it is not a benchmark of search quality.

.. doctest::

   >>> student = dspy.Predict(Transform)

   >>> registry = make_registry()

   >>> study = optuna.create_study(direction="maximize")

   >>> study.enqueue_trial({"root": "double"})

   >>> optimizer = StructuralOptimizer(
   ...     registry=registry,
   ...     metric=metric,
   ...     study=study,
   ...     max_full_evals=1,
   ...     track_stats=True,
   ... )

   >>> winner = optimizer.compile(
   ...     student,
   ...     trainset=dataset(),
   ... )

   >>> winner(x=4).y
   8

   >>> used_before_replay = optimizer.budget.used

   >>> by_trial = optimizer.reconstruct(
   ...     student,
   ...     trial_number=study.best_trial.number,
   ... )

   >>> by_params = optimizer.reconstruct(
   ...     student,
   ...     params=dict(study.best_params),
   ... )

   >>> by_trial(x=4).y == by_params(x=4).y == winner(x=4).y
   True

   >>> optimizer.budget.used == used_before_replay
   True

Supply exactly one reconstruction source. ``trial_number`` must identify a
completed trial in ``optimizer.study``; it is the native trial number, not an
index into completed trials. ``params`` must contain exactly the active
structural parameter names and eligible IDs. Missing, unknown, extra and inactive
parameters are rejected. Replay uses native ``FixedTrial`` and the same resolver;
it does not call the decision LM or evaluator.

Parameter names encode traversal paths and selected parent branches. Use
``study.best_params`` or another completed trial's native ``params`` rather than
manually inventing names. Shared decisions appear once in this mapping.
See :doc:`composition` for naming and sharing semantics.

Replay instantiates fresh implementations from unchanged factories. It preserves
the selected architecture and prototype's initial state; it does not reproduce
state changed during the original evaluation. Architecture reproducibility also
does not imply identical stochastic LM outputs. Save the actual evaluated winner
when those differences matter.

Save the actual native winner
-----------------------------

The returned module contains the selected native task implementations. It does
not retain the registry, study, sampler, middleware or decision model. Inference
does not make structural decisions, although selected task modules may still
make their normal task-LM calls.

.. doctest::

   >>> from pathlib import Path
   >>> from tempfile import TemporaryDirectory

   >>> with TemporaryDirectory() as directory:
   ...     artifact = Path(directory) / "compiled_program"
   ...     winner.save(artifact, save_program=True)
   ...     restored = dspy.load(artifact, allow_pickle=True)
   ...     answer = restored(x=4).y

   >>> answer
   8

Whole-program saving uses native DSPy serialization, including executable Python
objects. Load only trusted artifacts. The explicit ``allow_pickle=True`` is
required by the pinned DSPy version. Keep deployment dependencies and application
modules available as required by native cloudpickle serialization. Imported
application classes are not automatically packaged into a standalone application
by this extension. DSPy records dependency versions and warns about mismatches;
use matching Python and dependency versions for reproducible deployment.

``track_stats=True`` attaches only a JSON-compatible summary to the winner.
The live study remains on the optimizer. Save the native study separately if you
need its full history; saving the winner does not save search history.

Save state after rebuilding the architecture
--------------------------------------------

State-only JSON is appropriate when topology and implementation code are already
known. It stores native predictor state, such as demonstrations, rather than
recreating selected Python modules. The following lower-level recipe uses an
explicit placeholder to isolate this native state workflow. ``auto_discover=False``
restricts optimization to explicit placeholders.

``DummyLM`` is DSPy's offline test model, not a production semantic backend.
This example makes no provider request.

.. doctest::

   >>> from dspy.utils.dummies import DummyLM

   >>> prototype = dspy.Predict(Transform)

   >>> native_registry = ComponentRegistry()

   >>> _ = native_registry.register_module(
   ...     Transform,
   ...     prototype,
   ...     id="predict",
   ... )

   >>> placeholder = ModuleChoice(Transform)

   >>> one_example = [dspy.Example(x=1, y=2).with_inputs("x")]

   >>> def agreement(example, prediction):
   ...     return float(example.y == prediction.y)

   >>> native_optimizer = StructuralOptimizer(
   ...     registry=native_registry,
   ...     metric=agreement,
   ...     max_full_evals=1,
   ...     auto_discover=False,
   ... )

   >>> with dspy.context(lm=DummyLM([{"y": 2}])):
   ...     predictor = native_optimizer.compile(
   ...         placeholder,
   ...         trainset=one_example,
   ...     )

   >>> predictor.demos.append(dspy.Example(x=1, y=2))

   >>> with TemporaryDirectory() as directory:
   ...     state_path = Path(directory) / "state.json"
   ...     predictor.save(state_path)
   ...     rebuilt = native_optimizer.reconstruct(
   ...         placeholder,
   ...         params={"root": "predict"},
   ...     )
   ...
   ...     demos_before_load = len(rebuilt.demos)
   ...     rebuilt.load(state_path)
   ...     demos_after_load = len(rebuilt.demos)

   >>> demos_before_load, demos_after_load, len(prototype.demos)
   (0, 1, 0)

Choose whole-program saving for custom module state, stateful Python execution,
or when there is doubt about state-only coverage. Native DSPy owns both formats;
the extension adds no custom model serializer.

Continue a native SQLite study
------------------------------

Use Optuna's normal storage APIs for persistence. A supplied study must have one
maximization objective and owns its sampler. Do not also pass ``sampler=`` to
``StructuralOptimizer``. The second optimizer below loads the first run's native
history, then spends a fresh one-evaluation budget.

.. testcode::

   with TemporaryDirectory() as directory:
       # Optuna treats storage URLs as format templates. Literal braces in
       # Windows sandbox temp paths therefore need escaping.
       path = (Path(directory) / "search.db").as_posix()
       url = "sqlite:///" + path.replace("{", "{{").replace("}", "}}")
       storages = []
       try:
           first_storage = optuna.storages.RDBStorage(url)
           storages.append(first_storage)
           stored = optuna.create_study(
               storage=first_storage,
               study_name="typed_search",
               direction="maximize",
               sampler=optuna.samplers.RandomSampler(seed=5),
           )

           first_optimizer = StructuralOptimizer(
               registry=make_registry(),
               metric=metric,
               study=stored,
               study_identity="example-data-and-code-v1",
               max_full_evals=1,
           )

           _ = first_optimizer.compile(
               dspy.Predict(Transform),
               trainset=dataset(),
           )

           resumed_storage = optuna.storages.RDBStorage(url)
           storages.append(resumed_storage)
           resumed_study = optuna.load_study(
               storage=resumed_storage,
               study_name="typed_search",
               sampler=optuna.samplers.RandomSampler(seed=6),
           )

           resumed_optimizer = StructuralOptimizer(
               registry=make_registry(),
               metric=metric,
               study=resumed_study,
               study_identity="example-data-and-code-v1",
               max_full_evals=1,
           )

           resumed_winner = resumed_optimizer.compile(
               dspy.Predict(Transform),
               trainset=dataset(),
           )

           assert len(resumed_study.trials) == 2
           assert resumed_optimizer.budget.used == len(dataset())
           assert (
               sum(t.user_attrs["metric_calls"] for t in resumed_study.trials)
               == 10
           )
           print("Two stored trials; five additional metric calls on resume.")
       finally:
           for storage in storages:
               storage.remove_session()
               storage.engine.dispose()

.. testoutput::

   Two stored trials; five additional metric calls on resume.

The loaded study does not automatically restore a prior in-memory sampler's
random generator state. Supply the native sampler configuration you intend to
use; persisted trial history remains available to TPE and semantic history.
Separate seeded invocations are not a promise of bitwise-identical continuation.

The optimizer records compatibility metadata for known structural settings,
nominal signatures, ordered candidate IDs, dependencies and optional
``study_identity``. Known mismatches fail explicitly. It cannot hash arbitrary
closures, data, metric semantics, external resources or model configuration.
Maintain those invariants yourself and use ``study_identity`` as a caller-managed
revision when they change. An optimizer retains its registry snapshot after
first binding its study, including during later compilation and replay. New
optimizers validate their current portfolios when resuming a study. Schema 5
records fixed/atomic policies and active occurrence configuration digests;
older identities reject explicitly. Exact builtin configuration changes are
detected without storing raw values. Opaque resource internals and settings
created inside factories remain governed by caller-managed revision/stability.
Use
``resolve_program`` to materialize selections without a scorer or study.

The native best trial determines the returned winner across both historical and
new trials. A historical winner is reconstructed from its params, so persisted
history alone does not restore its old evaluation-mutated state. Budget applies
only to the current compilation's additional expenditure. If a historical
completed winner exists and the new default-scoring budget cannot fund a full
evaluation, it can be returned by replay without spending new metric calls.

Run a native prompt optimizer afterward
---------------------------------------

The structural result remains a normal DSPy module. Structural compilation does
not mark its entire graph ``_compiled`` or modify instructions and demonstrations.
An eligible uncompiled native predictor may therefore be passed to compatible
DSPy prompt optimizers, such as ``BootstrapFewShot``. Such a subsequent compile is
an independent optimization operation with its own cost and native constraints.
Existing precompiled prototype flags and demos are preserved; compatibility with
every prompt optimizer and every precompiled graph is not guaranteed.

For study and sampler controls, see :doc:`search`. For failures while replaying
or loading, see :doc:`troubleshooting`.
