From a program to an optimization run
=====================================

The basic examples are small API lessons. The cookbook assembles those concepts
into complete experiments. Start with the three arithmetic replacement cases in
:doc:`../quickstart`, then use the purpose-based route below. Each code block
continues this page's arithmetic example; imports and setup are visible.

.. _workflow-space:

Defining the program and search space
-------------------------------------

The current API takes a **student module**. Contracts and explicit registrations
define which implementations can replace its active occurrences. They do not
define which result is better. The quickstart compiles multiple candidates in
all three cases: a flat root, a retained wrapper with a replaceable child, and
replacement of the whole wrapper by an exact outer-contract implementation.

Here the original program has one native ``Transform`` predictor under an
unregistered ``PipelineIO`` wrapper. Import their exact signature classes and
inspect the candidate menu before compiling:

.. doctest::

   >>> import dspy
   >>> import optuna
   >>> from dspy_structure import ComponentRegistry, StructuralOptimizer, resolve_program
   >>> from examples.automatic import PipelineIO, Program
   >>> from examples.conditional import Double, Identity, Transform

   >>> registry = ComponentRegistry()
   >>> _ = registry.register(Transform, Identity, id="identity")
   >>> _ = registry.register(Transform, Double, id="double")
   >>> student = Program()
   >>> [spec.id for spec in registry.find(Transform)]
   ['identity', 'double']
   >>> registry.find(PipelineIO)
   ()
   >>> [(path, type(module).__name__) for path, module in student.named_sub_modules()]
   [('self', 'Program'), ('self.operation', 'Predict')]

The current ``Predict`` is **not** on that menu. Providing a student does not
enroll it automatically. Its class need not be registered for its occurrence to
be replaceable: eligibility follows the exact contract at that occurrence.
Signature inheritance or matching fields do not merge distinct contracts.

.. list-table:: Contract and occurrence rules
   :header-rows: 1
   :widths: 35 65

   * - Active occurrence
     - Behavior
   * - Established contract with registered candidates
     - Select a registered implementation, including when the occurrence is the root.
   * - Established contract without candidates
     - Retain that implementation and inspect its eligible children.
   * - Contract cannot be established
     - Raise ``ContractError`` before evaluation; use native/``TypedModule`` contracts or explicit fixed scaffolding.

Offering the original implementation and preserving state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Register a class/factory for a fresh, equivalently initialized implementation.
To offer an existing module's state, use ``register_module``: it copies the
prototype at registration and again for each selected instance. For example,
this captures a native predictor's demonstrations without executing an LM:

.. doctest::

   >>> current = dspy.Predict(Transform)
   >>> current.demos = [dspy.Example(x=1, y=2).with_inputs("x")]
   >>> state_registry = ComponentRegistry()
   >>> _ = state_registry.register_module(Transform, current, id="current")
   >>> current.demos.clear()
   >>> captured = resolve_program(current, registry=state_registry, params={"root": "current"})
   >>> len(current.demos), len(captured.demos), captured is current
   (0, 1, False)

This is fixed-selection materialization, not optimization. Executing that
native predictor still requires its normal task LM. Registering its class alone
would not capture demonstrations or other instance state. Copyable prototypes
preserve supported native state; factories and external dependencies must remain
stable. Protect a particular occurrence with ``fixed`` when it should not be
replaced, rather than adding an implicit "keep" choice.

Conditional children, siblings and explicit controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A selected parent may introduce choices with different contracts. The arithmetic
``Staged`` alternative in ``examples.conditional`` doubles ``x`` and then calls
an ``Adjust`` child. Its registry offers three ``Transform`` implementations
and three offsets. Choosing ``double`` has no offset parameter; choosing
``staged`` introduces it. The same resolver continues through deeper selected
branches; inactive descendants of a discarded implementation are not resolved.

.. doctest::

   >>> from examples.conditional import Adjust, make_registry as conditional_registry
   >>> branches = conditional_registry()
   >>> [(contract.__name__, [spec.id for spec in branches.find(contract)]) for contract in (Transform, Adjust)]
   [('Transform', ['identity', 'double', 'staged']), ('Adjust', ['zero', 'plus_one', 'minus_one'])]
   >>> flat_params = {"root": "double"}
   >>> staged_params = {"root": "staged", "root::staged.a:adjuster": "plus_one"}
   >>> flat = resolve_program(dspy.Predict(Transform), registry=branches, params=flat_params)
   >>> staged = resolve_program(dspy.Predict(Transform), registry=branches, params=staged_params)
   >>> flat(x=10).y, staged(x=10).y
   (20, 21)

These mappings deliberately materialize known selections. For actual search,
the same student/registry are passed to ``compile`` and Optuna records only the
active parameters. ``root`` identifies the root decision; ``.a:adjuster`` is an
attribute and ``::staged`` namespaces the branch selected above it. Use actual
completed ``trial.params`` for replay rather than inventing path strings.

.. list-table:: Extending the same rule
   :header-rows: 1
   :widths: 30 70

   * - Program shape or control
     - Meaning
   * - Distinct sibling predictors with the same contract
     - Same candidate menu, independent decisions such as ``root.a:left`` and ``root.a:right``.
   * - Siblings with different contracts
     - Each uses only its own exact contract's menu, for example ``Transform`` versus ``Adjust``.
   * - Two ``ModuleChoice(Transform, shared_key="strategy")`` occurrences
     - One implementation ID at ``shared::strategy``, separate concrete instances; their nested choices remain independent.
   * - ``self.right = self.left``
     - An object alias: one decision and the same concrete instance, rather than two instances sharing only an ID.
   * - ``ModuleChoice(Transform, candidates=["double"])``
     - Explicit candidate restriction. A singleton illustrates eligibility, not an optimizer preference.
   * - ``fixed(module)``
     - Keep this node's implementation while allowing choices in its children.
   * - ``fixed(module, descend=False)``
     - Keep an entire subtree atomic; unresolved placeholders cannot be made executable by fixing them.

Shared occurrences must agree on contract and eligible candidate IDs;
incompatible sharing raises ``ValueError``. Restrictions naming an unknown or
wrong-contract candidate fail explicitly. See :doc:`composition` for executable
sharing, aliases, containers and branch names, and :doc:`api_layers` for fixed
boundaries. ``examples.conditional`` is the runnable arithmetic sharing lesson;
:doc:`document_review` is an optional deeper hierarchy, after the basics.

Setup scopes are separate from sharing choices. ``registry_scope`` selects the
default registry for decorators and optimizers created inside its block;
``constructor_defaults`` supplies defaults only to explicit ``configure`` calls.
Neither ties selection IDs, intercepts native constructors or clears a registry
on exit. Explicit local arguments win; nested scopes restore previous defaults
on exit and errors. Incompatible occurrence constructor bindings fail before
that occurrence is sampled. See :doc:`composition` and the optional
``examples.occurrence_config`` lesson for executable configuration/scoping.

.. _workflow-objective:

Defining the objective and evaluation
-------------------------------------

The metric defines what **better** means, separately from the candidate menu.
Default scoring uses native ``dspy.Evaluate`` on fixed selection data and
maximizes its percentage score. Evaluate the whole resolved program: a score
does not establish a child's independent causal contribution.

.. doctest::

   >>> selection = [dspy.Example(x=x, y=2 * x).with_inputs("x") for x in range(3)]
   >>> heldout = [dspy.Example(x=x, y=2 * x).with_inputs("x") for x in (10, 11)]
   >>> def agreement(example, prediction):
   ...     return float(example.y == prediction.y)

Only ``selection`` is passed to ``compile(..., valset=selection)``. Keep final
held-out assessment outside optimization and do not use it to select a new
winner or tune the objective. Omitting ``valset`` reuses ``trainset``; providing
only ``valset`` exposes it in both scorer context fields. Neither creates a test
split. Real datasets need independently chosen, disjoint partitions.

Supply exactly one of ``metric`` or ``scoring``. See :doc:`scoring` for custom
whole-program objectives, observations and conservative evaluation cost bounds.

.. _workflow-bounds:

Defining optimization bounds
----------------------------

.. list-table:: Limits and units
   :header-rows: 1
   :widths: 32 68

   * - Supported option
     - Meaning
   * - ``max_full_evals=N`` on the optimizer
     - ``N * len(valset)`` metric calls. Under default scoring, one complete evaluation scores every selection example.
   * - ``max_metric_calls=N`` on the optimizer
     - Exactly this maximum number of additional counted metric invocations per compile call.
   * - ``auto="light"``, ``"medium"``, ``"heavy"``
     - 20, 50, or 100 validation-set equivalents; light applies when no evaluation-budget mode is supplied.
   * - ``compile(..., n_trials=N)``
     - At most N additional trial attempts, including failed/pruned attempts. A student with no choices gets one trial.
   * - ``compile(..., timeout=seconds)``
     - Native Optuna timeout checked at trial boundaries; it does not cancel an active evaluation.

Choose exactly one evaluation-budget mode. Trial and timeout limits are
additional stopping conditions; the first applicable limit wins. With no
explicit ``n_trials``, the metric limit also supplies a finite attempt cap.
``num_threads`` controls examples inside DSPy evaluation; architecture trials
are sequential, and ``compile`` exposes no ``n_jobs`` option.

For the three selection examples here, four default evaluations permit twelve
metric calls. A custom scorer may have a different full-score cost, so an
evaluation equivalent is not universally one trial. Metric calls are **not**
task/selector model calls, tokens, wall time or money.

The optimizer reserves a complete score's declared cost. Insufficient capacity
stops without publishing a partial objective; default scoring checks this before
spending another selector request. The best completed trial is returned, or
``CompilationError`` is raised if none exists. Expansion overflow is pruned;
invalid configuration, probability and evaluation errors can propagate after
the native trial/accounting is retained. Native evaluator error/failure-score
handling still applies. Metrics that raise count as calls; a task failure before
its metric does not. Zero, Boolean or conflicting budget modes fail explicitly.
See :doc:`scoring` for failure and reservation details.

.. _workflow-running:

Running and rerunning optimization
----------------------------------

Construct a sampler and optimizer, then call ``compile``. This call performs
search and evaluation, unlike fixed-selection ``resolve_program`` calls:

.. doctest::

   >>> optimizer = StructuralOptimizer(
   ...     registry=registry,
   ...     metric=agreement,
   ...     sampler=optuna.samplers.RandomSampler(seed=42),
   ...     max_full_evals=4,
   ... )
   >>> selected = optimizer.compile(student, valset=selection, n_trials=2)
   >>> optimizer.study.best_params, optimizer.study.best_value
   ({'root.a:operation': 'double'}, 100.0)
   >>> len(optimizer.study.trials), optimizer.budget.limit, optimizer.budget.used
   (2, 12, 6)
   >>> [(path, type(module).__name__) for path, module in selected.named_sub_modules()]
   [('self', 'Program'), ('self.operation', 'Double')]

Random, TPE and DecisionSampler on the same problem
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Change the sampler while retaining the student, registry, objective and selection
data. Here a new optimizer starts an independent TPE study:

.. doctest::

   >>> tpe = StructuralOptimizer(
   ...     registry=registry, metric=agreement,
   ...     sampler=optuna.samplers.TPESampler(seed=7, n_startup_trials=2),
   ...     max_full_evals=4,
   ... )
   >>> _ = tpe.compile(student, valset=selection, n_trials=4)
   >>> len(tpe.study.trials), tpe.budget.used
   (4, 12)

TPE settings belong to Optuna. Its default startup window is ten trials; this
tiny illustration explicitly uses two. A short run is not a performance study.

The next run uses **mocked uniform decision evidence**, intercepted at the HTTP
boundary by the existing offline teaching helper. It ignores semantics and
history, so this checks the real sampler integration without measuring reasoning
quality or search superiority. Run mock lessons sequentially.

.. doctest::

   >>> from dspy_structure import DecisionSampler
   >>> from examples.offline_provider import offline_decision_lm
   >>> with offline_decision_lm() as (decision_lm, requests):
   ...     decision_sampler = DecisionSampler(lm=decision_lm, seed=7)
   ...     decision = StructuralOptimizer(
   ...         registry=registry, metric=agreement, sampler=decision_sampler,
   ...         max_full_evals=4, track_stats=True,
   ...     )
   ...     decision_selected = decision.compile(student, valset=selection, n_trials=4)
   >>> len(decision.study.trials), decision.budget.used, len(requests)
   (4, 12, 4)

The selector uses its own LM, separate from any task LM. Default bounded completed
history can be disabled with ``history=False``; optional descriptions/source and
custom middleware are explained in :doc:`semantic`. Live provider configuration
and costs are opt-in there and are not required by these lessons.

Fresh independent studies and seeds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fresh optimizer without ``study=`` creates a fresh study on its first compile.
Use a fresh sampler too. Repeating a sampler seed gives repeatable native draws
only under compatible deterministic conditions; it does not freeze provider
outputs, external state, factory behavior or hardware timing.

.. doctest::

   >>> runs = []
   >>> for seed in (7, 7):
   ...     fresh = StructuralOptimizer(
   ...         registry=registry, metric=agreement,
   ...         sampler=optuna.samplers.RandomSampler(seed=seed), max_full_evals=2,
   ...     )
   ...     _ = fresh.compile(student, valset=selection)
   ...     runs.append([trial.params for trial in fresh.study.trials])
   >>> runs[0] == runs[1]
   True

The optimizer's ``seed`` configures only its default TPE sampler. When supplying
a sampler, set that sampler's seed. A supplied study owns its sampler; passing
both ``study=`` and ``sampler=`` to the optimizer is an error.

Continue the same study with another compile
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Calling ``compile`` again on the same optimizer continues its study and sampler
state. Each call gets a **fresh metric budget and additional trial cap**, not the
unspent remainder from the last call. ``optimizer.budget`` describes the most
recent call; native trials retain cumulative history:

.. doctest::

   >>> continued = optimizer.compile(student, valset=selection, n_trials=2)
   >>> len(optimizer.study.trials), optimizer.budget.used
   (4, 6)
   >>> sum(trial.user_attrs["metric_calls"] for trial in optimizer.study.trials)
   12

The returned winner is the best completed trial across old and new history.
A historical winner is reconstructed from its selections; this does not recover
state mutated during its earlier evaluation. Save the actual evaluated winner
when that state matters.

For continuation across processes, use Optuna's native study storage:
``create_study(storage=..., study_name=..., direction="maximize", sampler=...)``
for the initial run, then ``load_study`` and ``StructuralOptimizer(study=...)``.
:doc:`persistence` contains the complete executable SQLite example, including
resource cleanup. Loaded study history does not restore a previous in-memory
sampler's RNG state automatically. Supply the intended native sampler.

Native study controls include storage, sampler configuration and
``study.enqueue_trial(params)`` before compilation. Enqueued references are
deliberately supplied configurations, not evidence of independent discovery.
``compile`` owns the ``study.optimize`` call and exposes ``n_trials`` and
``timeout``; it has no ``callbacks``, ``catch`` or ``pruner`` argument. Do not
assume arbitrary Optuna ``optimize`` options are forwarded.

An optimizer freezes its registry when first binding its study; later registry
edits do not add candidates to it. Use a new optimizer **and a fresh study** for
a changed problem. New optimizers resuming an existing study must supply the
same compatible ordered portfolio, student/contracts, fixed policies, dependency
versions and known constructor settings. Known drift raises ``ValueError``. Keep code, data, metric,
LM and opaque resources stable yourself and use ``study_identity`` for their
revision: not every semantic change can be detected automatically.

.. _workflow-program:

Using the selected program
--------------------------

``compile`` returns the actual selected native DSPy program. Call it directly;
using it is not another optimization phase:

.. doctest::

   >>> selected(x=10).y
   20
   >>> assessment = dspy.Evaluate(devset=heldout, metric=agreement, display_progress=False)(selected)
   >>> assessment.score
   100.0

The selected program carries no live registry, study or decision sampler. Its
ordinary task modules still need their usual LM/resources, and deployed typed
classes still need their ``TypedModule`` base and application dependencies.
This arithmetic program has no task LM. Assessing it does not change the study's
winner; held-out work is outside the selection budget.

Selection records and serialization preserve different things:

.. list-table:: Three artifacts
   :header-rows: 1
   :widths: 27 35 38

   * - Artifact
     - Supported API
     - What it preserves
   * - Selected implementation IDs / parameters
     - JSON-compatible ``trial.params``; ``optimizer.reconstruct`` or ``resolve_program``
     - Topology rebuilt with compatible student, registry, factories and initial state. No sampling or scoring occurs.
   * - Actual evaluated winner
     - Native ``selected.save(path, save_program=True)``; ``dspy.load(path, allow_pickle=True)``
     - The saved native program and its state for inference; load only trusted artifacts with compatible dependencies.
   * - Optimization study
     - Native Optuna storage and ``load_study``
     - Trial history and compatible search continuation, separately from the saved winner.

State-only predictor JSON does not rebuild selected topology. Replaying IDs
does not restore evaluation-mutated state or guarantee identical stochastic
outputs. :doc:`persistence` provides executable reconstruction, whole-program
save/load and state-only examples using native APIs; no custom serializer is
needed.

.. _workflow-records:

Inspecting the optimization records
-----------------------------------

The study remains on the optimizer, separately from the selected program:

.. doctest::

   >>> [(trial.number, trial.state.name) for trial in optimizer.study.trials]
   [(0, 'COMPLETE'), (1, 'COMPLETE'), (2, 'COMPLETE'), (3, 'COMPLETE')]
   >>> optimizer.study.best_value
   100.0
   >>> used = optimizer.budget.used
   >>> import json
   >>> parameters_json = json.dumps(optimizer.study.best_params)
   >>> replayed = optimizer.reconstruct(student, params=json.loads(parameters_json))
   >>> replayed(x=10).y, optimizer.budget.used == used
   (20, True)

The JSON string above serializes selection IDs, not the executable program or
its state. Keep compatible application revisions alongside those records.
Inspect ``trial.value``, ``trial.params`` and ``trial.user_attrs`` for objectives,
active selections and counted metrics. With ``track_stats=True``, decision runs
also retain per-decision probability diagnostics. These are observations, not
independent child scores. Reconstructing a selection performs no optimization.

To assemble the same concepts into a real application, inspect
:doc:`../cookbook/sst2`: its recipe supplies student/registry/metric, its selection
partition supplies ``valset``, its sampler and bounds configure compilation,
and the returned native program is assessed on held-out rows and replayed.
The cookbook driver, settings and reports organize those application phases;
basic lessons do not require that infrastructure. Read
:doc:`../cookbook/methodology` before interpreting measured results.
