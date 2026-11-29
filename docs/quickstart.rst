Quickstart: an ordinary DSPy program
====================================

Start with three arithmetic lessons about the program and its candidate menu.
Each also shows real compilation with multiple alternatives. Then follow
:doc:`guides/workflow` to separate the search space, objective, bounds, running
and rerunning search, and using the result. Basic examples teach these APIs;
the cookbook assembles them into complete experiments.

Install
-------

From the repository root, install the exact locked development and documentation
dependencies. Documentation dependencies are optional and do not affect runtime
installation.

.. code-block:: console

   uv sync --locked --extra dev --extra docs

   uv run --locked --extra docs sphinx-build -W --keep-going -b html docs docs/_build/html

Open ``docs/_build/html/index.html``. The site includes local search, source links
and API signatures generated from the actual package.

Define the contract and program
-------------------------------

The signature is a nominal Python class. Reuse the exact same class when creating
the predictor and registering alternatives. An equivalent string signature creates
a different contract and does not match by schema.

.. doctest::

   >>> import dspy
   >>> import optuna
   >>> from dspy_structure import StructuralOptimizer, TypedModule, get_default_registry, register

   >>> class Add(dspy.Signature):
   ...     """Add an offset to an integer."""
   ...
   ...     x: int = dspy.InputField()
   ...     y: int = dspy.OutputField()

   >>> @register(id="plus_one")
   ... class PlusOne(TypedModule[Add]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + 1)

   >>> @register(id="plus_two")
   ... class PlusTwo(TypedModule[Add]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + 2)

The generic declaration makes this snippet work in interactive sessions without
source inspection. It asserts the exact nominal external contract and preserves
ordinary native DSPy execution. Old signature/``Annotated`` declarations and source-backed forwarding inference
are deprecated; see :doc:`guides/migration` when upgrading existing modules. Unsupported undeclared composites raise ``ContractError`` before
execution; discovery never probes ``forward`` to guess their contract.

1. Replace a flat root: compile using the decorated portfolio
-------------------------------------------------------------

The decorators explicitly register the unchanged typed classes in the package
registry when Python executes their definitions. No ``make_registry`` function,
code scanning, or automatic subclass enrollment is involved. Import the modules
defining decorated alternatives before compilation. The optimizer uses the
package registry when its ``registry`` argument is omitted; explicit registries
remain available and isolated.

Start with one normal native predictor, without an application-level wrapper or
nested pipeline. The ``Add`` contract has two registered flat implementations,
``PlusOne`` and ``PlusTwo``. No placeholder is needed. The portfolio supplies replacements;
the original predictor is not implicitly added to that portfolio. To preserve it
as an option, explicitly register it with ``register_module``.

.. doctest::

   >>> data = [dspy.Example(x=x, y=x + 2).with_inputs("x") for x in range(3)]

   >>> def agreement(example, prediction):
   ...     return float(example.y == prediction.y)

   >>> [spec.id for spec in get_default_registry().find(Add)]
   ['plus_one', 'plus_two']

   >>> optimizer = StructuralOptimizer(
   ...     metric=agreement,
   ...     sampler=optuna.samplers.RandomSampler(seed=42),
   ...     max_full_evals=8,
   ...     track_stats=True,
   ... )

   >>> student = dspy.Predict(Add)

   >>> [(path, type(module).__name__) for path, module in student.named_sub_modules()]
   [('self', 'Predict')]

   >>> compiled = optimizer.compile(
   ...     student,
   ...     valset=data,
   ... )

   >>> compiled(x=10).y
   12

   >>> optimizer.study.best_params
   {'root': 'plus_two'}

   >>> [(path, type(module).__name__) for path, module in compiled.named_sub_modules()]
   [('self', 'PlusTwo')]

   >>> optimizer.study.best_value
   100.0

   >>> isinstance(student, dspy.Predict)
   True

The original student is unchanged. Every trial resolves a copy, evaluates the
whole program and records its score in native Optuna history. Default scoring
retains native DSPy's percentage scale. This example requires no task LM because
every selected implementation is deterministic Python. An unchanged native
predictor still needs the application's usual LM configuration.

The displayed native DSPy module paths begin with ``self``. Structural selection
parameter names begin with ``root``.

2. Keep a wrapper and replace its child
---------------------------------------

Now introduce an outer pipeline with one ``Add`` child. Its ``PipelineIO``
signature inherits the fields of ``Add``, but is a distinct nominal contract.
Only ``Add`` has registered alternatives in the package registry, so the wrapper
keeps its implementation and its child becomes the choice. The child menu is
still ``plus_one`` and ``plus_two``; the original predictor is not on that menu.

First inspect **scorer-free materialization with fixed selections**.
``resolve_program`` builds the supplied architecture without a sampler, scorer
or evaluation data. A separate compile below samples and scores alternatives.

.. doctest::

   >>> from dspy_structure import resolve_program

   >>> class PipelineIO(Add):
   ...     """The outer pipeline's distinct contract, reusing Add's fields."""

   >>> class Program(TypedModule[PipelineIO]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.add = dspy.Predict(Add)
   ...
   ...     def forward(self, x):
   ...         return self.add(x=x)

   >>> pipeline = Program()

   >>> len(get_default_registry().find(PipelineIO))
   0

   >>> [(path, type(module).__name__) for path, module in pipeline.named_sub_modules()]
   [('self', 'Program'), ('self.add', 'Predict')]

   >>> child = resolve_program(pipeline, params={"root.a:add": "plus_two"})

   >>> [(path, type(module).__name__) for path, module in child.named_sub_modules()]
   [('self', 'Program'), ('self.add', 'PlusTwo')]

   >>> child(x=10).y
   12

Now actually optimize that child on the same data and metric:

.. doctest::

   >>> child_optimizer = StructuralOptimizer(
   ...     metric=agreement,
   ...     sampler=optuna.samplers.RandomSampler(seed=42),
   ...     max_full_evals=8,
   ... )

   >>> child_winner = child_optimizer.compile(pipeline, valset=data)

   >>> child_optimizer.study.best_params, child_optimizer.study.best_value
   ({'root.a:add': 'plus_two'}, 100.0)

   >>> type(child_winner).__name__, type(child_winner.add).__name__, child_winner(x=10).y
   ('Program', 'PlusTwo', 12)

3. Replace the entire wrapper with a flat alternative
-----------------------------------------------------

Keep exactly the same ``Program`` and its ``Add`` child. This time use a new,
isolated registry containing **only alternatives for the outer contract**,
``PipelineIO``. An explicit registry is used alone; it does not merge the package
registry's ``Add`` alternatives.

The new flat implementation must declare ``PipelineIO`` itself. ``PlusTwo``
declares ``Add`` and is not interchangeable merely because the fields match:

.. doctest::

   >>> from dspy_structure import ComponentRegistry

   >>> root_registry = ComponentRegistry()

   >>> @register(id="flat_pipeline", registry=root_registry)
   ... class FlatPipeline(TypedModule[PipelineIO]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + 2)

   >>> @register(id="plus_one_pipeline", registry=root_registry)
   ... class PlusOnePipeline(TypedModule[PipelineIO]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + 1)

   >>> [(spec.signature.__name__, spec.id) for spec in root_registry.components]
   [('PipelineIO', 'flat_pipeline'), ('PipelineIO', 'plus_one_pipeline')]

   >>> [(path, type(module).__name__) for path, module in pipeline.named_sub_modules()]
   [('self', 'Program'), ('self.add', 'Predict')]

   >>> root = resolve_program(
   ...     pipeline,
   ...     registry=root_registry,
   ...     params={"root": "flat_pipeline"},
   ... )

   >>> [(path, type(module).__name__) for path, module in root.named_sub_modules()]
   [('self', 'FlatPipeline')]

   >>> compiled(x=10).y, child(x=10).y, root(x=10).y
   (12, 12, 12)

That fixed mapping demonstrates the boundary; it is not an optimizer decision.
Compile to evaluate the two outer alternatives instead:

.. doctest::

   >>> root_optimizer = StructuralOptimizer(
   ...     registry=root_registry,
   ...     metric=agreement,
   ...     sampler=optuna.samplers.RandomSampler(seed=42),
   ...     max_full_evals=8,
   ... )

   >>> root_winner = root_optimizer.compile(pipeline, valset=data)

   >>> root_optimizer.study.best_params, root_optimizer.study.best_value
   ({'root': 'flat_pipeline'}, 100.0)

   >>> type(root_winner).__name__, root_winner(x=10).y
   ('FlatPipeline', 12)

All three outputs match, but the structures differ. The last root selection
discards the original wrapper and its child; that child is not resolved or
executed. There is no ``root.a:add`` decision in the final architecture.

The same contract-based rule applies at every active level, including the root.
``Program`` itself was never registered, yet its occurrence is replaceable when
its contract has registered alternatives. Registration supplies **candidate
implementations for an exact contract**, not a list of existing classes that
may be replaced. A selected alternative can introduce further children, which
are resolved recursively; the flat alternative here introduces none.

The original student is not automatically a selectable "keep this" candidate.
Register its implementation explicitly to offer it as an alternative.
Protecting a particular occurrence is a separate control: ``fixed(module)`` keeps
its implementation while allowing discovery in its children. See
:doc:`guides/api_layers` for that policy.

Run ``uv run python -m examples.automatic`` for an isolated-registry version that
prints all three before/after structures, followed by a real optimization between
two arithmetic implementations. It is entirely offline.

Use explicit stable IDs for replay. Duplicate IDs, including from re-executed
decorated definitions or module reloads, raise errors. For independent runs,
``get_default_registry().clear()`` resets current registrations; it does not
rerun cached imports or change existing compiled modules. See
:doc:`guides/composition` for lifecycle control, isolated registries, configured
factories and a fully decorated nested example.

Continue with :doc:`guides/workflow` for the purpose-based learning route,
including running and rerunning optimization. Detailed composition, sampler,
scoring and persistence guides remain available from there.
