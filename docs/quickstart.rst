Quickstart: an ordinary DSPy program
====================================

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
   >>> from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule

   >>> class Add(dspy.Signature):
   ...     """Add an offset to an integer."""
   ...
   ...     x: int = dspy.InputField()
   ...     y: int = dspy.OutputField()

   >>> class Offset(TypedModule[Add]):
   ...     def __init__(self, delta):
   ...         super().__init__()
   ...         self.delta = delta
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x + self.delta)

   >>> class Program(TypedModule[Add]):
   ...     def __init__(self):
   ...         super().__init__()
   ...         self.add = dspy.Predict(Add)
   ...
   ...     def forward(self, x):
   ...         return self.add(x=x)

The generic declaration makes this snippet work in interactive sessions without
source inspection. It asserts the exact nominal external contract and preserves
ordinary native DSPy execution. Legacy signature/``Annotated`` declarations and
restricted source-backed forwarding inference remain supported for existing
modules. Unsupported undeclared composites raise ``StaticInferenceError`` before
execution; discovery never probes ``forward`` to guess their contract.

Register alternatives and compile
---------------------------------

The student contains a normal native predictor. No placeholder or runtime wrapper
is needed. The registered portfolio supplies the replacement implementations;
the original predictor is not implicitly added to that portfolio. To preserve it
as an option, explicitly register it with ``register_module``.

.. doctest::

   >>> registry = ComponentRegistry()

   >>> _ = registry.register(
   ...     Add,
   ...     lambda: Offset(1),
   ...     id="plus_one",
   ... )

   >>> _ = registry.register(
   ...     Add,
   ...     lambda: Offset(2),
   ...     id="plus_two",
   ... )

   >>> data = [dspy.Example(x=x, y=x + 2).with_inputs("x") for x in range(3)]

   >>> def agreement(example, prediction):
   ...     return float(example.y == prediction.y)

   >>> optimizer = StructuralOptimizer(
   ...     registry=registry,
   ...     metric=agreement,
   ...     sampler=optuna.samplers.RandomSampler(seed=42),
   ...     max_full_evals=8,
   ...     track_stats=True,
   ... )

   >>> student = Program()

   >>> compiled = optimizer.compile(
   ...     student,
   ...     trainset=data,
   ...     valset=data,
   ... )

   >>> compiled(x=10).y
   12

   >>> optimizer.study.best_params
   {'root': 'plus_two'}

   >>> optimizer.study.best_value
   100.0

   >>> isinstance(student.add, dspy.Predict)
   True

The original student is unchanged. Every trial resolves a copy, evaluates the
whole program and records its score in native Optuna history. Default scoring
retains native DSPy's percentage scale. This example requires no task LM because
every selected implementation is deterministic Python. An unchanged native
predictor still needs the application's usual LM configuration.

Next, see :doc:`guides/composition` for hierarchical and shared choices,
:doc:`guides/search` for sampler controls, and :doc:`guides/scoring` for evaluation
cost and custom metrics.
