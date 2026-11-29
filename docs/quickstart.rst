Start with a leaf that needs no constructor settings
=====================================================

Begin with one responsibility: say which existing implementations satisfy a
runtime contract, and how to construct them. No initial student is required.
The first runnable lesson is :download:`examples/basic.py <../examples/basic.py>`.

Its native Signature describes the inputs and outputs of each execution call:

.. literalinclude:: ../examples/basic.py
   :pyobject: Transform
   :language: python

``Double`` implements that exact contract through ``TypedModule[Transform]``.
It needs no application constructor settings:

.. literalinclude:: ../examples/basic.py
   :pyobject: Double
   :language: python

Register the two pre-existing leaf classes, then attach their adapters.
Registration executes no constructor:

.. literalinclude:: ../examples/basic.py
   :pyobject: make_registry
   :language: python

.. testcode::

   import optuna
   from examples.basic import Transform, make_registry

   registry = make_registry()
   chosen = registry.build(Transform, optuna.trial.FixedTrial({"root": "double"}))
   assert chosen(x=5).y == 10
   assert [candidate.id for candidate in registry.candidates(Transform)] == ["identity", "double"]

FixedTrial makes the selected ID explicit so this first construction is easy to
inspect. The adapter creates the chosen class; its Build argument is unused for
a leaf with no children or shared dependencies. ``x=5`` is supplied later to the
ordinary execution call, not to the constructor.

``TypedModule[Transform]`` declares exact nominal I/O compatibility. It does not
describe constructor arguments, recover prior calls or prove task correctness.
The constructed object runs ordinary DSPy/Python; no registry or trial routes its
inference calls.

Run the lesson without a model:

.. code-block:: powershell

   uv run --locked python -m examples.basic --budget 4

The script also supplies a native objective around dspy.Evaluate. An objective
passes Optuna's native trial to Registry.build instead of the FixedTrial above.

Continue with :doc:`guides/construction`: first supply constructor settings, then
inject selected child strategies and adapt heterogeneous constructors. After
:doc:`guides/dependencies`, :doc:`guides/search` connects those programs to the
full optimization workflow. The :doc:`EXAMPLES` page maps the stages to runnable
sources. :doc:`guides/persistence` explains replay versus retaining actual winning
state.
