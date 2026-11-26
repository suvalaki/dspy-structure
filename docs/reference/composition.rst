Typed composites, registration and explicit choices
===================================================

.. autoclass:: dspy_structure.TypedModule

``TypedModule[Signature]`` is the primary composite declaration. Its constructor
is inherited from native ``dspy.Module``: ``callbacks=None`` optionally accepts
native DSPy callbacks. Concrete subclasses implement ordinary ``forward`` and
may expose their own arguments while forwarding callbacks to ``super``. There
is no generated predictor, signature class, execution wrapper or custom
serialization format. See :doc:`../guides/composition` for generic inheritance,
nominal identity, conditional children, errors and the runnable typed example.

.. autoclass:: dspy_structure.ComponentRegistry
   :members: register, register_module, find, get, snapshot, components

.. autoclass:: dspy_structure.ComponentSpec
   :members: instantiate

.. autoclass:: dspy_structure.ModuleChoice
   :members: forward
