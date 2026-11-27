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

.. autofunction:: dspy_structure.register

``init_args``/``init_kwargs`` bind required constructor arguments into a lazy
standard partial factory. The decorated class itself is unchanged, and only
selected alternatives are constructed. Configuration is fixed per registration;
explicit factories/prototypes remain supported. See :doc:`../guides/composition`.

.. autofunction:: dspy_structure.get_default_registry

.. autofunction:: dspy_structure.fixed

.. autofunction:: dspy_structure.configure

.. autofunction:: dspy_structure.constructor_defaults

.. autofunction:: dspy_structure.registry_scope

This attaches constructor settings to an existing native module and returns the
same instance. Automatic discovery retains the ordinary signature contract and
chooses from the same registry. See :doc:`../guides/composition` for two native
predictors with independent constructor settings and no explicit placeholder.

.. autofunction:: dspy_structure.resolve_program

.. autoclass:: dspy_structure.ComponentRegistry
   :members: register, register_module, find, get, snapshot, clear, components

.. autoclass:: dspy_structure.ComponentSpec
   :members: instantiate

.. autoclass:: dspy_structure.ModuleChoice
   :members: forward

.. autoclass:: dspy_structure.registry.RegistrySnapshot
   :members: find, get
