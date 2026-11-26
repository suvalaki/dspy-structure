Compilation and reconstruction
==============================

.. autoclass:: dspy_structure.StructuralOptimizer
   :members: compile, reconstruct

Training data is optional when validation data is provided. An optimizer binds
one frozen portfolio to its study and uses it for subsequent compilation and
replay; a new optimizer validates current registrations when resuming a study.
``resolve_program`` materializes selections without constructing an optimizer.

.. autoexception:: dspy_structure.optimizer.CompilationError

.. autoexception:: dspy_structure.ContractError

.. autoexception:: dspy_structure.LegacyAPIWarning

Automatic mode uses native predictor/placeholder signatures and concrete
``TypedModule[Signature]`` declarations for composites. Unknown active contracts
raise ``ContractError`` with ``path`` and ``reason`` before evaluation. Optional
``fixed`` boundaries protect a module or atomic subtree, and discarded interiors
do not require inference. ``auto_discover=False`` retains explicit-only controls.

Composite signature attributes, Annotated contracts and source forwarding are
deprecated compatibility routes. They emit ``LegacyAPIWarning`` and are described
only in :doc:`../guides/migration`; canonical programs do not load that machinery.

.. autoexception:: dspy_structure.resolver.ArchitectureExpansionError

.. autoexception:: dspy_structure.choice.UnresolvedModuleChoiceError
