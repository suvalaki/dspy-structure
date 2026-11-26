Compilation and reconstruction
==============================

.. autoclass:: dspy_structure.StructuralOptimizer
   :members: compile, reconstruct

.. autoexception:: dspy_structure.optimizer.CompilationError

.. autoexception:: dspy_structure.StaticInferenceError

Automatic mode establishes ordinary module contracts before evaluation. It
prefers a concrete ``TypedModule[Signature]`` declaration or native/module
signature, then class-level occurrence metadata, then
``Annotated[dspy.Prediction, Signature]`` forward-return metadata. Remaining
undeclared composites must satisfy the restricted, inspectable AST forwarding
matcher. Source unavailable, unsupported bodies and contradictory inference
evidence raise ``StaticInferenceError`` with ``path`` and ``reason`` before
executing the module. See :doc:`../guides/composition` for accepted syntax and
explicit declaration alternatives.

An inferred wrapper with a registered contract becomes a choice at its own
path, including ``root``. A chosen registered implementation's root contract is
already asserted, so arbitrary implementation code is permitted there; ordinary
children still need established contracts. ``auto_discover=False`` opts out of
ordinary inference and resolves only explicit ``ModuleChoice`` placeholders.

.. autoexception:: dspy_structure.resolver.ArchitectureExpansionError

.. autoexception:: dspy_structure.choice.UnresolvedModuleChoiceError
