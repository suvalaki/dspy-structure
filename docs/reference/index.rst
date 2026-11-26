Python API reference
====================

Import the public classes/functions from ``dspy_structure``. Signatures and descriptions
below are generated from Python docstrings. Registry and choice imports remain
independent of Optuna thanks to lazy public exports.

.. toctree::
   :maxdepth: 2

   composition
   optimization
   semantic
   scoring

The common workflow is ``TypedModule`` → ``register`` → ``compile``. Explicit
``ModuleChoice``, ``fixed`` and ``resolve_program`` share its resolver; see
:doc:`../guides/api_layers` for the supported layers. ``RegistrySnapshot`` and
``DecisionSpec`` are documented advanced metadata contracts for pure resolution
and context extensions. Internal graph visitors, discovery adapters and sampler
session plumbing remain implementation details. The budget reservation interface is documented for custom scorers;
applications obtain a reservation from their ``EvaluationContext``.
