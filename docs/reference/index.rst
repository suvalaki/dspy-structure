Python API reference
====================

Import the public classes from ``dspy_structure``. Signatures and descriptions
below are generated from Python docstrings. Registry and choice imports remain
independent of Optuna thanks to lazy public exports.

.. toctree::
   :maxdepth: 2

   composition
   optimization
   semantic
   scoring

Internal resolver, discovery and sampler session plumbing are implementation
details. The budget reservation interface is documented for custom scorers;
applications obtain a reservation from their ``EvaluationContext``.
