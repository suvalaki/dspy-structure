Decision ensemble API
=====================

These explicit strategies live in ``dspy_structure.ensemble``. The four
top-level core exports remain unchanged. See :doc:`../guides/decision_ensemble`
for the probability formulas, assumptions, costs and complete offline example.
Synchronous execution uses native ``dspy.Ensemble(size=None)`` to run all members
and collect outputs; the specialized predictor then aligns IDs and pools them.
The empty dispatcher is compiled once at predictor construction, copied through
native ``Module.deepcopy`` and bound to prepared members per call. There is no
optimizer compilation inside ``forward``. The async path awaits native member
calls sequentially because upstream Ensemble has no async forward method. The
temporary bound callables are not a separately prompt-optimized program graph.

.. autoclass:: dspy_structure.ensemble.EnsembleDecisionPredictor
   :members: from_predictor, forward

.. autoclass:: dspy_structure.ensemble.EnsembleDecisionSampler

.. autoclass:: dspy_structure.ensemble.RandomPermutations
   :members:

.. autoclass:: dspy_structure.ensemble.BalancedPermutations
   :members:

.. autoclass:: dspy_structure.ensemble.MeanProbability
   :members:

.. autoclass:: dspy_structure.ensemble.MeanLogProbability
   :members:

.. autoclass:: dspy_structure.ensemble.PermutationStrategy
   :members: __call__

.. autoclass:: dspy_structure.ensemble.AggregationStrategy
   :members: __call__
