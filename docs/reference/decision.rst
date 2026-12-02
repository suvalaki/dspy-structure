Decision preparation API
========================

The public helpers below live in ``dspy_structure.decision``. They compose
native DSPy decision calls; they do not add a new optimizer, request transport,
logging backend or execution engine. The package's four top-level exports remain
unchanged. See :doc:`../guides/middleware` for composition and ownership.

Typed call and evidence
-----------------------

.. automodule:: dspy_structure.decision
   :no-index:

.. autoclass:: dspy_structure.decision.DecisionCall
   :members:

.. autoclass:: dspy_structure.decision.DecisionContext
   :members:

.. autoclass:: dspy_structure.decision.DecisionEvidence
   :members:

.. autoclass:: dspy_structure.decision.DecisionMiddleware
   :members:

.. autoexception:: dspy_structure.decision.ChoicesExhaustedError

.. autoclass:: dspy_structure.decision.SignatureField
   :members:

.. autoclass:: dspy_structure.decision.ContractDescription
   :members:

.. autoclass:: dspy_structure.decision.CandidateDescription
   :members:

.. autoclass:: dspy_structure.decision.ImplementationSource
   :members:

.. autoclass:: dspy_structure.decision.ObjectiveDescription
   :members:

.. autoclass:: dspy_structure.decision.TrialRecord
   :members:

Packaged middleware
--------------------

.. autoclass:: dspy_structure.decision.ExcludeEvaluated
   :members:

.. autoclass:: dspy_structure.decision.ArchitectureContext
   :members:

.. autoclass:: dspy_structure.decision.ContractContext
   :members:

.. autoclass:: dspy_structure.decision.ObjectiveContext
   :members:

.. autoclass:: dspy_structure.decision.TrialHistory
   :members:

.. autoclass:: dspy_structure.decision.TaskContext
   :members:

.. autoclass:: dspy_structure.decision.ContractExamples
   :members:

.. autoclass:: dspy_structure.decision.TrialObservations
   :members:

.. autoclass:: dspy_structure.decision.ImplementationContext
   :members:

.. autoclass:: dspy_structure.decision.ImplementationCode
   :members:

.. autoclass:: dspy_structure.decision.SummarizeEvidence
   :members:

.. autofunction:: dspy_structure.decision.default_middleware
