Semantic sampling and context
=============================

.. autoclass:: dspy_structure.DecisionSampler

.. autoclass:: dspy_structure.DecisionContext
   :members: with_extension, to_json, core

.. autoclass:: dspy_structure.ContextMiddleware
   :members: __call__

.. autoclass:: dspy_structure.OptunaHistoryMiddleware

.. autoclass:: dspy_structure.ProgramDescriptionMiddleware

.. autoclass:: dspy_structure.SourceCodeMiddleware

.. autoclass:: dspy_structure.middleware.ContextEnvironment

.. autoclass:: dspy_structure.middleware.StudyHistory
   :members: get_trials, best_trial
