Scoring and metric reservations
===============================

.. autoclass:: dspy_structure.ScoringResult

.. autoclass:: dspy_structure.EvaluationContext

.. autoclass:: dspy_structure.ScoringStrategy
   :members: estimate_metric_calls, score

.. autoclass:: dspy_structure.ProgramScoring
   :members: estimate_metric_calls, score

.. autoclass:: dspy_structure.budget.MetricBudget
   :members: reserve, used, remaining

.. autoclass:: dspy_structure.budget.Reservation
   :members: consume, wrap, close, used, breached

.. autoexception:: dspy_structure.budget.BudgetExhaustedError

.. autoexception:: dspy_structure.budget.BudgetContractError
