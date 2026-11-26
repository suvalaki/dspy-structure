"""Whole-program native DSPy evaluation and its custom scoring contract."""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Protocol

import dspy

from dspy_structure.budget import BudgetContractError, Reservation


@dataclass(frozen=True)
class ScoringResult:
    """Store a finite maximization objective and empirical observations.

    Args:
        objective: Finite real scalar; larger values are better. Native
            ``ProgramScoring`` uses DSPy's percentage scale. A custom strategy
            may use another consistent scale within its study.
        observations: JSON-compatible mapping recorded on the native Optuna
            trial as ``scoring_observations``. Nested values are copied through
            JSON encoding; objects, sets and non-finite numbers are rejected.

    Attributes:
        objective: Validated objective converted to a Python float.
        observations: Copied JSON-compatible observations. These describe the
            whole scored program; they do not establish component-level credit.

    Raises:
        ValueError: The objective is non-real, boolean or non-finite, or the
            observations cannot be encoded as a JSON mapping.
    """

    objective: float
    observations: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.objective, bool) or not isinstance(self.objective, Real):
            raise ValueError("objective must be a finite scalar number")
        value = float(self.objective)
        if not math.isfinite(value):
            raise ValueError("objective must be finite")
        if not isinstance(self.observations, Mapping):
            raise ValueError("observations must be a JSON-compatible mapping")
        try:
            observations = json.loads(json.dumps(dict(self.observations), allow_nan=False))
        except (TypeError, ValueError):
            raise ValueError("observations must be JSON-compatible")
        object.__setattr__(self, "objective", value)
        object.__setattr__(self, "observations", observations)


@dataclass(frozen=True)
class EvaluationContext:
    """Fixed evaluation data, active architecture, and the metric reservation.

    ``budget`` is unset while estimating cost and set during scoring. Custom
    scorers must wrap every metric with ``context.budget.wrap(metric)`` or call
    ``consume`` immediately before each invocation. A full-evaluation budget
    unit is ``len(valset)`` calls even for a custom strategy.

    Args:
        trainset: Caller-supplied training examples, available to custom scorers.
            If ``compile`` supplies only valset, that same dataset is exposed here.
        valset: Fixed nonempty selection dataset. If ``compile`` supplies only
            trainset, that same dataset is exposed here.
        selections: Active structural parameter names mapped to component IDs.
        occurrences: Occurrence paths mapped to structural parameter names;
            multiple paths may refer to a shared selection.
        budget: Current metric reservation, or None during cost estimation.

    The frozen dataclass does not freeze application examples or the mappings'
    nested contents. Scorers should treat the context as read-only and return
    new observations through :class:`ScoringResult`.
    """

    trainset: Sequence[dspy.Example]
    valset: Sequence[dspy.Example]
    selections: Mapping[str, str] = field(default_factory=dict)
    occurrences: Mapping[str, str] = field(default_factory=dict)
    budget: Reservation | None = None


class ScoringStrategy(Protocol):
    """Declare a cost bound and score a resolved native program.

    Implement both methods on an ordinary Python object and pass it as
    ``StructuralOptimizer(scoring=...)`` instead of supplying ``metric``.
    Cost estimation runs after structural resolution and before reservation.
    Scoring receives the reservation and must account for every metric call.
    No base-class inheritance or runtime wrapper on the deployed module is
    required. Scorers must keep their objective and evaluation conditions
    comparable across trials.
    """

    def estimate_metric_calls(self, context: EvaluationContext) -> int:
        """Declare the next complete score's conservative metric-call bound.

        Args:
            context: Evaluation data and active selections, with budget unset.

        Returns:
            Positive integer upper bound. It may depend on active selections.
            The optimizer reserves it before calling ``score`` and stops if it
            cannot fit. Unused capacity is released after scoring.
        """
        ...

    def score(self, program: dspy.Module, context: EvaluationContext) -> ScoringResult:
        """Score a resolved program through the current metric reservation.

        Args:
            program: Concrete native DSPy module for this trial.
            context: Evaluation data and active selections, with budget set.

        Returns:
            Complete finite objective and JSON-compatible observations. Return
            a ``ScoringResult``, rather than a bare number or partial score.

        Every metric invocation must use ``context.budget.wrap(metric)`` or an
        immediate ``consume`` call, including invocations that may raise. The
        optimizer cannot observe uninstrumented work. Do not invoke additional
        structural or prompt optimizers from this method.
        """
        ...


class ProgramScoring:
    """Delegate whole-program scoring to ``dspy.Evaluate`` without rescaling.

    Args:
        metric: A native DSPy metric, called as ``metric(example, prediction)``.
            Metrics may accept an optional trace argument; the wrapper preserves
            their calling convention. Native Evaluate supplies two arguments.
        num_threads: Positive example-level worker count, or None to use DSPy's
            native setting. Architecture trials remain sequential.

    Attributes:
        metric: Application metric used for every validation example.
        num_threads: Requested native evaluator concurrency.

    Raises:
        TypeError: Metric is not callable.
        ValueError: An explicit worker count is not a positive integer.

    Native failure scores and ``dspy.settings.max_errors`` remain in effect.
    Task failures before a metric starts consume no metric calls; exceptions
    raised inside the metric consume one. The scorer neither changes prompts
    nor rescales DSPy's rounded percentage result.
    """

    def __init__(self, metric: Callable[..., float], num_threads: int | None = None):
        if not callable(metric):
            raise TypeError("metric must be callable")
        if num_threads is not None and (
            isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads <= 0
        ):
            raise ValueError("num_threads must be a positive integer")
        self.metric = metric
        self.num_threads = num_threads

    def estimate_metric_calls(self, context: EvaluationContext) -> int:
        """Return the cost of one full pass over the validation set.

        Args:
            context: Fixed evaluation data; no active reservation is needed.

        Returns:
            Number of validation examples, each allowing one metric invocation.

        Raises:
            ValueError: The validation set is empty.
        """
        if not context.valset:
            raise ValueError("valset must contain at least one example")
        return len(context.valset)

    def score(self, program: dspy.Module, context: EvaluationContext) -> ScoringResult:
        """Evaluate the fixed full validation set using native DSPy semantics.

        Args:
            program: Fully resolved native DSPy module.
            context: Nonempty validation data and an active metric reservation.

        Returns:
            Native ``Evaluate(...)(program).score`` in a ``ScoringResult``.
            Default observations are empty.

        Raises:
            ValueError: The validation set is empty.
            BudgetContractError: No reservation is available or native
                evaluation caught a reservation breach.
            Exception: Native evaluation cancels after its configured error
                threshold. The optimizer records actual attempted metric calls
                and releases unused reservation capacity on this path.
        """
        self.estimate_metric_calls(context)
        if context.budget is None:
            raise BudgetContractError("Scoring requires an active metric reservation")
        evaluator = dspy.Evaluate(
            devset=list(context.valset),
            metric=context.budget.wrap(self.metric),
            num_threads=self.num_threads,
            display_progress=False,
            display_table=False,
        )
        result = evaluator(program)
        if context.budget.breached:
            raise BudgetContractError("Native evaluation caught a metric reservation breach")
        return ScoringResult(objective=result.score)
