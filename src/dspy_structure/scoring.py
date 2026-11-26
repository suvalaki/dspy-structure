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
    """A finite scalar maximization objective and JSON-compatible observations."""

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
    """

    trainset: Sequence[dspy.Example]
    valset: Sequence[dspy.Example]
    selections: Mapping[str, str] = field(default_factory=dict)
    occurrences: Mapping[str, str] = field(default_factory=dict)
    budget: Reservation | None = None


class ScoringStrategy(Protocol):
    """Declare a positive cost upper bound, then score through the common budget."""

    def estimate_metric_calls(self, context: EvaluationContext) -> int:
        """Return a conservative positive upper bound for the next full score."""
        ...

    def score(self, program: dspy.Module, context: EvaluationContext) -> ScoringResult:
        """Score a resolved program without invoking an optimizer or sampler."""
        ...


class ProgramScoring:
    """Delegate whole-program scoring to ``dspy.Evaluate`` without rescaling.

    Args:
        metric: A native DSPy metric, called as ``metric(example, prediction)``.
        num_threads: Native evaluator example-level concurrency, if specified.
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
        """Return one invocation per validation example."""
        if not context.valset:
            raise ValueError("valset must contain at least one example")
        return len(context.valset)

    def score(self, program: dspy.Module, context: EvaluationContext) -> ScoringResult:
        """Evaluate the fixed full validation set with native error semantics."""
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
