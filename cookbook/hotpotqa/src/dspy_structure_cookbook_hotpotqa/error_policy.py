"""Explicit task-only failure scoring, without retries or response repair."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import dspy
from pydantic import BaseModel, ConfigDict, Field


class FailurePolicyDescription(BaseModel):
    """Serializable experiment condition, separate from model settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    exceptions: tuple[str, ...]
    score: float = Field(ge=0, le=1, allow_inf_nan=False)


class ExampleFailure(BaseModel):
    """A failed task execution retained in the evaluation denominator."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    index: int = Field(ge=0)
    example_id: str | None = None
    exception_type: str
    message: str
    score: float = Field(ge=0, le=1, allow_inf_nan=False)


class FailedPrediction(dspy.Prediction):
    """A typed failed outcome, never a repaired or successful model answer."""

    failure_score: float
    exception_type: str
    error_message: str

    def __init__(self, error: Exception, score: float):
        super().__init__(
            answer="",
            supporting_facts=[],
            failure_score=score,
            exception_type=f"{type(error).__module__}.{type(error).__qualname__}",
            error_message=str(error),
        )


@dataclass(frozen=True)
class ScoreFailure:
    """Score explicitly selected task exceptions; all others propagate.

    Score uses the native fractional metric scale from zero to one. This
    strategy never retries, changes requests or catches metric/logging errors.
    """

    exceptions: tuple[type[Exception], ...]
    score: float = 0.0

    def __post_init__(self):
        if (
            not isinstance(self.exceptions, tuple)
            or not self.exceptions
            or any(not isinstance(kind, type) or not issubclass(kind, Exception) for kind in self.exceptions)
        ):
            raise TypeError("exceptions must be a nonempty tuple of Exception classes")
        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
            or not 0 <= self.score <= 1
        ):
            raise ValueError("score must be finite and between zero and one")

    def describe(self) -> FailurePolicyDescription:
        return FailurePolicyDescription(
            exceptions=tuple(f"{kind.__module__}.{kind.__qualname__}" for kind in self.exceptions), score=self.score
        )


class HandledTask(dspy.Module):
    """Evaluation-local task boundary preserving native ancestry and LM usage."""

    def __init__(self, program: dspy.Module, policy: ScoreFailure, on_handled: Callable[[Exception], None]):
        super().__init__()
        self.program, self.policy, self.on_handled = program, policy, on_handled

    def __call__(self, **inputs):
        try:
            return self.program(**inputs)
        except self.policy.exceptions as error:
            self.on_handled(error)
            return FailedPrediction(error, self.policy.score)
