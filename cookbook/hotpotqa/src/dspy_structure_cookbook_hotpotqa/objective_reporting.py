"""Generic conditional reporting from existing per-example objective results."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

import dspy
from pydantic import BaseModel, ConfigDict, Field

from dspy_structure_cookbook_hotpotqa.error_policy import FailedPrediction


@dataclass(frozen=True)
class ObjectiveObservation:
    """Transient, read-only reducer inputs; never retained in reports."""

    example: dspy.Example
    prediction: dspy.Prediction
    score: float


def mean_score(observations: Sequence[ObjectiveObservation]) -> float:
    """Average the original metric values, including assigned failure penalties."""
    return fmean(item.score for item in observations)


class ObjectiveSummary(BaseModel):
    """Numeric summaries with explicit support; no fabricated empty-set score."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    value: float | None
    conditional_value: float | None
    examples: int = Field(ge=0)
    successful_examples: int = Field(ge=0)


class ObjectiveReportingDescription(BaseModel):
    """Identity and output scale of the explicitly configured report reducer."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    aggregate: str
    scale: float = Field(gt=0)


@dataclass(frozen=True)
class ConditionalObjective:
    """Report an objective conditional on no handled task exception.

    Reducers must be deterministic, read-only functions of existing observations;
    they perform no inference. Raw examples/predictions permit non-mean metrics.
    Scale converts output units explicitly; negative objective values are valid.
    Ordinary wrong answers and invalid citations remain in the conditional set.
    This reporting strategy never replaces the optimizer's actual objective.
    """

    aggregate: Callable[[Sequence[ObjectiveObservation]], float] = mean_score
    scale: float = 1.0

    def __post_init__(self):
        if not callable(self.aggregate):
            raise TypeError("aggregate must be a callable observation reducer")
        if (
            isinstance(self.scale, bool)
            or not isinstance(self.scale, (int, float))
            or not 0 < self.scale
            or not math.isfinite(self.scale)
        ):
            raise ValueError("scale must be positive and finite")

    def describe(self) -> ObjectiveReportingDescription:
        source = self.aggregate if hasattr(self.aggregate, "__qualname__") else type(self.aggregate)
        return ObjectiveReportingDescription(aggregate=f"{source.__module__}.{source.__qualname__}", scale=self.scale)

    def __call__(self, observations: Sequence[ObjectiveObservation]) -> ObjectiveSummary:
        rows = tuple(observations)
        successful = tuple(item for item in rows if not isinstance(item.prediction, FailedPrediction))
        value = float(self.aggregate(rows)) * self.scale if rows else None
        conditional = (
            value
            if len(successful) == len(rows)
            else float(self.aggregate(successful)) * self.scale
            if successful
            else None
        )
        return ObjectiveSummary(
            value=value, conditional_value=conditional, examples=len(rows), successful_examples=len(successful)
        )
