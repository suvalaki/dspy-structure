"""Typed scores and recorded native attempts; no custom latency machinery."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dspy_structure_cookbook_hotpotqa.data import DataIdentity
from dspy_structure_cookbook_hotpotqa.error_policy import ExampleFailure, FailurePolicyDescription
from dspy_structure_cookbook_hotpotqa.objective_reporting import ObjectiveReportingDescription, ObjectiveSummary
from dspy_structure_cookbook_hotpotqa.portfolio import PROTOCOL

Percent = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]


class Report(BaseModel):
    """Reject unknown fields and nonfinite metrics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class EvaluationReport(Report):
    """Official answer/support metrics plus observable output validity."""

    examples: int
    valid_predictions: int
    objective_summary: ObjectiveSummary | None = None
    failed_examples: int = 0
    failures: tuple[ExampleFailure, ...] = ()
    answer_f1: Percent
    answer_em: Percent
    supporting_f1: Percent
    supporting_em: Percent
    joint_f1: Percent
    joint_em: Percent


class AttemptReport(Report):
    """A native terminal trial; failed attempts remain in the trial budget."""

    number: int
    state: Literal["COMPLETE", "FAIL", "PRUNED"]
    architecture: str | None = None
    configuration: dict[str, str] = Field(default_factory=dict)
    score: Percent | None = None
    incumbent: Percent | None = None
    evaluation: EvaluationReport | None = None


class OptimizationReport(Report):
    """One policy/seed search and separate assessment of its actual winner."""

    seed: int
    sampler: Literal["random", "tpe", "decision"]
    order: int
    attempts: list[AttemptReport] = Field(default_factory=list)
    best_architecture: str | None = None
    best_score: Percent | None = None
    heldout: EvaluationReport | None = None
    error_type: str | None = None


class StudyReport(Report):
    """A new experiment, never a rewrite of existing study records."""

    protocol: str = PROTOCOL
    status: Literal["running", "completed", "failed"] = "running"
    settings: dict[str, JsonValue]
    error_policy: FailurePolicyDescription | None = None
    objective_reporting: ObjectiveReportingDescription | None = None
    seeds: tuple[int, ...]
    trial_limit: int
    portfolio_sha256: str
    architecture_count: int = 192
    data: dict[int, DataIdentity] = Field(default_factory=dict)
    runs: list[OptimizationReport] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    error_type: str | None = None
