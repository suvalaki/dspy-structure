"""Typed native trial outcomes and all-run trial-count attainment summaries.

Trials-to-target counts attempted Optuna trials, including failures and pruning.
No-hit runs keep a null target count and remain in attainment denominators.
Without a declared target, target-related claims are null and no attainment
curve is produced; quality and attempted-trial summaries remain available.
Latency and model-call tracing belong to the configured tracing integration.
"""

from collections import defaultdict
from statistics import mean, median
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Count = Annotated[int, Field(strict=True, ge=0)]
PositiveCount = Annotated[int, Field(strict=True, gt=0)]
MeanCount = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Percent = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Nonempty = Annotated[str, Field(min_length=1)]


class _ReportModel(BaseModel):
    """Reject unknown fields and nonfinite report values."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)


class TrialTrace(_ReportModel):
    """One finished native trial, including failed and pruned attempts."""

    policy: Nonempty
    seed: Count
    order: Count
    number: Count
    state: Literal["COMPLETE", "FAIL", "PRUNED"]
    params: dict[str, str] = Field(default_factory=dict)
    configuration: dict[str, str] = Field(default_factory=dict)
    score: Percent | None = None
    incumbent: Percent | None = None
    target_qualifying: bool | None = None
    cumulative_completed_evaluations: Count = 0
    error_type: Nonempty | None = None

    @model_validator(mode="after")
    def valid_completion(self):
        """Only completed trials have objective values and can reach a target."""
        if (self.state == "COMPLETE") != (self.score is not None):
            raise ValueError("only COMPLETE trials must have a score")
        if self.target_qualifying and self.state != "COMPLETE":
            raise ValueError("a qualifying target requires a scored COMPLETE trial")
        if self.cumulative_completed_evaluations > self.number + 1:
            raise ValueError("completed evaluations cannot exceed attempted trials")
        return self


class HeldoutReport(_ReportModel):
    """Independent assessment of the actual selected program."""

    score: Percent | None = None
    error_type: Nonempty | None = None


class RunReport(_ReportModel):
    """One policy/seed search with an attempted-trial budget and winner."""

    policy: Nonempty
    seed: Count
    order: Count
    target_percent: Annotated[float, Field(gt=1, le=100, allow_inf_nan=False)] | None
    trial_limit: PositiveCount
    termination: Literal["target", "attempt_limit", "catalog_exhausted", "provider_error", "programmer_error"]
    reached_target: bool | None = None
    trials_to_target: PositiveCount | None = None
    attempts: Count = 0
    completed_evaluations: Count = 0
    best_params: dict[str, str] | None = None
    best_configuration: dict[str, str] | None = None
    best_score: Percent | None = None
    trials: list[TrialTrace] = Field(default_factory=list)
    heldout: HeldoutReport | None = None
    error_type: Nonempty | None = None

    @model_validator(mode="after")
    def valid_attainment(self):
        """Keep target claims consistent with the ordered native trial records."""
        expected_reached = self.trials_to_target is not None if self.target_percent is not None else None
        if self.reached_target != expected_reached:
            raise ValueError("reached_target and trials_to_target must agree")
        if self.termination == "target" and not self.reached_target:
            raise ValueError("target termination requires target attainment")
        if self.attempts != len(self.trials) or self.attempts > self.trial_limit:
            raise ValueError("attempts must match trial records within trial_limit")
        completed = 0
        first_hit = None
        for number, trial in enumerate(self.trials):
            if (trial.policy, trial.seed, trial.order, trial.number) != (self.policy, self.seed, self.order, number):
                raise ValueError("trial identity must match its run and sequential number")
            completed += trial.state == "COMPLETE"
            if trial.cumulative_completed_evaluations != completed:
                raise ValueError("cumulative completed evaluations must match trial states")
            qualifying = (
                trial.score is not None and trial.score >= self.target_percent
                if self.target_percent is not None
                else None
            )
            if trial.target_qualifying != qualifying:
                raise ValueError("target_qualifying must match the declared target")
            if qualifying and first_hit is None:
                first_hit = number + 1
        if self.completed_evaluations != completed:
            raise ValueError("completed_evaluations must match completed trial records")
        if self.trials_to_target != first_hit:
            raise ValueError("trials_to_target must identify the first qualifying attempt")
        scored = [trial for trial in self.trials if trial.score is not None]
        scores = [trial.score for trial in self.trials if trial.score is not None]
        expected_best = max(scores) if scores else None
        if self.best_score != expected_best or (self.best_params is None) != (expected_best is None):
            raise ValueError("best score and parameters must describe a completed trial")
        if scored and not any(trial.score == self.best_score and trial.params == self.best_params for trial in scored):
            raise ValueError("best parameters must belong to a highest-scoring trial")
        if self.best_configuration is not None and not any(
            trial.score == self.best_score
            and trial.params == self.best_params
            and trial.configuration == self.best_configuration
            for trial in scored
        ):
            raise ValueError("best configuration must describe the selected completed trial")
        return self


class PolicySummary(_ReportModel):
    """All-run attainment and explicitly conditional target/quality summaries."""

    policy: Nonempty
    target_percent: Annotated[float, Field(gt=1, le=100, allow_inf_nan=False)] | None
    n_runs: PositiveCount
    n_hits: Count | None
    attainment_percent: Percent | None
    success_only_median_trials_to_target: MeanCount | None
    mean_attempts: MeanCount
    mean_completed_evaluations: MeanCount
    n_best_scored: Count
    mean_best_score_percent: Percent | None
    n_heldout_scored: Count
    mean_heldout_score_percent: Percent | None

    @model_validator(mode="after")
    def valid_denominators(self):
        """Unknown scores and no-hit runs cannot be silently imputed or dropped."""
        if max(self.n_hits or 0, self.n_best_scored, self.n_heldout_scored) > self.n_runs:
            raise ValueError("summary counts cannot exceed n_runs")
        if self.target_percent is None and (self.n_hits is not None or self.attainment_percent is not None):
            raise ValueError("targetless summaries cannot claim target attainment")
        if self.target_percent is not None and (
            self.n_hits is None or self.attainment_percent != 100 * self.n_hits / self.n_runs
        ):
            raise ValueError("attainment_percent must use every run")
        if (self.success_only_median_trials_to_target is not None) != bool(self.n_hits):
            raise ValueError("target median requires successful runs")
        if (self.mean_best_score_percent is not None) != bool(self.n_best_scored):
            raise ValueError("best-score mean requires an explicit scored denominator")
        if (self.mean_heldout_score_percent is not None) != bool(self.n_heldout_scored):
            raise ValueError("heldout mean requires an explicit scored denominator")
        return self


class AttainmentRow(_ReportModel):
    """Empirical target attainment after a given number of attempted trials."""

    policy: Nonempty
    trials: Count
    n_runs: PositiveCount
    n_hits: Count
    attainment_percent: Percent

    @model_validator(mode="after")
    def valid_denominator(self):
        """Every observed run contributes to each point in its policy's curve."""
        if self.n_hits > self.n_runs or self.attainment_percent != 100 * self.n_hits / self.n_runs:
            raise ValueError("attainment must use every run")
        if self.trials == 0 and self.n_hits:
            raise ValueError("a target cannot be reached before the first trial")
        return self


def _group_runs(runs: list[RunReport]) -> dict[str, list[RunReport]]:
    grouped = defaultdict(list)
    for run in runs:
        grouped[run.policy].append(run)
    if any(len({run.target_percent for run in group}) != 1 for group in grouped.values()):
        raise ValueError("summary runs must use the same target setting within each policy")
    return dict(sorted(grouped.items()))


def summarise_runs(runs: list[RunReport]) -> list[PolicySummary]:
    """Retain failed/no-hit runs and label success-only trial-count medians."""
    summaries = []
    for policy, group in _group_runs(runs).items():
        target = group[0].target_percent
        hits = [run.trials_to_target for run in group if run.trials_to_target is not None]
        best_scores = [run.best_score for run in group if run.best_score is not None]
        heldout_scores = [
            run.heldout.score for run in group if run.heldout is not None and run.heldout.score is not None
        ]
        summaries.append(
            PolicySummary(
                policy=policy,
                target_percent=target,
                n_runs=len(group),
                n_hits=len(hits) if target is not None else None,
                attainment_percent=100 * len(hits) / len(group) if target is not None else None,
                success_only_median_trials_to_target=median(hits) if hits else None,
                mean_attempts=mean(run.attempts for run in group),
                mean_completed_evaluations=mean(run.completed_evaluations for run in group),
                n_best_scored=len(best_scores),
                mean_best_score_percent=mean(best_scores) if best_scores else None,
                n_heldout_scored=len(heldout_scores),
                mean_heldout_score_percent=mean(heldout_scores) if heldout_scores else None,
            )
        )
    return summaries


def attainment_rows(runs: list[RunReport]) -> list[AttainmentRow]:
    """Return observed event points without turning failed/no-hit runs into hits."""
    rows = []
    for policy, group in _group_runs(runs).items():
        if group[0].target_percent is None:
            continue
        hits = [run.trials_to_target for run in group if run.trials_to_target is not None]
        endpoint = max(run.attempts for run in group)
        for trials in sorted({0, endpoint, *hits}):
            n_hits = sum(hit <= trials for hit in hits)
            rows.append(
                AttainmentRow(
                    policy=policy,
                    trials=trials,
                    n_runs=len(group),
                    n_hits=n_hits,
                    attainment_percent=100 * n_hits / len(group),
                )
            )
    return rows
