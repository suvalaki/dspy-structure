"""Application callbacks composed with ordinary Python context managers."""

import csv
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import dspy
from dspy.evaluate import EvaluationResult

from dspy_structure_cookbook_hotpotqa.objective_reporting import (
    ConditionalObjective,
    ObjectiveObservation,
    ObjectiveSummary,
)
from dspy_structure_cookbook_hotpotqa.portfolio import PROTOCOL
from dspy_structure_cookbook_hotpotqa.reporting import (
    AttemptReport,
    EvaluationReport,
    OptimizationReport,
    Report,
    StudyReport,
)


@dataclass(frozen=True)
class Context:
    """Logging stage identity; seed is a parameter, never a nesting level."""

    kind: Literal["study", "optimization", "trial", "heldout"]
    output: Path
    seed: int | None = None
    sampler: str | None = None
    trial_number: int | None = None


Evaluation = Callable[[dspy.Module, Sequence[dspy.Example]], EvaluationResult]


def _failure_modality(exception_type: str) -> str:
    """Keep native parse errors readable and other exception identities distinct."""
    if exception_type == "dspy.utils.exceptions.AdapterParseError":
        return "adapter_parse_error"
    if len(exception_type) <= 150 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", exception_type):
        return exception_type
    # MLflow metric names disallow characters such as <locals>. Retain the
    # exact original type in failure_types instead of lossy sanitization.
    return "exception_" + hashlib.sha256(exception_type.encode()).hexdigest()


def _log_failure_metrics(evaluations: Sequence[EvaluationReport], prefix: str = "") -> set[str]:
    """Aggregate actual evaluations by total examples, never by mean of rates."""
    import mlflow

    examples = sum(item.examples for item in evaluations)
    failed = sum(item.failed_examples for item in evaluations)
    counts: Counter[str] = Counter({"adapter_parse_error": 0})
    types: dict[str, set[str]] = {}
    for evaluation in evaluations:
        for failure in evaluation.failures:
            label = _failure_modality(failure.exception_type)
            counts[label] += 1
            types.setdefault(label, set()).add(failure.exception_type)
    metrics = {prefix + "evaluated_examples": examples, prefix + "failure_count": failed}
    metrics.update({prefix + "failure_count." + label: count for label, count in counts.items()})
    if examples:
        metrics[prefix + "failure_rate"] = failed / examples
        metrics.update({prefix + "failure_rate." + label: count / examples for label, count in counts.items()})
    mlflow.log_metrics(metrics)
    mlflow.set_tags(
        {
            prefix + "failure_modalities": json.dumps(sorted(types)),
            prefix + "failure_types": json.dumps({key: sorted(value) for key, value in sorted(types.items())}),
        }
    )
    return set(types)


def _log_search_failures(runs: Sequence[OptimizationReport], prefix: str = "") -> set[str]:
    """Keep selection and heldout denominators separate, including partial runs."""
    selection = [attempt.evaluation for run in runs for attempt in run.attempts if attempt.evaluation is not None]
    heldout = [run.heldout for run in runs if run.heldout is not None]
    return _log_failure_metrics(selection, prefix + "selection.") | _log_failure_metrics(heldout, prefix + "heldout.")


def _log_objective_metrics(summary: ObjectiveSummary | None, prefix: str = "") -> None:
    """Log real numeric metrics only, retaining support and undefined cases."""
    if summary is None:
        return
    import mlflow

    metrics: dict[str, float] = {
        prefix + "objective_examples": summary.examples,
        prefix + "conditional_objective_examples": summary.successful_examples,
    }
    if summary.value is not None:
        metrics[prefix + "objective"] = summary.value
    if summary.conditional_value is not None:
        metrics[prefix + "conditional_objective"] = summary.conditional_value
    mlflow.log_metrics(metrics)


class Callback:
    """Observe a scoped stage and its typed outcome; callbacks perform no search."""

    def scope(self, context: Context):
        return nullcontext()

    def record(self, context: Context, report: Report) -> None:
        """Record a completed stage (study records also include partial failures)."""

    def evaluation(self, context: Context, evaluator: Evaluation) -> Evaluation:
        """Optionally observe an evaluation, preserving its ordered predictions."""
        return evaluator


class StudyArtifactsCallback(Callback):
    """Explicitly enabled terminal best-score step plots and recorded curve CSV."""

    def record(self, context: Context, report: Report) -> None:
        if not isinstance(report, StudyReport):
            return
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        context.output.mkdir(parents=True, exist_ok=True)
        curves = context.output / "curves.csv"
        with curves.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sampler", "seed", "attempt", "score", "best_score", "state"))
            for run in report.runs:
                for trial in run.attempts:
                    writer.writerow(
                        (run.sampler, run.seed, trial.number + 1, trial.score, trial.incumbent, trial.state)
                    )
        seeds = report.seeds
        figure = Figure(figsize=(max(6, min(len(seeds), 4) * 4), 3 * ((len(seeds) + 3) // 4)))
        FigureCanvasAgg(figure)
        for index, seed in enumerate(seeds):
            axis = figure.add_subplot((len(seeds) + 3) // 4, min(len(seeds), 4), index + 1)
            for run in report.runs:
                if run.seed == seed:
                    axis.step(
                        [t.number + 1 for t in run.attempts],
                        [t.incumbent for t in run.attempts],
                        where="post",
                        label=run.sampler,
                    )
            axis.set(title=f"Seed {seed}", xlabel="Attempted trial", ylabel="Best answer F1 (%)", ylim=(0, 100))
            if axis.lines:
                axis.legend()
        figure.tight_layout()
        paths = [curves]
        for extension in ("png", "svg"):
            path = context.output / f"seed_panels.{extension}"
            figure.savefig(path)
            paths.append(path)
        figure = Figure(figsize=(7, 4))
        FigureCanvasAgg(figure)
        axis = figure.add_subplot()
        aggregate = context.output / "aggregate_curves.csv"
        with aggregate.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sampler", "attempt", "planned_seeds", "scored_seeds", "mean_best_score"))
            for policy in ("random", "tpe", "decision"):
                xs, ys = [], []
                for attempt in range(report.trial_limit):
                    values = [
                        run.attempts[attempt].incumbent
                        for run in report.runs
                        if run.sampler == policy
                        and len(run.attempts) > attempt
                        and run.attempts[attempt].incumbent is not None
                    ]
                    scored = [value for value in values if value is not None]
                    mean = sum(scored) / len(scored) if scored else None
                    writer.writerow((policy, attempt + 1, len(seeds), len(values), mean))
                    if mean is not None:
                        xs.append(attempt + 1)
                        ys.append(mean)
                if xs:
                    axis.step(xs, ys, where="post", label=policy)
        axis.set(
            xlabel="Attempted trial",
            ylabel="Mean best answer F1 (%)",
            ylim=(0, 100),
            title=f"{report.status}: available seed means",
        )
        if axis.lines:
            axis.legend()
        figure.tight_layout()
        paths.append(aggregate)
        for extension in ("png", "svg"):
            path = context.output / f"aggregate_best_score.{extension}"
            figure.savefig(path)
            paths.append(path)
        report.artifacts = [path.name for path in paths]


class MLflowCallback(Callback):
    """Native runs and metrics; DSPy itself supplies decision traces."""

    def __init__(self, tracking_uri: str, experiment_name: str, *, objective: ConditionalObjective | None = None):
        self.tracking_uri, self.experiment_name = tracking_uri, experiment_name
        self.objective = objective
        self.parent: str | None = None
        self._experiment_id: str | None = None

    def evaluation(self, context: Context, evaluator: Evaluation) -> Evaluation:
        strategy = self.objective
        if strategy is None or context.kind not in {"trial", "heldout"}:
            return evaluator

        def summarize(program: dspy.Module, examples: Sequence[dspy.Example]) -> EvaluationResult:
            result = evaluator(program, examples)
            result.objective_summary = strategy(
                tuple(
                    ObjectiveObservation(example, prediction, float(score))
                    for example, prediction, score in result.results
                )
            )
            return result

        return summarize

    @contextmanager
    def scope(self, context: Context) -> Generator[None]:
        import mlflow
        import optuna

        study_scope = context.kind == "study"
        if study_scope and self.parent is not None:
            raise RuntimeError("MLflow callback already owns a study")
        if not study_scope and (self.parent is None or self._experiment_id is None):
            raise RuntimeError("MLflow child scope requires an active study")
        previous_uri = mlflow.get_tracking_uri()
        client = mlflow.MlflowClient(tracking_uri=self.tracking_uri)
        run_id: str | None = None
        error: BaseException | None = None
        previous_run_id: str | None = None
        try:
            if study_scope:
                # Native start_run otherwise resumes MLFLOW_RUN_ID even with
                # an explicit experiment. Never reuse an ambient historical run.
                previous_run_id = os.environ.pop("MLFLOW_RUN_ID", None)
                mlflow.set_tracking_uri(self.tracking_uri)
                # Explicit experiment IDs avoid changing the caller's fluent
                # experiment selection or its environment/trace destination.
                experiment = client.get_experiment_by_name(self.experiment_name)
                self._experiment_id = (
                    experiment.experiment_id
                    if experiment is not None
                    else client.create_experiment(self.experiment_name)
                )
            tags = {"record_type": context.kind, "protocol": PROTOCOL}
            if not study_scope:
                tags["mlflow.parentRunId"] = self.parent
            name = (
                "HotpotQA study"
                if study_scope
                else f"{context.sampler}-seed{context.seed}-{context.kind}"
                + (f"-{context.trial_number}" if context.trial_number is not None else "")
            )
            # Native start_run accepts an explicit experiment without changing
            # the caller's selected experiment. It initially infers a parent
            # from the active stack; correct only this newly owned record before
            # logging anything or yielding to task/decision inference.
            run = mlflow.start_run(
                experiment_id=self._experiment_id, run_name=name, nested=True, tags=tags, log_system_metrics=False
            )
            run_id = run.info.run_id
            if study_scope:
                if "mlflow.parentRunId" in run.data.tags:
                    client.delete_tag(run_id, "mlflow.parentRunId")
                self.parent = run_id
            else:
                client.set_tag(run_id, "mlflow.parentRunId", self.parent)
                mlflow.log_params({"sampler": context.sampler, "seed": context.seed}, synchronous=True)
                if context.trial_number is not None:
                    mlflow.log_param("trial_number", context.trial_number, synchronous=True)
            yield
        except BaseException as failure:
            error = failure
            if run_id is not None:
                try:
                    for key, value in {
                        "failure_modality": "pruned"
                        if isinstance(failure, optuna.TrialPruned)
                        else "unhandled_exception",
                        "error_type": f"{type(failure).__module__}.{type(failure).__qualname__}",
                    }.items():
                        client.set_tag(run_id, key, value)
                except Exception as logging_error:
                    failure.add_note(f"Failure tagging also failed: {type(logging_error).__name__}")
            raise
        finally:
            pending = error
            status = (
                "KILLED" if isinstance(error, optuna.TrialPruned) else "FAILED" if error is not None else "FINISHED"
            )
            try:
                if run_id is not None:
                    active = mlflow.active_run()
                    if active is None or active.info.run_id != run_id:
                        raise RuntimeError("MLflow run nesting changed outside its callback")
                    mlflow.end_run(status=status)
            except BaseException as failure:
                if pending is None:
                    pending = failure
                else:
                    pending.add_note(f"MLflow stage cleanup also failed ({type(failure).__name__}).")
            finally:
                if study_scope:
                    self.parent, self._experiment_id = None, None
                    if previous_run_id is None:
                        os.environ.pop("MLFLOW_RUN_ID", None)
                    else:
                        os.environ["MLFLOW_RUN_ID"] = previous_run_id
                    try:
                        mlflow.set_tracking_uri(previous_uri)
                    except BaseException as failure:
                        if pending is None:
                            pending = failure
                        else:
                            pending.add_note(f"MLflow tracking restoration also failed ({type(failure).__name__}).")
            if pending is not None and error is None:
                raise pending

    def record(self, context: Context, report: Report) -> None:
        import mlflow

        mlflow.log_dict(report.model_dump(mode="json"), f"{context.kind}.json")
        if isinstance(report, AttemptReport):
            mlflow.log_param("architecture", report.architecture or "unselected")
            mlflow.log_dict(report.configuration, "configuration.json")
            mlflow.set_tag("optuna_state", report.state)
            for name, value in (("answer_f1", report.score), ("best_answer_f1", report.incumbent)):
                if value is not None:
                    mlflow.log_metric(name, value)
            if report.evaluation is not None:
                mlflow.log_metrics(report.evaluation.model_dump(exclude={"failures", "objective_summary"}))
            _log_failure_metrics((report.evaluation,) if report.evaluation is not None else ())
            _log_objective_metrics(report.evaluation.objective_summary if report.evaluation is not None else None)
        elif isinstance(report, EvaluationReport):
            mlflow.log_metrics(report.model_dump(exclude={"failures", "objective_summary"}))
            _log_failure_metrics((report,))
            _log_objective_metrics(report.objective_summary)
        elif isinstance(report, OptimizationReport):
            mlflow.log_param("best_architecture", report.best_architecture or "none")
            mlflow.log_metric("attempts", len(report.attempts))
            if report.best_score is not None:
                mlflow.log_metric("best_answer_f1", report.best_score)
            if report.heldout is not None:
                mlflow.log_metrics(
                    {
                        "heldout_" + key: value
                        for key, value in report.heldout.model_dump(exclude={"failures", "objective_summary"}).items()
                    }
                )
            winner = next(
                (
                    attempt
                    for attempt in report.attempts
                    if attempt.state == "COMPLETE"
                    and attempt.score == report.best_score
                    and attempt.architecture == report.best_architecture
                ),
                None,
            )
            _log_objective_metrics(
                winner.evaluation.objective_summary if winner is not None and winner.evaluation is not None else None,
                "best_",
            )
            _log_objective_metrics(report.heldout.objective_summary if report.heldout is not None else None, "heldout_")
            modalities = _log_search_failures((report,))
            mlflow.set_tag("failure_modalities", json.dumps(sorted(modalities)))
        elif isinstance(report, StudyReport):
            modalities = _log_search_failures(report.runs)
            mlflow.set_tag("failure_modalities", json.dumps(sorted(modalities)))
            for sampler in ("random", "tpe", "decision"):
                _log_search_failures([run for run in report.runs if run.sampler == sampler], sampler + ".")
            mlflow.set_tag("status", report.status)
            if report.objective_reporting is not None:
                mlflow.log_param("objective_aggregate", report.objective_reporting.aggregate)
                mlflow.log_param("objective_scale", report.objective_reporting.scale)
            mlflow.log_param("error_policy", "score_failure" if report.error_policy is not None else "propagate")
            if report.error_policy is not None:
                mlflow.log_param("failure_score", report.error_policy.score)
                mlflow.log_param("handled_exceptions", ",".join(report.error_policy.exceptions))
            mlflow.log_params(
                {
                    "architecture_count": report.architecture_count,
                    "planned_seeds": len(report.seeds),
                    "trials_per_sampler": report.trial_limit,
                }
            )
            for name in report.artifacts:
                mlflow.log_artifact(str(context.output / name), artifact_path="sampler-comparison")
