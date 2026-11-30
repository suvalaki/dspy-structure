"""Ordinary MLflow logging at the comparison runner's lifecycle stages."""

import json
from collections.abc import Mapping

import mlflow
import optuna

from dspy_structure_cookbook_sampler_comparison.callbacks import RunContext, RunnerCallback
from dspy_structure_cookbook_sampler_comparison.reporting import HeldoutReport, RunReport, TrialTrace


class MLflowCallback(RunnerCallback):
    """Log sampler runs, trial choices/scores and heldout outcomes.

    The runner configures the experiment and DSPy autologging. This callback
    owns only the runs it opens. Native DSPy tracing provides call durations;
    no clocks or new optimization logic are introduced here.
    """

    def __init__(self, experiment_id: str):
        self.experiment_id = experiment_id
        self._parent: str | None = None
        self._child: str | None = None

    def on_run_start(self, context: RunContext) -> None:
        if self._parent is not None:
            raise RuntimeError("MLflow callback already owns an optimization run")
        run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=f"{context.policy}-seed{context.seed}",
            nested=True,
            tags={"sampler": context.policy, "seed": str(context.seed), "phase": "optimization"},
        )
        self._parent = run.info.run_id
        mlflow.log_params({"sampler": context.policy, "seed": context.seed, "order": context.order}, synchronous=True)
        mlflow.log_dict(dict(context.conditions), "conditions.json")

    def on_trial_start(self, context: RunContext, trial: optuna.Trial) -> None:
        run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=f"trial-{trial.number}",
            nested=True,
            tags={"phase": "selection", "trial_number": str(trial.number)},
        )
        self._child = run.info.run_id
        trial.set_user_attr("mlflow_run_id", run.info.run_id)

    def on_trial_end(
        self, context: RunContext, study: optuna.Study, trial: optuna.trial.FrozenTrial, result: TrialTrace
    ) -> None:
        status = {
            optuna.trial.TrialState.COMPLETE: "FINISHED",
            optuna.trial.TrialState.PRUNED: "KILLED",
        }.get(trial.state, "FAILED")
        try:
            # Optuna paths contain ':', which MLflow rejects in parameter keys
            # on Windows. One JSON value preserves the exact native mapping.
            mlflow.log_param("choices", json.dumps(result.params, sort_keys=True), synchronous=True)
            mlflow.set_tags({"optuna_state": result.state, "optuna_study": study.study_name})
            metrics = {"trials_attempted": result.number + 1}
            if result.score is not None:
                metrics["validation_accuracy"] = result.score
            if result.incumbent is not None:
                metrics["best_validation_accuracy"] = result.incumbent
            mlflow.log_metrics(metrics, synchronous=True)
            mlflow.log_dict(result.model_dump(mode="json"), "trial.json")
        except BaseException:
            status = "FAILED"
            raise
        finally:
            self._finish_child(status)

    def on_assessment_start(self, context: RunContext, best_params: Mapping[str, str], best_score: float) -> None:
        run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name="heldout-assessment",
            nested=True,
            tags={"phase": "heldout"},
        )
        self._child = run.info.run_id
        mlflow.log_param("choices", json.dumps(dict(best_params), sort_keys=True), synchronous=True)
        mlflow.log_metric("selection_best_accuracy", best_score, synchronous=True)

    def on_assessment_end(self, context: RunContext, result: HeldoutReport) -> None:
        status = "FAILED" if result.error_type is not None else "FINISHED"
        try:
            if result.score is not None:
                mlflow.log_metric("heldout_accuracy", result.score, synchronous=True)
            mlflow.log_dict(result.model_dump(mode="json"), "assessment.json")
        except BaseException:
            status = "FAILED"
            raise
        finally:
            self._finish_child(status)

    def on_run_end(self, context: RunContext, result: RunReport) -> None:
        if self._parent is None:
            return
        status = "FAILED" if result.error_type is not None else "FINISHED"
        try:
            self._finish_child(status)
            mlflow.set_tags({"termination": result.termination, "reached_target": str(result.reached_target)})
            metrics = {"trials_attempted": result.attempts, "completed_evaluations": result.completed_evaluations}
            for key, value in (
                ("trials_to_target", result.trials_to_target),
                ("best_validation_accuracy", result.best_score),
                ("heldout_accuracy", result.heldout.score if result.heldout else None),
            ):
                if value is not None:
                    metrics[key] = value
            mlflow.log_metrics(metrics, synchronous=True)
            mlflow.log_dict(result.model_dump(mode="json"), "optimization.json")
        except BaseException:
            status = "FAILED"
            raise
        finally:
            self._end_owned(self._parent, status)
            self._parent = None

    def _finish_child(self, status: str) -> None:
        if self._child is not None:
            self._end_owned(self._child, status)
            self._child = None

    @staticmethod
    def _end_owned(run_id: str, status: str) -> None:
        active = mlflow.active_run()
        if active is None or active.info.run_id != run_id:
            raise RuntimeError("MLflow run nesting changed outside its callback")
        mlflow.end_run(status=status)
