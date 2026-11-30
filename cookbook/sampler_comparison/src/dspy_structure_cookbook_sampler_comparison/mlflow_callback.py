"""Ordinary MLflow logging at the comparison runner's lifecycle stages."""

import json
from collections.abc import Mapping

import mlflow
import optuna
from mlflow.tracking import MlflowClient

from dspy_structure_cookbook_sampler_comparison.callbacks import RunContext, RunnerCallback
from dspy_structure_cookbook_sampler_comparison.reporting import HeldoutReport, RunReport, TrialTrace


class MLflowCallback(RunnerCallback):
    """Log flat trial, assessment and optimization records.

    The runner configures the experiment and DSPy autologging. This callback
    owns only the runs it opens. Every record has sampler/seed/order parameters,
    and trial records also have trial_number. There are no MLflow parent tags.
    Native active-run scopes still let other callbacks log into the trial,
    assessment or optimization record until the corresponding end hook returns.
    """

    def __init__(self, experiment_id: str):
        self.experiment_id = experiment_id
        self._client = MlflowClient()
        self._summary: str | None = None
        self._stage: str | None = None

    def on_run_start(self, context: RunContext) -> None:
        if self._summary is not None:
            raise RuntimeError("MLflow callback already owns an optimization run")
        self._summary = self._open(context, "optimization")
        self._identity(context)
        mlflow.log_dict(dict(context.conditions), "conditions.json")

    def on_trial_start(self, context: RunContext, trial: optuna.Trial) -> None:
        self._stage = self._open(context, "selection", trial.number)
        self._identity(context, trial.number)
        trial.set_user_attr("mlflow_run_id", self._stage)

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
            self._finish_stage(status)

    def on_assessment_start(self, context: RunContext, best_params: Mapping[str, str], best_score: float) -> None:
        self._stage = self._open(context, "heldout")
        self._identity(context)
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
            self._finish_stage(status)

    def on_run_end(self, context: RunContext, result: RunReport) -> None:
        if self._summary is None:
            return
        status = "FAILED" if result.error_type is not None else "FINISHED"
        try:
            self._finish_stage(status)
            tags = {"termination": result.termination}
            if result.reached_target is not None:
                tags["reached_target"] = str(result.reached_target)
            mlflow.set_tags(tags)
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
            self._end_owned(self._summary, status)
            self._summary = None

    def _open(self, context: RunContext, phase: str, trial_number: int | None = None) -> str:
        # Creating a record directly adds no parent tag. Activating that existing
        # record uses MLflow's native stack without ending any caller-owned run.
        suffix = f"-{trial_number}" if trial_number is not None else ""
        run = self._client.create_run(
            self.experiment_id,
            run_name=f"{context.policy}-seed{context.seed}-{phase}{suffix}",
            tags={"phase": phase},
        )
        try:
            mlflow.start_run(run_id=run.info.run_id, nested=True)
        except BaseException:
            self._client.set_terminated(run.info.run_id, status="FAILED")
            raise
        return run.info.run_id

    @staticmethod
    def _identity(context: RunContext, trial_number: int | None = None) -> None:
        params = {"sampler": context.policy, "seed": context.seed, "order": context.order}
        if trial_number is not None:
            params["trial_number"] = trial_number
        mlflow.log_params(params, synchronous=True)

    def _finish_stage(self, status: str) -> None:
        if self._stage is not None:
            self._end_owned(self._stage, status)
            self._stage = None

    @staticmethod
    def _end_owned(run_id: str, status: str) -> None:
        active = mlflow.active_run()
        if active is None or active.info.run_id != run_id:
            raise RuntimeError("MLflow run nesting changed outside its callback")
        mlflow.end_run(status=status)
