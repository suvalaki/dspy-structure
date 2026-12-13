"""Ordinary MLflow logging at the comparison runner's lifecycle stages."""

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import dspy
import mlflow
import optuna
from dspy.utils.callback import ACTIVE_CALL_ID, BaseCallback
from mlflow.tracking import MlflowClient
from mlflow.utils.autologging_utils import get_autologging_config

from dspy_structure.decision import DecisionEvidence
from dspy_structure_cookbook_sampler_comparison.callbacks import CampaignContext, RunContext, RunnerCallback
from dspy_structure_cookbook_sampler_comparison.reporting import HeldoutReport, RunReport, TrialTrace

if TYPE_CHECKING:
    from dspy_structure_cookbook_sampler_comparison.run import CampaignReport


class MLflowCallback(RunnerCallback, BaseCallback):
    """Log trial, assessment and optimization children of one campaign study.

    The runner configures the experiment and DSPy autologging. This callback
    owns only the child runs it opens, never the supplied study parent. Every
    child has sampler/seed/order parameters, and trials also have trial_number.
    Native active-run scopes still let other callbacks log into the trial,
    assessment or optimization record until the corresponding end hook returns.
    Registered after native DSPy autologging, the same callback adds native
    session metadata to root decision/article traces without extra spans.
    """

    def __init__(self, experiment_id: str, study_run_id: str):
        if not isinstance(study_run_id, str) or not study_run_id:
            raise ValueError("study_run_id must identify the campaign's MLflow parent")
        self.experiment_id = experiment_id
        self.study_run_id = study_run_id
        self._client = MlflowClient()
        self._summary: str | None = None
        self._stage: str | None = None
        self._trace_identity: dict[str, str] | None = None
        self._session_root: str | None = None
        self._phase: str | None = None
        self._trial_number: int | None = None
        self._evaluations: dict[str, dspy.Module] = {}

    def on_run_start(self, context: RunContext) -> None:
        if self._summary is not None:
            raise RuntimeError("MLflow callback already owns an optimization run")
        self._summary = self._open(context, "optimization")
        self._trace_identity = {"sampler": context.policy, "seed": str(context.seed), "order": str(context.order)}
        self._session_root = f"{context.policy}-seed{context.seed}-order{context.order}-{self._summary}"
        self._identity(context)
        mlflow.log_dict(dict(context.conditions), "conditions.json")

    def on_trial_start(self, context: RunContext, trial: optuna.Trial) -> None:
        self._stage = self._open(context, "selection", trial.number)
        self._phase, self._trial_number = "selection", trial.number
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
            mlflow.log_param("configuration", json.dumps(result.configuration, sort_keys=True), synchronous=True)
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
        self._phase, self._trial_number = "heldout", None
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
            self._clear_trace_grouping()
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
            self._clear_trace_grouping()
            self._end_owned(self._summary, status)
            self._summary = None

    def on_campaign_end(self, context: CampaignContext, result: "CampaignReport") -> None:
        """Attach terminal native reports/metrics without discovering plot files."""
        try:
            self._log_campaign(context, result)
        except BaseException as error:
            # The native active study scope handles FAILED termination. Keep its
            # descriptive tag honest too, without invoking this end hook twice.
            try:
                self._client.set_tag(self.study_run_id, "campaign_status", "failed")
                self._client.set_tag(self.study_run_id, "error_type", result.error_type or type(error).__name__)
            except BaseException as tag_error:
                error.add_note(f"Failed study tags also failed ({type(tag_error).__name__}).")
            raise

    def _log_campaign(self, context: CampaignContext, result: "CampaignReport") -> None:
        self._client.set_tag(self.study_run_id, "campaign_status", result.status)
        if result.error_type is not None:
            self._client.set_tag(self.study_run_id, "error_type", result.error_type)
        self._client.log_metric(self.study_run_id, "planned_runs", result.planned_runs, synchronous=True)
        self._client.log_metric(self.study_run_id, "observed_runs", result.observed_runs, synchronous=True)
        self._client.log_metric(
            self.study_run_id, "trials_attempted", sum(run.attempts for run in result.runs), synchronous=True
        )
        for summary in result.summaries:
            for metric, value in (
                ("mean_best_validation_accuracy", summary.mean_best_score_percent),
                ("mean_heldout_accuracy", summary.mean_heldout_score_percent),
            ):
                if value is not None:
                    self._client.log_metric(self.study_run_id, f"{summary.policy}_{metric}", value, synchronous=True)
        for filename in ("plan.json", "trials.csv", "runs.csv", "summaries.csv", "attainment.csv", "campaign.json"):
            self._client.log_artifact(self.study_run_id, str(context.output / filename))

    def on_module_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        """Group existing native root traces, leaving nested spans untouched."""
        summary = self._summary
        if self._stage is None or summary is None or self._trace_identity is None or self._session_root is None:
            return
        evaluation = self._evaluations.get(ACTIVE_CALL_ID.get())
        if (
            evaluation is not None
            and instance is evaluation
            and not get_autologging_config("dspy", "log_traces_from_eval", True)
        ):
            return
        span = mlflow.get_current_active_span()
        if span is None or span.parent_id is not None:
            return
        kwargs = inputs.get("kwargs", inputs)
        evidence = kwargs.get("evidence")
        tags = dict(self._trace_identity)
        metadata = {"optimization_run_id": summary}
        if self._phase in {"selection", "heldout"} and evaluation is not None and instance is evaluation:
            tags.update(trace_kind="evaluation", dataset_split=self._phase)
            if self._phase == "selection":
                tags["trial_number"] = str(self._trial_number)
                session = [self._session_root, f"trial-{self._trial_number}", "selection"]
            else:
                session = [self._session_root, "heldout"]
        elif (
            self._phase == "selection"
            and isinstance(instance, dspy.Predict)
            and isinstance(evidence, DecisionEvidence)
            and getattr(instance.lm, "supports_decision_requests", False) is True
        ):
            tags.update(trace_kind="decision", trial_number=str(self._trial_number), parameter_id=evidence.parameter_id)
            session = [self._session_root, f"trial-{self._trial_number}", "decisions"]
        else:
            return
        mlflow.update_current_trace(session_id=session, tags=tags, metadata=metadata)

    def on_evaluate_start(self, call_id: str, instance: dspy.Evaluate, inputs: dict[str, Any]) -> None:
        """Remember only the active evaluated program, without examples or gold."""
        if self._stage is not None:
            self._evaluations[call_id] = inputs["program"]

    def on_evaluate_end(self, call_id: str, outputs: Any, exception: BaseException | None = None) -> None:
        self._evaluations.pop(call_id, None)

    def _clear_trace_grouping(self) -> None:
        self._trace_identity = self._session_root = self._phase = self._trial_number = None
        self._evaluations.clear()

    def _open(self, context: RunContext, phase: str, trial_number: int | None = None) -> str:
        # Explicit parent tags keep every record directly below the campaign,
        # regardless of the optimization scope currently active on the stack.
        suffix = f"-{trial_number}" if trial_number is not None else ""
        run = self._client.create_run(
            self.experiment_id,
            run_name=f"{context.policy}-seed{context.seed}-{phase}{suffix}",
            tags={"phase": phase, "mlflow.parentRunId": self.study_run_id},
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
        for key in (
            "selection_granularity",
            "architecture_count",
            "choice_policy",
            "data_seed",
            "selection_sha256",
            "heldout_sha256",
        ):
            if key in context.conditions:
                params[key] = context.conditions[key]
        if trial_number is not None:
            params["trial_number"] = trial_number
        mlflow.log_params(params, synchronous=True)

    def _finish_stage(self, status: str) -> None:
        try:
            if self._stage is not None:
                self._end_owned(self._stage, status)
                self._stage = None
        finally:
            self._phase, self._trial_number = None, None
            self._evaluations.clear()

    @staticmethod
    def _end_owned(run_id: str, status: str) -> None:
        active = mlflow.active_run()
        if active is None or active.info.run_id != run_id:
            raise RuntimeError("MLflow run nesting changed outside its callback")
        mlflow.end_run(status=status)
