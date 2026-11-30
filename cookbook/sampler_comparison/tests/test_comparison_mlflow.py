"""Real local MLflow records with native DSPy/Optuna and mocked provider bytes."""

import json

import dspy
import mlflow
import optuna
import pytest
from comparison_test_support import NativeProviderFactory, rows, settings
from mlflow.tracking import MlflowClient
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.autologging_utils import get_autologging_config

from dspy_structure_cookbook_sampler_comparison import run
from dspy_structure_cookbook_sampler_comparison.callbacks import RunContext, RunnerCallback
from dspy_structure_cookbook_sampler_comparison.mlflow_callback import MLflowCallback
from dspy_structure_cookbook_sampler_comparison.reporting import HeldoutReport, RunReport, TrialTrace
from dspy_structure_cookbook_sampler_comparison.settings import MLflowSettings


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    # SQLite-backed experiments use a relative default artifact directory.
    # Keep native SDK output inside this test's temporary workspace too.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    uri = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment("callback-tests", artifact_location=(tmp_path / "artifacts").as_uri())
    try:
        yield uri, experiment_id, MlflowClient(tracking_uri=uri)
    finally:
        while mlflow.active_run() is not None:
            mlflow.end_run(status="KILLED")
        mlflow.flush_trace_async_logging()
        _get_store(uri)._dispose_engine()
        mlflow.set_tracking_uri(previous)


def context():
    return RunContext(policy="decision", seed=7, order=0, conditions={"target_percent": 90, "trials": 3})


def successful_trace():
    return TrialTrace(
        policy="decision",
        seed=7,
        order=0,
        number=0,
        state="COMPLETE",
        params={"root": "evidence", "root::evidence.a:evidence": "notes"},
        score=95,
        incumbent=95,
        target_qualifying=True,
        cumulative_completed_evaluations=1,
    )


def successful_report(trace):
    return RunReport(
        policy="decision",
        seed=7,
        order=0,
        target_percent=90,
        trial_limit=3,
        termination="target",
        reached_target=True,
        trials_to_target=1,
        attempts=1,
        completed_evaluations=1,
        best_params=trace.params,
        best_score=95,
        trials=[trace],
        heldout=HeldoutReport(score=92),
    )


def test_callback_records_native_trial_choices_scores_and_separate_assessment(tracking):
    _, experiment_id, client = tracking
    callback = MLflowCallback(experiment_id)
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    trace = successful_trace()
    callback.on_run_start(context())
    parent_id = mlflow.active_run().info.run_id
    callback.on_trial_start(context(), trial)
    trial_id = mlflow.active_run().info.run_id
    study.tell(trial, 95)
    callback.on_trial_end(context(), study, study.trials[0], trace)
    callback.on_assessment_start(context(), trace.params, 95)
    assessment_id = mlflow.active_run().info.run_id
    callback.on_assessment_end(context(), HeldoutReport(score=92))
    callback.on_run_end(context(), successful_report(trace))

    assert mlflow.active_run() is None
    recorded = client.get_run(trial_id)
    assert json.loads(recorded.data.params["choices"]) == trace.params
    assert recorded.data.metrics["validation_accuracy"] == 95
    assert recorded.data.tags["optuna_state"] == "COMPLETE"
    assert recorded.data.tags["mlflow.parentRunId"] == parent_id
    parent = client.get_run(parent_id)
    assert parent.data.metrics["best_validation_accuracy"] == 95
    assert parent.data.metrics["trials_to_target"] == 1
    assert parent.data.metrics["heldout_accuracy"] == 92
    assert client.get_run(assessment_id).data.tags["phase"] == "heldout"
    assert client.list_artifacts(trial_id)[0].path == "trial.json"


@pytest.mark.parametrize("state,status", [("FAIL", "FAILED"), ("PRUNED", "KILLED")])
def test_callback_records_failed_and_pruned_trials_without_scores(tracking, state, status):
    _, experiment_id, client = tracking
    callback = MLflowCallback(experiment_id)
    callback.on_run_start(context())
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    callback.on_trial_start(context(), trial)
    identifier = mlflow.active_run().info.run_id
    native_state = getattr(optuna.trial.TrialState, state)
    study.tell(trial, state=native_state)
    trace = TrialTrace(policy="decision", seed=7, order=0, number=0, state=state, error_type="FixtureError")
    callback.on_trial_end(context(), study, study.trials[0], trace)
    report = RunReport(
        policy="decision",
        seed=7,
        order=0,
        target_percent=90,
        trial_limit=3,
        termination="attempt_limit",
        attempts=1,
        trials=[trace],
    )
    callback.on_run_end(context(), report)
    recorded = client.get_run(identifier)
    assert recorded.info.status == status
    assert "validation_accuracy" not in recorded.data.metrics
    assert mlflow.active_run() is None


@pytest.mark.parametrize("log_traces", [True, False])
def test_runner_mlflow_uses_real_native_traces_and_restores_configuration(tracking, monkeypatch, tmp_path, log_traces):
    uri, _, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        output=tmp_path / "campaign",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="native-traces", log_traces=log_traces),
    )
    original_callbacks = list(dspy.settings.callbacks)
    original_usage = dspy.settings.track_usage
    original_disable = get_autologging_config("dspy", "disable", True)

    class AdditionalMetrics(RunnerCallback):
        def on_trial_end(self, context, study, trial, result):
            mlflow.log_metric("custom_trial", 17, synchronous=True)

        def on_assessment_end(self, context, result):
            mlflow.log_metric("custom_assessment", 23, synchronous=True)

        def on_run_end(self, context, result):
            mlflow.log_metric("custom_run", 31, synchronous=True)

    report = run.execute(
        configured,
        data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=[AdditionalMetrics()],
    )
    assert report.status == "complete" and report.observed_runs == 3
    assert mlflow.active_run() is None
    assert mlflow.get_tracking_uri() == uri
    assert dspy.settings.callbacks == original_callbacks and dspy.settings.track_usage == original_usage
    assert get_autologging_config("dspy", "disable", True) == original_disable
    experiment = client.get_experiment_by_name("native-traces")
    records = client.search_runs([experiment.experiment_id])
    assert len(records) == 9
    trials = [record for record in records if record.data.tags.get("phase") == "selection"]
    assert len(trials) == 3 and all(record.data.metrics["validation_accuracy"] == 100 for record in trials)
    for record in records:
        phase = record.data.tags["phase"]
        marker, expected = {
            "optimization": ("custom_run", 31),
            "selection": ("custom_trial", 17),
            "heldout": ("custom_assessment", 23),
        }[phase]
        assert record.data.metrics[marker] == expected
    decision_parent = next(record for record in records if record.data.tags.get("sampler") == "decision")
    decision_trial = next(
        record for record in trials if record.data.tags["mlflow.parentRunId"] == decision_parent.info.run_id
    )
    traces = mlflow.search_traces(
        locations=[experiment.experiment_id], run_id=decision_trial.info.run_id, return_type="list"
    )
    if log_traces:
        assert traces
        model_names = {span.attributes.get("model") for trace in traces for span in trace.data.spans}
        assert "typesafe:" + configured.decision.model in model_names
        assert "openai/" + configured.task.model in model_names
    else:
        assert traces == []


@pytest.mark.parametrize("artifact", ["conditions.json", "trial.json", "assessment.json", "optimization.json"])
def test_logging_failure_stops_campaign_closes_owned_runs_and_restores_caller(
    tracking, monkeypatch, tmp_path, artifact
):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    original_log = mlflow.log_dict
    original_flush = mlflow.flush_trace_async_logging
    flushes = []

    def flush():
        flushes.append(mlflow.get_tracking_uri())
        return original_flush()

    def logging(value, name, **kwargs):
        if name == artifact:
            raise OSError("offline artifact failure")
        return original_log(value, name, **kwargs)

    monkeypatch.setattr(mlflow, "log_dict", logging)
    monkeypatch.setattr(mlflow, "flush_trace_async_logging", flush)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        output=tmp_path / "failed-campaign",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    original_callbacks = list(dspy.settings.callbacks)
    with mlflow.start_run(experiment_id=experiment_id, run_name="caller") as outer:
        with pytest.raises(OSError, match="offline artifact failure"):
            run.execute(
                configured,
                data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
                lm_factory=factory,
                decision_lm_factory=factory,
            )
        assert mlflow.active_run().info.run_id == outer.info.run_id
    assert dspy.settings.callbacks == original_callbacks
    assert mlflow.get_tracking_uri() == uri
    assert flushes == [uri]
    campaign = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert campaign.status == "failed" and campaign.error_type == "OSError"
    records = client.search_runs([experiment_id])
    owned = [record for record in records if record.info.run_id != outer.info.run_id]
    assert owned and all(record.info.status in {"FAILED", "FINISHED"} for record in owned)
    assert next(record for record in owned if record.data.tags["phase"] == "optimization").info.status == "FAILED"
    assert len(factory.closed) == len(factory.clients)


def test_callback_refuses_to_end_a_run_owned_by_someone_else(tracking):
    _, experiment_id, _ = tracking
    callback = MLflowCallback(experiment_id)
    callback.on_run_end(context(), successful_report(successful_trace()))  # Startup may fail before this callback.
    callback.on_run_start(context())
    with pytest.raises(RuntimeError, match="already owns"):
        callback.on_run_start(context())
    with mlflow.start_run(experiment_id=experiment_id, nested=True) as foreign:
        with pytest.raises(RuntimeError, match="nesting changed"):
            callback.on_run_end(context(), successful_report(successful_trace()))
        assert mlflow.active_run().info.run_id == foreign.info.run_id
    callback.on_run_end(context(), successful_report(successful_trace()))
    assert mlflow.active_run() is None
