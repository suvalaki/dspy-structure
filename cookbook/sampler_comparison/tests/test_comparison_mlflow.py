"""Real local MLflow records with native DSPy/Optuna and mocked provider bytes."""

import builtins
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
    summary_id = mlflow.active_run().info.run_id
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
    assert recorded.data.params == {
        "sampler": "decision",
        "seed": "7",
        "order": "0",
        "trial_number": "0",
        "choices": json.dumps(trace.params, sort_keys=True),
    }
    summary = client.get_run(summary_id)
    assert summary.data.metrics["best_validation_accuracy"] == 95
    assert summary.data.metrics["trials_to_target"] == 1
    assert summary.data.metrics["heldout_accuracy"] == 92
    assert client.get_run(assessment_id).data.tags["phase"] == "heldout"
    assert client.list_artifacts(trial_id)[0].path == "trial.json"
    assert all("mlflow.parentRunId" not in record.data.tags for record in client.search_runs([experiment_id]))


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
    trace = TrialTrace(
        policy="decision", seed=7, order=0, number=0, state=state, target_qualifying=False, error_type="FixtureError"
    )
    callback.on_trial_end(context(), study, study.trials[0], trace)
    report = RunReport(
        policy="decision",
        seed=7,
        order=0,
        target_percent=90,
        trial_limit=3,
        termination="attempt_limit",
        reached_target=False,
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
    uri, caller_experiment, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=2,
        target_percent=None,
        output=tmp_path / "campaign",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="native-traces", log_traces=log_traces),
    )
    original_callbacks = list(dspy.settings.callbacks)
    configured.task.cache = True
    original_usage = dspy.settings.track_usage
    original_disable = get_autologging_config("dspy", "disable", True)
    if not log_traces:
        original_import = builtins.__import__

        def importing(name, *args, **kwargs):
            if name.endswith(".reference_callback"):
                raise AssertionError("Disabled tracing cannot load the reference callback")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", importing)

    class AdditionalMetrics(RunnerCallback):
        def on_trial_end(self, context, study, trial, result):
            mlflow.log_metric("custom_trial", 17, synchronous=True)

        def on_assessment_end(self, context, result):
            mlflow.log_metric("custom_assessment", 23, synchronous=True)

        def on_run_end(self, context, result):
            mlflow.log_metric("custom_run", 31, synchronous=True)

    with mlflow.start_run(experiment_id=caller_experiment, run_name="caller") as caller:
        report = run.execute(
            configured,
            data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
            lm_factory=factory,
            decision_lm_factory=factory,
            callbacks=[AdditionalMetrics()],
        )
        assert mlflow.active_run().info.run_id == caller.info.run_id
    assert report.status == "complete" and report.observed_runs == 3
    assert mlflow.active_run() is None
    assert mlflow.get_tracking_uri() == uri
    assert dspy.settings.callbacks == original_callbacks and dspy.settings.track_usage == original_usage
    assert get_autologging_config("dspy", "disable", True) == original_disable
    experiment = client.get_experiment_by_name("native-traces")
    records = client.search_runs([experiment.experiment_id])
    assert len(records) == 12
    assert all("mlflow.parentRunId" not in record.data.tags for record in records)
    assert all(record.data.params["seed"] == "7" for record in records)
    assert {record.data.params["sampler"] for record in records} == {"random", "tpe", "decision"}
    assert all(item.attempts == 2 and item.trials_to_target is None for item in report.runs)
    trials = [record for record in records if record.data.tags.get("phase") == "selection"]
    assert len(trials) == 6 and all(record.data.metrics["validation_accuracy"] == 100 for record in trials)
    assert {record.data.params["trial_number"] for record in trials} == {"0", "1"}
    summaries = [record for record in records if record.data.tags["phase"] == "optimization"]
    assert all("trials_to_target" not in record.data.metrics for record in summaries)
    assert all("reached_target" not in record.data.tags for record in summaries)
    for record in records:
        phase = record.data.tags["phase"]
        marker, expected = {
            "optimization": ("custom_run", 31),
            "selection": ("custom_trial", 17),
            "heldout": ("custom_assessment", 23),
        }[phase]
        assert record.data.metrics[marker] == expected
    decision_trial = next(record for record in trials if record.data.params["sampler"] == "decision")
    traces = mlflow.search_traces(
        locations=[experiment.experiment_id], run_id=decision_trial.info.run_id, return_type="list"
    )
    if log_traces:
        assert traces
        model_names = {span.attributes.get("model") for trace in traces for span in trace.data.spans}
        assert "typesafe:" + configured.decision.model in model_names
        assert "openai/" + configured.task.model in model_names
        all_traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list")
        articles = []
        for trace in all_traces:
            root = next(span for span in trace.data.spans if span.parent_id is None)
            references = [assessment for assessment in trace.info.assessments if assessment.name == "expected_answer"]
            if set(root.inputs) == {"context", "question"}:
                articles.append(trace)
                assert len(references) == 1
                reference = references[0]
                assert reference.expectation.value == root.outputs["answer"] == "world"
                assert reference.span_id == root.span_id
                assert reference.source.source_type == "CODE"
                assert reference.source.source_id == "dspy.Evaluate.devset"
                example_id = "heldout-0" if root.inputs["context"].startswith("HELDOUT") else "selection-0"
                assert reference.metadata == {"example_id": example_id}
            else:
                assert references == []  # Decision-model requests have no article gold answer.
        assert len(articles) == 9  # Six selections and three separate heldout assessments.
        wire_payloads = json.dumps(factory.requests)
        assert (
            "expected_answer" not in wire_payloads
            and "selection-0" not in wire_payloads
            and "heldout-0" not in wire_payloads
        )
    else:
        assert traces == []


def test_failed_native_article_retains_reference_and_restores_caller(tracking, monkeypatch, tmp_path):
    from dspy_structure_cookbook_sampler_comparison import reference_callback

    uri, experiment_id, _ = tracking
    factory = NativeProviderFactory(monkeypatch, statuses=[503])
    callback = reference_callback.ReferenceAnswerCallback()
    monkeypatch.setattr(reference_callback, "ReferenceAnswerCallback", lambda: callback)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        target_percent=None,
        output=tmp_path / "failed-article",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests"),
    )
    original_callbacks = list(dspy.settings.callbacks)
    report = run.execute(
        configured,
        data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        lm_factory=factory,
        decision_lm_factory=factory,
    )
    assert report.status == "complete" and any(item.termination == "provider_error" for item in report.runs)
    assert callback._evaluations == {} and dspy.settings.callbacks == original_callbacks
    traces = mlflow.search_traces(locations=[experiment_id], return_type="list")
    failed = next(
        trace
        for trace in traces
        if any(
            span.parent_id is None and span.status.status_code == mlflow.entities.SpanStatusCode.ERROR
            for span in trace.data.spans
        )
    )
    assert failed.info.assessments[0].name == "expected_answer"
    assert failed.info.assessments[0].expectation.value == "world"
    assert mlflow.active_run() is None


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
    assert all("mlflow.parentRunId" not in record.data.tags for record in owned)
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


def test_activation_failure_marks_flat_record_failed_without_leaving_an_active_run(tracking, monkeypatch):
    _, experiment_id, client = tracking
    callback = MLflowCallback(experiment_id)

    def fail(**kwargs):
        raise OSError("offline activation failure")

    monkeypatch.setattr(mlflow, "start_run", fail)
    with pytest.raises(OSError, match="activation failure"):
        callback.on_run_start(context())
    callback.on_run_end(context(), successful_report(successful_trace()))
    records = client.search_runs([experiment_id])
    assert len(records) == 1 and records[0].info.status == "FAILED"
    assert "mlflow.parentRunId" not in records[0].data.tags
    assert mlflow.active_run() is None
