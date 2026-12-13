"""Real local MLflow records with native DSPy/Optuna and mocked provider bytes."""

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import dspy
import mlflow
import optuna
import pytest
from comparison_test_support import NativeProviderFactory, rows, settings
from dspy.utils.callback import ACTIVE_CALL_ID
from mlflow.tracking import MlflowClient
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.autologging_utils import get_autologging_config

from dspy_structure.decision import ContractDescription, DecisionEvidence, ObjectiveDescription
from dspy_structure_cookbook_ag_news.comparison import architecture_catalog
from dspy_structure_cookbook_sampler_comparison import run
from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback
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


def study_parent(experiment_id):
    """Create an inactive native study parent without changing the active scope."""
    return MlflowClient().create_run(experiment_id, tags={"phase": "study", "mlflow.runName": "study"}).info.run_id


def artifact_paths(client, run_id, path=""):
    """Inspect native artifact paths recursively without invoking providers."""
    files = set()
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            files.update(artifact_paths(client, run_id, item.path))
        else:
            files.add(item.path)
    return files


def assert_study_artifacts(client, parent_id, output):
    """Prove native parent artifacts include the actual local terminal output."""
    local_plots = sorted(path for path in (output / "plots").rglob("*") if path.is_file())
    assert any(path.suffix == ".png" for path in local_plots)
    assert any(path.suffix == ".svg" for path in local_plots)
    assert any(path.suffix == ".csv" for path in local_plots)
    expected = {path.relative_to(output).as_posix() for path in local_plots}
    expected.update({"plan.json", "campaign.json", "trials.csv", "runs.csv", "summaries.csv", "attainment.csv"})
    assert expected <= artifact_paths(client, parent_id)
    for path in local_plots:
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    downloaded = client.download_artifacts(parent_id, "campaign.json")
    assert json.loads(Path(downloaded).read_text()) == json.loads((output / "campaign.json").read_text())


def successful_trace():
    architectures = architecture_catalog()
    identifier = next(identifier for identifier, params in architectures.items() if params["root"] == "evidence")
    return TrialTrace(
        policy="decision",
        seed=7,
        order=0,
        number=0,
        state="COMPLETE",
        params={"root": identifier},
        configuration=architectures[identifier],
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
        best_configuration=trace.configuration,
        best_score=95,
        trials=[trace],
        heldout=HeldoutReport(score=92),
    )


def test_callback_records_native_trial_choices_scores_and_separate_assessment(tracking):
    _, experiment_id, client = tracking
    parent_id = study_parent(experiment_id)
    callback = MLflowCallback(experiment_id, parent_id)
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
        "configuration": json.dumps(trace.configuration, sort_keys=True),
    }
    summary = client.get_run(summary_id)
    assert summary.data.metrics["best_validation_accuracy"] == 95
    assert summary.data.metrics["trials_to_target"] == 1
    assert summary.data.metrics["heldout_accuracy"] == 92
    assert client.get_run(assessment_id).data.tags["phase"] == "heldout"
    assert client.list_artifacts(trial_id)[0].path == "trial.json"
    children = [record for record in client.search_runs([experiment_id]) if record.info.run_id != parent_id]
    assert len(children) == 3
    assert all(record.data.tags["mlflow.parentRunId"] == parent_id for record in children)
    assert "mlflow.parentRunId" not in client.get_run(parent_id).data.tags
    assert client.get_run(parent_id).info.status == "RUNNING"


def test_callback_requires_an_explicit_study_parent(tracking):
    _, experiment_id, _ = tracking
    with pytest.raises(TypeError):
        MLflowCallback(experiment_id)


@pytest.mark.parametrize("parent_id", [None, "", 1])
def test_callback_rejects_invalid_study_parent_ids(tracking, parent_id):
    _, experiment_id, _ = tracking
    with pytest.raises(ValueError, match="study_run_id"):
        MLflowCallback(experiment_id, parent_id)


@pytest.mark.parametrize("state,status", [("FAIL", "FAILED"), ("PRUNED", "KILLED")])
def test_callback_records_failed_and_pruned_trials_without_scores(tracking, state, status):
    _, experiment_id, client = tracking
    callback = MLflowCallback(experiment_id, study_parent(experiment_id))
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


@pytest.mark.parametrize("log_traces,log_traces_from_eval", [(True, True), (False, True), (True, False)])
def test_runner_mlflow_uses_real_native_traces_and_restores_configuration(
    tracking, monkeypatch, tmp_path, log_traces, log_traces_from_eval
):
    uri, caller_experiment, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True,
        selection_size=2,
        test_size=2,
        seeds=[7],
        trials=2,
        target_percent=None,
        output=tmp_path / "campaign",
        mlflow=MLflowSettings(
            enabled=True,
            tracking_uri=uri,
            experiment_name="native-traces",
            log_traces=log_traces,
            log_traces_from_eval=log_traces_from_eval,
        ),
    )
    original_callbacks = list(dspy.settings.callbacks)
    configured.task.cache = True
    original_usage = dspy.settings.track_usage
    original_disable = get_autologging_config("dspy", "disable", True)
    original_trace_flags = {
        key: get_autologging_config("dspy", key, True) for key in ("log_traces", "log_traces_from_eval")
    }
    if not log_traces or not log_traces_from_eval:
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

        def on_campaign_end(self, context, result):
            assert context.study_run_id == mlflow.active_run().info.run_id
            assert context.tracking_uri == uri
            mlflow.log_metric("custom_study", 37, synchronous=True)

    with mlflow.tracing.context(
        session_id=["caller-session"], metadata={"caller_metadata": "retained"}, tags={"caller_tag": "retained"}
    ):
        with mlflow.start_run(experiment_id=caller_experiment, run_name="caller") as caller:
            report = run.execute(
                configured,
                data_loader=lambda **kwargs: (rows(count=2), rows("heldout", count=2), {}),
                lm_factory=factory,
                decision_lm_factory=factory,
                callbacks=(AdditionalMetrics(), StudyArtifactsCallback()),
            )
            assert mlflow.active_run().info.run_id == caller.info.run_id
            with mlflow.start_span(name="caller-after-campaign") as caller_span:
                caller_trace_id = caller_span.trace_id
    mlflow.flush_trace_async_logging()
    caller_trace = client.get_trace(caller_trace_id)
    assert json.loads(caller_trace.info.request_metadata["mlflow.trace.session"]) == ["caller-session"]
    assert caller_trace.info.request_metadata["caller_metadata"] == "retained"
    assert caller_trace.info.tags["caller_tag"] == "retained"
    assert "trace_kind" not in caller_trace.info.tags
    assert report.status == "complete" and report.observed_runs == 3
    assert mlflow.active_run() is None
    assert mlflow.get_tracking_uri() == uri
    assert dspy.settings.callbacks == original_callbacks and dspy.settings.track_usage == original_usage
    assert get_autologging_config("dspy", "disable", True) == original_disable
    assert all(get_autologging_config("dspy", key, True) == value for key, value in original_trace_flags.items())
    experiment = client.get_experiment_by_name("native-traces")
    records = client.search_runs([experiment.experiment_id])
    assert len(records) == 13
    parents = [record for record in records if record.data.tags["phase"] == "study"]
    assert len(parents) == 1
    parent = parents[0]
    assert parent.info.status == "FINISHED" and "mlflow.parentRunId" not in parent.data.tags
    assert parent.info.run_id != caller.info.run_id
    assert parent.data.metrics["custom_study"] == 37
    assert_study_artifacts(client, parent.info.run_id, configured.output)
    records = [record for record in records if record.info.run_id != parent.info.run_id]
    assert all(record.data.tags["mlflow.parentRunId"] == parent.info.run_id for record in records)
    assert all(record.data.params["seed"] == "7" for record in records)
    assert all(record.data.params["data_seed"] == "14" for record in records)
    assert all(record.data.params["selection_sha256"] == report.data[7].selection_sha256 for record in records)
    assert all(record.data.params["heldout_sha256"] == report.data[7].heldout_sha256 for record in records)
    assert {record.data.params["sampler"] for record in records} == {"random", "tpe", "decision"}
    assert all(item.attempts == 2 and item.trials_to_target is None for item in report.runs)
    trials = [record for record in records if record.data.tags.get("phase") == "selection"]
    assert len(trials) == 6 and all(record.data.metrics["validation_accuracy"] == 100 for record in trials)
    assert all(
        json.loads(record.data.params["configuration"])
        == report.plan.architectures[json.loads(record.data.params["choices"])["root"]]
        for record in trials
    )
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
        assert ("openai/" + configured.task.model in model_names) is log_traces_from_eval
        all_traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list")
        articles = []
        decision_groups = {}
        evaluation_groups = {}
        optimization_ids = {record.info.run_id for record in summaries}
        for trace in all_traces:
            root = next(span for span in trace.data.spans if span.parent_id is None)
            references = [assessment for assessment in trace.info.assessments if assessment.name == "expected_answer"]
            if not log_traces_from_eval:
                assert trace.info.assessments == []
            tags = trace.info.tags
            session = json.loads(trace.info.request_metadata["mlflow.trace.session"])
            optimization_id = trace.info.request_metadata["optimization_run_id"]
            assert optimization_id in optimization_ids
            assert session[0].endswith(optimization_id)
            assert tags["sampler"] in {"random", "tpe", "decision"}
            assert tags["seed"] == "7" and tags["order"] in {"0", "1", "2"}
            if set(root.inputs) == {"context", "question"}:
                articles.append(trace)
                assert tags["trace_kind"] == "evaluation" and "parameter_id" not in tags
                if root.inputs["context"].startswith("HELDOUT"):
                    assert tags["dataset_split"] == "heldout" and "trial_number" not in tags
                    assert session == [session[0], "heldout"]
                else:
                    assert tags["dataset_split"] == "selection"
                    assert session == [session[0], "trial-" + tags["trial_number"], "selection"]
                evaluation_groups.setdefault(tuple(session), []).append(trace)
                assert len(references) == 1
                reference = references[0]
                assert reference.expectation.value == root.outputs["answer"] == "world"
                assert reference.span_id == root.span_id
                assert reference.source.source_type == "CODE"
                assert reference.source.source_id == "dspy.Evaluate.devset"
                article_index = root.inputs["context"].split("_PASSAGE_", 1)[1].split(":", 1)[0]
                example_id = (
                    "heldout-" if root.inputs["context"].startswith("HELDOUT") else "selection-"
                ) + article_index
                assert reference.metadata == {"example_id": example_id}
            else:
                assert tags["trace_kind"] == "decision" and "dataset_split" not in tags
                assert tags["sampler"] == "decision"
                assert root.name == "Predict.forward" and set(root.inputs) == {"evidence"}
                assert tags["parameter_id"] == root.inputs["evidence"]["parameter_id"]
                assert session == [session[0], "trial-" + tags["trial_number"], "decisions"]
                decision_groups.setdefault(tuple(session), []).append(trace)
                distribution = root.outputs["selection"]["probabilities"]
                assert set(distribution) == set(root.inputs["evidence"]["architectures"]) - {
                    record["params"]["root"] for record in root.inputs["evidence"]["history"]
                }
                assert sum(distribution.values()) == 1.0
                assert references == []  # Decision-model requests have no article gold answer.
        # Evaluation remains real even when its native tracing is disabled.
        assert any(not request["semantic"] for request in factory.requests)
        assert len(articles) == (18 if log_traces_from_eval else 0)
        assert len(evaluation_groups) == (9 if log_traces_from_eval else 0)
        assert all(len(group) == 2 for group in evaluation_groups.values())
        assert len(decision_groups) == 2 and all(len(group) == 1 for group in decision_groups.values())
        expected_groups = {**evaluation_groups, **decision_groups}
        sessions = mlflow.search_sessions(locations=[experiment.experiment_id])
        retrieved_groups = {tuple(json.loads(session.id)): session for session in sessions}
        assert retrieved_groups.keys() == expected_groups.keys()
        assert sorted(len(session) for session in sessions) == [1, 1] + ([2] * 9 if log_traces_from_eval else [])
        for identifier, session in retrieved_groups.items():
            assert {trace.info.trace_id for trace in session} == {
                trace.info.trace_id for trace in expected_groups[identifier]
            }
        wire_payloads = json.dumps(factory.requests)
        assert (
            "expected_answer" not in wire_payloads
            and "selection-0" not in wire_payloads
            and "heldout-0" not in wire_payloads
        )
    else:
        assert traces == []
        assert mlflow.search_sessions(locations=[experiment.experiment_id]) == []


def test_multiple_seed_runs_are_direct_study_children_with_automatic_artifacts(tracking, monkeypatch, tmp_path):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[2, 9],
        trials=1,
        target_percent=None,
        output=tmp_path / "multiple-seeds",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    report = run.execute(
        configured,
        data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=(StudyArtifactsCallback(),),
    )
    assert report.status == "complete" and report.observed_runs == 6
    records = client.search_runs([experiment_id])
    assert len(records) == 19
    parent = next(record for record in records if record.data.tags["phase"] == "study")
    children = [record for record in records if record.info.run_id != parent.info.run_id]
    assert "mlflow.parentRunId" not in parent.data.tags
    assert all(record.data.tags["mlflow.parentRunId"] == parent.info.run_id for record in children)
    assert {record.data.params["seed"] for record in children} == {"2", "9"}
    assert all(
        int(record.data.params["data_seed"]) == report.data[int(record.data.params["seed"])].data_seed
        and record.data.params["selection_sha256"] == report.data[int(record.data.params["seed"])].selection_sha256
        and record.data.params["heldout_sha256"] == report.data[int(record.data.params["seed"])].heldout_sha256
        for record in children
    )
    assert {record.data.tags["phase"] for record in children} == {"optimization", "selection", "heldout"}
    assert all(record.info.status == "FINISHED" for record in records)
    assert_study_artifacts(client, parent.info.run_id, configured.output)
    assert mlflow.active_run() is None


def test_terminal_plots_are_local_outputs_without_enabling_mlflow(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        target_percent=None,
        output=tmp_path / "local-only",
        mlflow=MLflowSettings(enabled=False),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Local plotting cannot initialize optional MLflow tracking")

    monkeypatch.setattr(mlflow, "start_run", forbidden)
    monkeypatch.setattr(mlflow, "MlflowClient", forbidden)
    report = run.execute(
        configured,
        data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=(StudyArtifactsCallback(),),
    )
    assert report.status == "complete" and report.observed_runs == 3
    assert {path.name for path in (configured.output / "plots").iterdir()} == {
        "aggregate_best_score.png",
        "aggregate_best_score.svg",
        "seed_panels.png",
        "seed_panels.svg",
        "curves.csv",
        "aggregate_curves.csv",
    }
    assert all((configured.output / filename).is_file() for filename in ("campaign.json", "trials.csv", "runs.csv"))


@pytest.mark.parametrize("failure_stage", ["data", "second_run"])
def test_failed_study_keeps_partial_plots_and_restores_an_active_caller(tracking, monkeypatch, tmp_path, failure_stage):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        target_percent=None,
        output=tmp_path / ("failed-" + failure_stage),
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )

    def load(**kwargs):
        if failure_stage == "data":
            raise ValueError("offline study interruption")
        return rows(), rows("heldout"), {}

    class InterruptSecondRun(RunnerCallback):
        def __init__(self):
            self.starts = 0

        def on_run_start(self, context):
            self.starts += 1
            if failure_stage == "second_run" and self.starts == 2:
                raise ValueError("offline study interruption")

    original_callbacks = list(dspy.settings.callbacks)
    with mlflow.start_run(experiment_id=experiment_id, run_name="caller") as caller:
        with pytest.raises(ValueError, match="offline study interruption"):
            run.execute(
                configured,
                data_loader=load,
                lm_factory=factory,
                decision_lm_factory=factory,
                callbacks=(InterruptSecondRun(), StudyArtifactsCallback()),
            )
        assert mlflow.active_run().info.run_id == caller.info.run_id
    report = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert report.status == "failed" and report.error_type == "ValueError"
    assert report.observed_runs == (0 if failure_stage == "data" else 2)
    records = client.search_runs([experiment_id])
    parent = next(record for record in records if record.data.tags.get("phase") == "study")
    assert parent.info.status == "FAILED" and "mlflow.parentRunId" not in parent.data.tags
    assert_study_artifacts(client, parent.info.run_id, configured.output)
    assert dspy.settings.callbacks == original_callbacks
    assert mlflow.get_tracking_uri() == uri and mlflow.active_run() is None
    assert len(factory.closed) == len(factory.clients)
    if failure_stage == "data":
        assert not factory.requests


@pytest.mark.parametrize("permanent", [False, True])
def test_study_report_upload_failure_is_not_retried_and_preserves_primary_error(
    tracking, monkeypatch, tmp_path, permanent
):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        target_percent=None,
        output=tmp_path / "artifact-failure",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    original_log = MlflowClient.log_artifact
    failures = []

    def upload(self, run_id, local_path, artifact_path=None):
        if Path(local_path).name == "campaign.json" and (permanent or not failures):
            failures.append(run_id)
            raise OSError("offline study upload failure")
        return original_log(self, run_id, local_path, artifact_path)

    def load(**kwargs):
        if permanent:
            raise ValueError("primary dataset failure")
        return rows(), rows("heldout"), {}

    monkeypatch.setattr(MlflowClient, "log_artifact", upload)
    with mlflow.start_run(experiment_id=experiment_id, run_name="caller") as caller:
        with pytest.raises(ValueError if permanent else OSError) as caught:
            run.execute(
                configured,
                data_loader=load,
                lm_factory=factory,
                decision_lm_factory=factory,
                callbacks=(StudyArtifactsCallback(),),
            )
        assert mlflow.active_run().info.run_id == caller.info.run_id
    campaign = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert campaign.status == "failed"
    assert campaign.error_type == ("ValueError" if permanent else "OSError")
    parent = next(record for record in client.search_runs([experiment_id]) if record.data.tags.get("phase") == "study")
    assert parent.info.status == "FAILED" and parent.data.tags["campaign_status"] == "failed"
    if permanent:
        assert "primary dataset failure" in str(caught.value)
        assert any("OSError" in note for note in caught.value.__notes__)
        assert not factory.requests
    else:
        assert campaign.observed_runs == 3
    assert failures == [parent.info.run_id]
    uploaded = artifact_paths(client, parent.info.run_id)
    assert "plots/aggregate_best_score.png" in uploaded
    assert "campaign.json" not in uploaded
    assert len(factory.closed) == len(factory.clients)
    assert mlflow.active_run() is None and mlflow.get_tracking_uri() == uri


@pytest.mark.parametrize("enabled", [False, True])
def test_only_explicit_artifact_callback_uploads_new_plots_and_never_foreign_files(
    tracking, monkeypatch, tmp_path, enabled
):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    output = tmp_path / "existing-output"
    foreign = output / "plots" / "foreign.png"
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(b"unrelated old image")
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        target_percent=None,
        output=output,
        overwrite=True,
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    report = run.execute(
        configured,
        data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=(StudyArtifactsCallback(),) if enabled else (),
    )
    parent = next(record for record in client.search_runs([experiment_id]) if record.data.tags.get("phase") == "study")
    uploaded = artifact_paths(client, parent.info.run_id)
    assert report.status == "complete" and foreign.read_bytes() == b"unrelated old image"
    assert "campaign.json" in uploaded and "plots/foreign.png" not in uploaded
    plots = {path for path in uploaded if path.startswith("plots/")}
    if enabled:
        assert plots == {
            "plots/aggregate_best_score.png",
            "plots/aggregate_best_score.svg",
            "plots/seed_panels.png",
            "plots/seed_panels.svg",
            "plots/curves.csv",
            "plots/aggregate_curves.csv",
        }
    else:
        assert plots == set() and list(foreign.parent.iterdir()) == [foreign]


def test_plot_callback_failure_is_once_only_and_later_mlflow_hook_uploads_failed_report(
    tracking, monkeypatch, tmp_path
):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    invoked = []

    def fail(result, output):
        invoked.append(result.status)
        raise OSError("offline plot rendering failure")

    monkeypatch.setattr("dspy_structure_cookbook_sampler_comparison.plots.write_study_plots", fail)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        target_percent=None,
        output=tmp_path / "plot-failure",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    with pytest.raises(OSError, match="offline plot rendering failure"):
        run.execute(
            configured,
            data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
            lm_factory=factory,
            decision_lm_factory=factory,
            callbacks=(StudyArtifactsCallback(),),
        )
    assert invoked == ["complete"]
    campaign = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert campaign.status == "failed" and campaign.error_type == "OSError"
    parent = next(record for record in client.search_runs([experiment_id]) if record.data.tags.get("phase") == "study")
    assert parent.info.status == "FAILED" and parent.data.tags["campaign_status"] == "failed"
    paths = artifact_paths(client, parent.info.run_id)
    assert "campaign.json" in paths and not any(path.startswith("plots/") for path in paths)
    uploaded = run.CampaignReport.model_validate_json(
        Path(client.download_artifacts(parent.info.run_id, "campaign.json")).read_text()
    )
    assert uploaded == campaign
    assert mlflow.active_run() is None and len(factory.closed) == len(factory.clients)


def test_cleanup_error_does_not_mask_application_failure_or_skip_runtime_restoration(tracking, monkeypatch, tmp_path):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    original_callbacks = list(dspy.settings.callbacks)
    original_usage = dspy.settings.track_usage
    original_disable = get_autologging_config("dspy", "disable", True)
    original_flush = mlflow.flush_trace_async_logging
    flushes, terminal = [], []
    primary = ValueError("original dataset failure")

    def flush():
        flushes.append(mlflow.get_tracking_uri())
        if len(flushes) == 1:
            raise OSError("offline trace flush failure")
        return original_flush()

    def load(**kwargs):
        raise primary

    class Observe(RunnerCallback):
        def on_campaign_end(self, context, result):
            terminal.append(result.error_type)

    monkeypatch.setattr(mlflow, "flush_trace_async_logging", flush)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        output=tmp_path / "cleanup-failure",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    with mlflow.start_run(experiment_id=experiment_id, run_name="caller") as caller:
        with pytest.raises(ValueError) as caught:
            run.execute(
                configured,
                data_loader=load,
                lm_factory=factory,
                decision_lm_factory=factory,
                callbacks=(Observe(),),
            )
        assert caught.value is primary
        assert mlflow.active_run().info.run_id == caller.info.run_id
    assert terminal == ["ValueError"] and flushes == [uri]
    assert any("OSError" in note for note in caught.value.__notes__)
    assert dspy.settings.callbacks == original_callbacks and dspy.settings.track_usage == original_usage
    assert get_autologging_config("dspy", "disable", True) == original_disable
    assert mlflow.get_tracking_uri() == uri and mlflow.active_run() is None
    parent = next(record for record in client.search_runs([experiment_id]) if record.data.tags.get("phase") == "study")
    assert parent.info.status == "FAILED" and parent.data.tags["campaign_status"] == "failed"
    saved = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert saved.error_type == "ValueError" and not factory.requests


@pytest.mark.parametrize("cleanup_stage", ["flush", "autolog"])
def test_cleanup_only_failure_corrects_terminal_status_without_replaying_end_hooks(
    tracking, monkeypatch, tmp_path, cleanup_stage
):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    original_callbacks = list(dspy.settings.callbacks)
    original_usage = dspy.settings.track_usage
    original_autolog = mlflow.dspy.autolog
    original_flush = mlflow.flush_trace_async_logging
    terminal, calls = [], []

    def flush():
        calls.append("flush")
        if calls.count("flush") == 1:
            raise OSError("offline flush cleanup failure")
        return original_flush()

    def autolog(**kwargs):
        # Restore the ordinary SDK state before simulating its cleanup failure.
        result = original_autolog(**kwargs)
        calls.append("autolog")
        if calls.count("autolog") == 2:
            raise OSError("offline autolog cleanup failure")
        return result

    if cleanup_stage == "flush":
        monkeypatch.setattr(mlflow, "flush_trace_async_logging", flush)
    else:
        monkeypatch.setattr(mlflow.dspy, "autolog", autolog)

    class Observe(RunnerCallback):
        def on_campaign_end(self, context, result):
            terminal.append(result.status)

    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        output=tmp_path / "cleanup-only-failure",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    with mlflow.start_run(experiment_id=experiment_id, run_name="caller") as caller:
        with pytest.raises(OSError, match=f"offline {cleanup_stage} cleanup failure"):
            run.execute(
                configured,
                data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
                lm_factory=factory,
                decision_lm_factory=factory,
                callbacks=(Observe(),),
            )
        assert mlflow.active_run().info.run_id == caller.info.run_id
    assert terminal == ["complete"]
    parent = next(record for record in client.search_runs([experiment_id]) if record.data.tags.get("phase") == "study")
    assert parent.info.status == "FAILED" and parent.data.tags["campaign_status"] == "failed"
    assert parent.data.tags["error_type"] == "OSError"
    campaign = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert campaign.status == "failed" and campaign.error_type == "OSError"
    assert dspy.settings.callbacks == original_callbacks and dspy.settings.track_usage == original_usage
    assert mlflow.get_tracking_uri() == uri and mlflow.active_run() is None
    assert len(factory.closed) == len(factory.clients)


def test_report_upload_writes_campaign_last_without_retrying_after_a_late_csv_failure(tracking, monkeypatch, tmp_path):
    uri, experiment_id, client = tracking
    factory = NativeProviderFactory(monkeypatch)
    original_log = MlflowClient.log_artifact
    uploads = []

    def upload(self, run_id, local_path, artifact_path=None):
        uploads.append(Path(local_path).name)
        if Path(local_path).name == "summaries.csv":
            raise OSError("offline final CSV failure")
        return original_log(self, run_id, local_path, artifact_path)

    monkeypatch.setattr(MlflowClient, "log_artifact", upload)
    configured = settings(
        run=True,
        selection_size=1,
        test_size=1,
        seeds=[7],
        trials=1,
        output=tmp_path / "late-report-failure",
        mlflow=MLflowSettings(enabled=True, tracking_uri=uri, experiment_name="callback-tests", log_traces=False),
    )
    with pytest.raises(OSError, match="offline final CSV failure"):
        run.execute(
            configured,
            data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
            lm_factory=factory,
            decision_lm_factory=factory,
        )
    assert uploads.count("summaries.csv") == 1 and "campaign.json" not in uploads
    parent = next(record for record in client.search_runs([experiment_id]) if record.data.tags.get("phase") == "study")
    assert parent.info.status == "FAILED" and parent.data.tags["campaign_status"] == "failed"
    assert "campaign.json" not in artifact_paths(client, parent.info.run_id)
    report = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert report.status == "failed" and report.error_type == "OSError"
    assert mlflow.active_run() is None and len(factory.closed) == len(factory.clients)


@pytest.mark.parametrize("log_traces_from_eval", [True, False])
def test_failed_native_evaluation_restores_caller_with_optional_article_tracing(
    tracking, monkeypatch, tmp_path, log_traces_from_eval
):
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
        mlflow=MLflowSettings(
            enabled=True,
            tracking_uri=uri,
            experiment_name="callback-tests",
            log_traces_from_eval=log_traces_from_eval,
        ),
    )
    original_callbacks = list(dspy.settings.callbacks)
    original_trace_flags = {
        key: get_autologging_config("dspy", key, True) for key in ("log_traces", "log_traces_from_eval")
    }
    report = run.execute(
        configured,
        data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        lm_factory=factory,
        decision_lm_factory=factory,
    )
    assert report.status == "complete" and any(item.termination == "provider_error" for item in report.runs)
    assert callback._evaluations == {} and dspy.settings.callbacks == original_callbacks
    assert all(get_autologging_config("dspy", key, True) == value for key, value in original_trace_flags.items())
    traces = mlflow.search_traces(locations=[experiment_id], return_type="list")
    if not log_traces_from_eval:
        assert traces and all(trace.info.tags["trace_kind"] == "decision" for trace in traces)
        assert all(trace.info.assessments == [] for trace in traces)
        assert mlflow.active_run() is None
        return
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
                callbacks=(StudyArtifactsCallback(),),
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
    parent = next(record for record in owned if record.data.tags["phase"] == "study")
    assert "mlflow.parentRunId" not in parent.data.tags and parent.info.status == "FAILED"
    assert_study_artifacts(client, parent.info.run_id, configured.output)
    assert all(
        record.data.tags["mlflow.parentRunId"] == parent.info.run_id
        for record in owned
        if record.info.run_id != parent.info.run_id
    )
    assert next(record for record in owned if record.data.tags["phase"] == "optimization").info.status == "FAILED"
    assert len(factory.closed) == len(factory.clients)


def test_callback_refuses_to_end_a_run_owned_by_someone_else(tracking):
    _, experiment_id, _ = tracking
    callback = MLflowCallback(experiment_id, study_parent(experiment_id))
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


def test_activation_failure_marks_child_failed_without_leaving_an_active_run(tracking, monkeypatch):
    _, experiment_id, client = tracking
    parent_id = study_parent(experiment_id)
    callback = MLflowCallback(experiment_id, parent_id)

    def fail(**kwargs):
        raise OSError("offline activation failure")

    monkeypatch.setattr(mlflow, "start_run", fail)
    with pytest.raises(OSError, match="activation failure"):
        callback.on_run_start(context())
    callback.on_run_end(context(), successful_report(successful_trace()))
    records = client.search_runs([experiment_id])
    assert len(records) == 2
    child = next(record for record in records if record.info.run_id != parent_id)
    assert child.info.status == "FAILED"
    assert child.data.tags["mlflow.parentRunId"] == parent_id
    assert client.get_run(parent_id).info.status == "RUNNING"
    assert mlflow.active_run() is None


def selector_input():
    """Build typed selector input; this fixture never invokes its predictor."""
    evidence = DecisionEvidence(
        parameter_id="root::reviewed.a:decision",
        contract=ContractDescription(name="fixture.Contract", instructions="Classify", fields=()),
        trial_number=0,
        selections={"root": "reviewed"},
        objective=ObjectiveDescription(direction="maximize"),
    )
    predictor = dspy.Predict("evidence -> selection")
    # Capability is inspected only; direct callbacks below execute no LM call.
    predictor.lm = SimpleNamespace(supports_decision_requests=True)
    return predictor, evidence


def test_grouping_uses_native_evaluation_identity_and_skips_nested_or_unrelated_roots(tracking, monkeypatch):
    _, experiment_id, _ = tracking
    callback = MLflowCallback(experiment_id, study_parent(experiment_id))
    updates = []
    monkeypatch.setattr(mlflow, "update_current_trace", lambda **kwargs: updates.append(kwargs))
    program = dspy.Module()
    predictor, evidence = selector_input()
    callback.on_evaluate_start("outside", None, {"program": program})
    assert callback._evaluations == {}
    callback.on_module_start("outside", program, {})
    callback.on_run_start(context())
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    callback.on_trial_start(context(), trial)
    callback.on_module_start("no-span", predictor, {"evidence": evidence})
    with mlflow.start_span(name="unrelated-root"):
        callback.on_module_start("unrelated", program, {"context": "article", "question": "topic"})
        callback.on_module_start("untyped", predictor, {"evidence": {"parameter_id": "root"}})
        predictor.lm.supports_decision_requests = False
        callback.on_module_start("chat", predictor, {"evidence": evidence})
        predictor.lm.supports_decision_requests = True
    assert updates == []
    callback.on_evaluate_start("evaluation", None, {"program": program})
    token = ACTIVE_CALL_ID.set("evaluation")
    try:
        with mlflow.start_span(name="article-root"):
            # Identification follows Evaluate.program, independent of its input signature.
            callback.on_module_start("article", program, {"kwargs": {"text": "article"}})
            with mlflow.start_span(name="nested-child"):
                callback.on_module_start("nested", predictor, {"evidence": evidence})
    finally:
        ACTIVE_CALL_ID.reset(token)
        callback.on_evaluate_end("evaluation", None, RuntimeError("fixture evaluation error"))
    assert callback._evaluations == {} and len(updates) == 1
    evaluation_group = updates[0]
    assert evaluation_group["tags"]["trace_kind"] == "evaluation"
    assert evaluation_group["session_id"][1:] == ["trial-0", "selection"]
    with mlflow.start_span(name="selector-root"):
        callback.on_module_start("selector", predictor, {"kwargs": {"evidence": evidence}})
    assert len(updates) == 2
    assert updates[1]["session_id"][1:] == ["trial-0", "decisions"]
    assert updates[1]["tags"]["parameter_id"] == evidence.parameter_id
    assert "dataset_split" not in updates[1]["tags"]
    study.tell(trial, 95)
    callback.on_trial_end(context(), study, study.trials[0], successful_trace())
    assert callback._phase is callback._trial_number is None
    with mlflow.start_span(name="between-stages"):
        callback.on_module_start("between", predictor, {"evidence": evidence})
    assert len(updates) == 2
    callback.on_assessment_start(context(), successful_trace().params, 95)
    callback.on_evaluate_start("assessment", None, {"program": program})
    token = ACTIVE_CALL_ID.set("assessment")
    try:
        with mlflow.start_span(name="heldout-root"):
            callback.on_module_start("heldout", program, {"text": "heldout"})
        with mlflow.start_span(name="not-a-heldout-selector"):
            callback.on_module_start("unexpected", predictor, {"evidence": evidence})
    finally:
        ACTIVE_CALL_ID.reset(token)
        callback.on_evaluate_end("assessment", None)
    assert len(updates) == 3
    assert updates[2]["session_id"] == [updates[0]["session_id"][0], "heldout"]
    assert "trial_number" not in updates[2]["tags"]
    callback.on_assessment_end(context(), HeldoutReport(score=92))
    callback.on_run_end(context(), successful_report(successful_trace()))
    assert callback._trace_identity is callback._session_root is callback._phase is callback._trial_number is None
    assert callback._evaluations == {}


def test_grouping_identity_is_unique_per_optimization_and_cleared_on_failure(tracking):
    _, experiment_id, _ = tracking
    callback = MLflowCallback(experiment_id, study_parent(experiment_id))
    callback.on_run_start(context())
    first_identity = callback._session_root
    study = optuna.create_study(direction="maximize")
    callback.on_trial_start(context(), study.ask())
    callback.on_evaluate_start("interrupted", None, {"program": dspy.Module()})
    failed = successful_report(successful_trace()).model_copy(
        update={"error_type": "FixtureError", "termination": "programmer_error"}
    )
    callback.on_run_end(context(), failed)
    assert callback._evaluations == {}
    assert callback._stage is callback._phase is callback._trial_number is None
    assert callback._trace_identity is callback._session_root is None
    callback.on_run_start(context())
    assert callback._session_root != first_identity
    callback.on_run_end(context(), successful_report(successful_trace()))


def test_disabled_evaluation_tracing_leaves_an_active_caller_root_untouched(tracking, monkeypatch):
    _, experiment_id, client = tracking
    monkeypatch.setattr(
        "dspy_structure_cookbook_sampler_comparison.mlflow_callback.get_autologging_config",
        lambda name, key, default: False,
    )
    callback = MLflowCallback(experiment_id, study_parent(experiment_id))
    callback.on_run_start(context())
    study = optuna.create_study(direction="maximize")
    callback.on_trial_start(context(), study.ask())
    program = dspy.Module()
    callback.on_evaluate_start("untraced-evaluation", None, {"program": program})
    with mlflow.tracing.context(session_id=["caller-root"], tags={"caller_tag": "preserved"}):
        with mlflow.start_span(name="caller-root") as caller_span:
            token = ACTIVE_CALL_ID.set("untraced-evaluation")
            try:
                callback.on_module_start("article", program, {"context": "article", "question": "category?"})
            finally:
                ACTIVE_CALL_ID.reset(token)
            caller_trace_id = caller_span.trace_id
    callback.on_evaluate_end("untraced-evaluation", None)
    callback.on_run_end(context(), successful_report(successful_trace()))
    mlflow.flush_trace_async_logging()
    trace = client.get_trace(caller_trace_id)
    assert json.loads(trace.info.request_metadata["mlflow.trace.session"]) == ["caller-root"]
    assert trace.info.tags["caller_tag"] == "preserved"
    assert "trace_kind" not in trace.info.tags and "optimization_run_id" not in trace.info.request_metadata
    assert callback._evaluations == {}
