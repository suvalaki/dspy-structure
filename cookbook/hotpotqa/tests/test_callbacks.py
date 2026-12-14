"""Explicit plots and native SQLite MLflow records with mocked provider bytes."""

import csv
from pathlib import Path

import dspy
import mlflow
import pytest
from mlflow.tracking import MlflowClient
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

from dspy_structure_cookbook_hotpotqa import run
from dspy_structure_cookbook_hotpotqa.callbacks import Callback, Context, MLflowCallback, StudyArtifactsCallback
from dspy_structure_cookbook_hotpotqa.reporting import AttemptReport, OptimizationReport, StudyReport


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    previous = mlflow.get_tracking_uri()
    old_callbacks = list(dspy.settings.callbacks)
    old_config = dict(AUTOLOGGING_INTEGRATIONS.get("dspy", {"disable": True}))
    old_usage = dspy.settings.track_usage
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment("hotpot-tests", artifact_location=(tmp_path / "artifacts").as_uri())
    try:
        yield uri, experiment_id, MlflowClient(tracking_uri=uri)
    finally:
        mlflow.flush_trace_async_logging()
        mlflow.dspy.autolog(**old_config)
        dspy.settings.configure(callbacks=old_callbacks, track_usage=old_usage)
        while mlflow.active_run() is not None:
            mlflow.end_run(status="KILLED")
        _get_store(uri)._dispose_engine()
        mlflow.set_tracking_uri(previous)


def files(client, run_id, path=""):
    result = set()
    for item in client.list_artifacts(run_id, path):
        result.update(files(client, run_id, item.path) if item.is_dir else {item.path})
    return result


def test_native_mlflow_logs_trial_scores_direct_children_and_decision_traces(
    tracking, hotpot_settings, native_providers
):
    uri, experiment_id, client = tracking
    configured = hotpot_settings(trials=2)
    mlflow.dspy.autolog(log_traces=True, log_traces_from_eval=False, log_evals=False, log_compiles=False)
    report = run.execute(
        configured,
        callbacks=(MLflowCallback(uri, "hotpot-tests"), StudyArtifactsCallback()),
        lm_factory=native_providers,
        decision_lm_factory=native_providers,
    )
    mlflow.flush_trace_async_logging()
    records = client.search_runs([experiment_id])
    parents = [record for record in records if record.data.tags.get("record_type") == "study"]
    assert len(parents) == 1
    parent = parents[0]
    assert len(records) == 13  # Study + 3 optimizations + 6 trials + 3 assessments.
    assert parent.info.status == "FINISHED" and parent.data.tags["status"] == "completed"
    assert all(
        record.data.tags.get("mlflow.parentRunId") == parent.info.run_id
        for record in records
        if record.info.run_id != parent.info.run_id
    )
    trials = [record for record in records if record.data.tags.get("record_type") == "trial"]
    assert len(trials) == 6
    assert all(record.data.params["seed"] == "3" for record in trials)
    assert all(record.data.params["architecture"] in run.architecture_catalog() for record in trials)
    assert all(record.data.metrics["answer_f1"] == record.data.metrics["supporting_f1"] == 100 for record in trials)
    optimizations = [record for record in records if record.data.tags.get("record_type") == "optimization"]
    assert len(optimizations) == 3
    assert all(
        record.data.metrics["heldout_answer_f1"] == record.data.metrics["best_answer_f1"] == 100
        for record in optimizations
    )
    assert parent.data.params["architecture_count"] == "192"
    assert set(report.artifacts) == {
        "curves.csv",
        "aggregate_curves.csv",
        "seed_panels.png",
        "seed_panels.svg",
        "aggregate_best_score.png",
        "aggregate_best_score.svg",
    }
    assert {"study.json", *("sampler-comparison/" + artifact for artifact in report.artifacts)} <= files(
        client, parent.info.run_id
    )
    uploaded = StudyReport.model_validate_json(
        Path(client.download_artifacts(parent.info.run_id, "study.json")).read_text()
    )
    assert uploaded == report
    traces = mlflow.search_traces(locations=[experiment_id], return_type="list")
    assert len(traces) == 2
    decision_trial_ids = {record.info.run_id for record in trials if record.data.params["sampler"] == "decision"}
    assert {trace.info.request_metadata["mlflow.sourceRun"] for trace in traces} == decision_trial_ids
    assert all(any("typesafe:" in str(span.attributes) for span in trace.data.spans) for trace in traces)
    assert mlflow.active_run() is None


def partial_report():
    return StudyReport(
        settings={"seeds": [1, 2], "trials": 3},
        seeds=(1, 2),
        trial_limit=3,
        portfolio_sha256="0" * 64,
        status="failed",
        runs=[
            OptimizationReport(
                seed=1,
                sampler="random",
                order=0,
                attempts=[
                    AttemptReport(number=0, state="FAIL"),
                    AttemptReport(number=1, state="COMPLETE", score=25, incumbent=25),
                    AttemptReport(number=2, state="PRUNED", incumbent=25),
                ],
            ),
            OptimizationReport(
                seed=2,
                sampler="random",
                order=0,
                attempts=[AttemptReport(number=0, state="COMPLETE", score=60, incumbent=60)],
            ),
        ],
    )


def test_partial_plot_csv_uses_actual_support_without_extending_finished_runs(tmp_path):
    callback = StudyArtifactsCallback()
    callback.record(Context("trial", tmp_path), AttemptReport(number=0, state="FAIL"))
    assert list(tmp_path.iterdir()) == []
    report = partial_report()
    stale = tmp_path / "foreign.png"
    stale.write_bytes(b"unrelated")
    callback.record(Context("study", tmp_path), report)
    assert stale.read_bytes() == b"unrelated" and stale.name not in report.artifacts
    with (tmp_path / "aggregate_curves.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    random = [row for row in rows if row["sampler"] == "random"]
    assert [row["scored_seeds"] for row in random] == ["1", "1", "1"]
    assert [row["mean_best_score"] for row in random] == ["60.0", "25.0", "25.0"]
    assert all(row["planned_seeds"] == "2" for row in random)
    assert all(row["mean_best_score"] == "" for row in rows if row["sampler"] != "random")
    with (tmp_path / "curves.csv").open(newline="", encoding="utf-8") as stream:
        recorded = list(csv.DictReader(stream))
    assert len(recorded) == 4
    assert [row["state"] for row in recorded] == ["FAIL", "COMPLETE", "PRUNED", "COMPLETE"]
    for name in report.artifacts:
        path = tmp_path / name
        assert path.is_file()
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_empty_failed_campaign_still_writes_honest_empty_plots(tmp_path):
    report = StudyReport(
        settings={"seeds": [9], "trials": 2},
        seeds=(9,),
        trial_limit=2,
        portfolio_sha256="0" * 64,
        status="failed",
    )
    StudyArtifactsCallback().record(Context("study", tmp_path), report)
    assert len(report.artifacts) == 6
    with (tmp_path / "aggregate_curves.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert all(row["scored_seeds"] == "0" and row["mean_best_score"] == "" for row in rows)


def test_callback_base_is_an_explicit_noop(tmp_path):
    callback = Callback()
    with callback.scope(Context("trial", tmp_path)):
        assert callback.record(Context("trial", tmp_path), AttemptReport(number=0, state="FAIL")) is None
