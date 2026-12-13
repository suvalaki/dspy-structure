"""Native MLflow failure summaries preserve denominators and raw artifacts."""

import json
from pathlib import Path

import mlflow
import optuna
import pytest
from mlflow.tracking import MlflowClient
from mlflow.tracking._tracking_service.utils import _get_store

from dspy_structure_cookbook_hotpotqa.callbacks import Context, MLflowCallback
from dspy_structure_cookbook_hotpotqa.error_policy import ExampleFailure
from dspy_structure_cookbook_hotpotqa.reporting import (
    AttemptReport,
    EvaluationReport,
    OptimizationReport,
    StudyReport,
)

PARSE = "dspy.utils.exceptions.AdapterParseError"
MESSAGE = "raw malformed response must remain artifact-only"


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    uri = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    mlflow.set_tracking_uri(uri)
    try:
        yield uri, MlflowClient(tracking_uri=uri)
    finally:
        while mlflow.active_run() is not None:
            mlflow.end_run(status="KILLED")
        _get_store(uri)._dispose_engine()
        mlflow.set_tracking_uri(previous)


def evaluation(size, types=()):
    return EvaluationReport(
        examples=size,
        valid_predictions=size - len(types),
        failed_examples=len(types),
        failures=tuple(
            ExampleFailure(index=index, example_id=f"row-{index}", exception_type=kind, message=MESSAGE, score=0)
            for index, kind in enumerate(types)
        ),
        answer_f1=0,
        answer_em=0,
        supporting_f1=0,
        supporting_em=0,
        joint_f1=0,
        joint_em=0,
    )


def attempt(number, score):
    return AttemptReport(number=number, state="COMPLETE", evaluation=score, score=score.answer_f1)


def record_one(uri, tmp_path, report, kind="heldout"):
    callback = MLflowCallback(uri, "failure-logging")
    with callback.scope(Context("study", tmp_path)):
        with callback.scope(Context(kind, tmp_path, 7, "decision", 0 if kind == "trial" else None)):
            identifier = mlflow.active_run().info.run_id
            callback.record(Context(kind, tmp_path, 7, "decision", 0 if kind == "trial" else None), report)
    return identifier


@pytest.mark.parametrize("kind", ["trial", "heldout"])
def test_mixed_failure_types_are_numeric_metrics_and_artifact_details(tracking, tmp_path, kind):
    uri, client = tracking
    score = evaluation(4, (PARSE, "builtins.ValueError"))
    report = attempt(0, score) if kind == "trial" else score
    identifier = record_one(uri, tmp_path, report, kind)
    record = client.get_run(identifier)
    assert record.data.metrics["evaluated_examples"] == 4
    assert record.data.metrics["failure_count"] == 2
    assert record.data.metrics["failure_rate"] == 0.5
    assert record.data.metrics["failure_count.adapter_parse_error"] == 1
    assert record.data.metrics["failure_rate.adapter_parse_error"] == 0.25
    assert record.data.metrics["failure_count.builtins.ValueError"] == 1
    assert record.data.metrics["failure_rate.builtins.ValueError"] == 0.25
    assert json.loads(record.data.tags["failure_modalities"]) == ["adapter_parse_error", "builtins.ValueError"]
    assert MESSAGE not in json.dumps(record.data.tags)
    assert "failures" not in record.data.metrics
    artifact = Path(client.download_artifacts(identifier, f"{kind}.json"))
    assert json.loads(artifact.read_text()) == report.model_dump(mode="json")
    assert MESSAGE in artifact.read_text()


def test_healthy_evaluation_logs_explicit_zero_parse_failure_metrics(tracking, tmp_path):
    uri, client = tracking
    record = client.get_run(record_one(uri, tmp_path, evaluation(5)))
    assert record.data.metrics["failure_count"] == record.data.metrics["failure_rate"] == 0
    assert record.data.metrics["failure_count.adapter_parse_error"] == 0
    assert record.data.metrics["failure_rate.adapter_parse_error"] == 0
    assert json.loads(record.data.tags["failure_modalities"]) == []


def test_zero_examples_omits_undefined_rates(tracking, tmp_path):
    uri, client = tracking
    record = client.get_run(record_one(uri, tmp_path, evaluation(0)))
    assert record.data.metrics["evaluated_examples"] == record.data.metrics["failure_count"] == 0
    assert not any("failure_rate" in name for name in record.data.metrics)


def test_optimization_rates_are_weighted_by_examples_and_keep_splits_separate(tracking, tmp_path):
    uri, client = tracking
    report = OptimizationReport(
        seed=7,
        sampler="decision",
        order=0,
        attempts=[attempt(0, evaluation(2, (PARSE,))), attempt(1, evaluation(8, (PARSE,)))],
        heldout=evaluation(4, ("builtins.ValueError",)),
    )
    record = client.get_run(record_one(uri, tmp_path, report, "optimization"))
    assert record.data.metrics["selection.evaluated_examples"] == 10
    assert record.data.metrics["selection.failure_count"] == 2
    assert record.data.metrics["selection.failure_rate"] == 0.2
    assert record.data.metrics["selection.failure_rate.adapter_parse_error"] == 0.2
    assert record.data.metrics["heldout.evaluated_examples"] == 4
    assert record.data.metrics["heldout.failure_rate"] == 0.25
    assert record.data.metrics["heldout.failure_rate.adapter_parse_error"] == 0
    assert json.loads(record.data.tags["failure_modalities"]) == ["adapter_parse_error", "builtins.ValueError"]


def test_study_aggregates_observed_examples_and_isolates_samplers(tracking, tmp_path):
    uri, client = tracking
    report = StudyReport(
        settings={},
        seeds=(7, 8),
        trial_limit=64,
        portfolio_sha256="0" * 64,
        status="failed",
        runs=[
            OptimizationReport(
                seed=7, sampler="random", order=0, attempts=[attempt(0, evaluation(2, (PARSE,)))], heldout=evaluation(4)
            ),
            OptimizationReport(
                seed=8,
                sampler="random",
                order=0,
                attempts=[attempt(0, evaluation(8, (PARSE,))), AttemptReport(number=1, state="FAIL")],
            ),
            OptimizationReport(
                seed=7,
                sampler="tpe",
                order=1,
                attempts=[attempt(0, evaluation(5, ("builtins.ValueError",)))],
                heldout=evaluation(2, (PARSE,)),
            ),
        ],
    )
    callback = MLflowCallback(uri, "partial-study")
    with callback.scope(Context("study", tmp_path)):
        identifier = mlflow.active_run().info.run_id
        callback.record(Context("study", tmp_path), report)
    record = client.get_run(identifier)
    assert record.data.metrics["selection.evaluated_examples"] == 15
    assert record.data.metrics["selection.failure_count"] == 3
    assert record.data.metrics["selection.failure_rate"] == 0.2
    assert record.data.metrics["random.selection.evaluated_examples"] == 10
    assert record.data.metrics["random.selection.failure_rate"] == 0.2
    assert record.data.metrics["tpe.selection.failure_rate"] == 0.2
    assert record.data.metrics["random.heldout.failure_rate"] == 0
    assert record.data.metrics["tpe.heldout.failure_rate"] == 0.5
    assert record.data.metrics["heldout.evaluated_examples"] == 6
    assert record.data.metrics["heldout.failure_rate"] == pytest.approx(1 / 6)
    assert not any(name.startswith("decision.") and "failure_rate" in name for name in record.data.metrics)


def test_custom_types_get_unique_safe_labels_and_exact_type_mapping(tracking, tmp_path):
    uri, client = tracking
    kinds = (
        "package_one.CustomError",
        "package_two.CustomError",
        "strange.<locals>.Bad[Error]",
        "large." + "Nested." * 40 + "Error",
    )
    record = client.get_run(record_one(uri, tmp_path, evaluation(len(kinds), kinds)))
    mapping = json.loads(record.data.tags["failure_types"])
    assert {kind for values in mapping.values() for kind in values} == set(kinds)
    labels = json.loads(record.data.tags["failure_modalities"])
    assert len(labels) == len(set(labels)) == len(kinds)
    assert "package_one.CustomError" in labels and "package_two.CustomError" in labels
    for label in labels:
        assert record.data.metrics[f"failure_count.{label}"] == 1
        assert record.data.metrics[f"failure_rate.{label}"] == pytest.approx(1 / len(kinds))


def test_fatal_exception_marks_run_without_faking_sample_failures(tracking, tmp_path):
    uri, client = tracking
    callback = MLflowCallback(uri, "fatal-run")
    error = ConnectionError("fatal network details stay out of tags")
    with pytest.raises(ConnectionError) as caught:
        with callback.scope(Context("study", tmp_path)):
            with callback.scope(Context("trial", tmp_path, 7, "decision", 0)):
                identifier = mlflow.active_run().info.run_id
                raise error
    assert caught.value is error
    record = client.get_run(identifier)
    assert record.info.status == "FAILED"
    assert record.data.tags["error_type"] == "builtins.ConnectionError"
    assert record.data.tags["failure_modality"] == "unhandled_exception"
    assert "fatal network details" not in json.dumps(record.data.tags)
    assert "failure_count" not in record.data.metrics


def test_fatal_tagging_targets_owned_run_when_application_changes_active_run(tracking, tmp_path):
    uri, client = tracking
    callback = MLflowCallback(uri, "owned-failure")
    error = ValueError("original application error")
    with pytest.raises(ValueError) as caught:
        with callback.scope(Context("study", tmp_path)):
            with callback.scope(Context("trial", tmp_path, 7, "decision", 0)):
                owned = mlflow.active_run().info.run_id
                unrelated = mlflow.start_run(nested=True, tags={"caller": "untouched"}).info.run_id
                before_tags = client.get_run(unrelated).data.tags
                raise error
    assert caught.value is error
    assert client.get_run(unrelated).data.tags == before_tags
    assert client.get_run(owned).data.tags["error_type"] == "builtins.ValueError"
    assert client.get_run(owned).data.tags["failure_modality"] == "unhandled_exception"
    assert any("cleanup" in note for note in error.__notes__)


def test_failure_tagging_error_does_not_replace_original_application_error(tracking, tmp_path, monkeypatch):
    uri, client = tracking
    callback = MLflowCallback(uri, "tagging-failure")
    error = ValueError("original error")

    def broken_tag(*args, **kwargs):
        raise OSError("tag write failed")

    with pytest.raises(ValueError) as caught:
        with callback.scope(Context("study", tmp_path)):
            with callback.scope(Context("trial", tmp_path, 7, "decision", 0)):
                identifier = mlflow.active_run().info.run_id
                monkeypatch.setattr(MlflowClient, "set_tag", broken_tag)
                raise error
    assert caught.value is error
    assert any("Failure tagging" in note and "OSError" in note for note in error.__notes__)
    assert client.get_run(identifier).info.status == "FAILED"


def test_pruning_is_killed_and_not_a_malformed_example(tracking, tmp_path):
    uri, client = tracking
    callback = MLflowCallback(uri, "pruned-failure")
    with callback.scope(Context("study", tmp_path)):
        with pytest.raises(optuna.TrialPruned):
            with callback.scope(Context("trial", tmp_path, 7, "tpe", 0)):
                identifier = mlflow.active_run().info.run_id
                raise optuna.TrialPruned("native pruning")
    record = client.get_run(identifier)
    assert record.info.status == "KILLED"
    assert record.data.tags["failure_modality"] == "pruned"
    assert record.data.tags["error_type"].endswith(".TrialPruned")
    assert "failure_count" not in record.data.metrics


def test_attempt_without_evaluation_has_no_sample_failure_rate(tracking, tmp_path):
    uri, client = tracking
    record = client.get_run(record_one(uri, tmp_path, AttemptReport(number=0, state="FAIL"), "trial"))
    assert record.data.metrics["evaluated_examples"] == record.data.metrics["failure_count"] == 0
    assert not any("failure_rate" in name for name in record.data.metrics)
