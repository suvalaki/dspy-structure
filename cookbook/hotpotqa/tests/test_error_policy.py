"""Typed task-error scoring leaves native evaluation and fatal errors intact."""

import json
from pathlib import Path

import dspy
import mlflow
import pytest
from dspy.utils.exceptions import AdapterParseError
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

from dspy_structure_cookbook_hotpotqa import run
from dspy_structure_cookbook_hotpotqa.callbacks import Context, MLflowCallback
from dspy_structure_cookbook_hotpotqa.error_policy import ScoreFailure
from dspy_structure_cookbook_hotpotqa.first_task_trace import FirstTaskTrace


def malformed():
    return AdapterParseError("JSONAdapter", dspy.Signature("question -> answer"), "truncated output")


def examples():
    return [
        dspy.Example(
            example_id=f"qa-{index}",
            question=question,
            context=[("Page", ["The answer is right."])],
            answer="right",
            supporting_facts=[("Page", 0)],
        ).with_inputs("question", "context")
        for index, question in enumerate(("first", "second", "third"))
    ]


class Task(dspy.Module):
    def __init__(self, failures):
        super().__init__()
        self.failures = failures
        self.calls = []

    def forward(self, question, context):
        self.calls.append(question)
        if question in self.failures:
            raise self.failures[question]
        return dspy.Prediction(answer="right", supporting_facts=[("Page", 0)])


@pytest.mark.parametrize("failed", [("first",), ("second",), ("first", "second", "third")])
def test_failed_examples_stay_in_denominator_without_retries(failed, monkeypatch):
    task = Task({question: malformed() for question in failed})
    metric_calls = []
    native_metric = run.metric

    def observe(example, prediction):
        metric_calls.append(example.question)
        return native_metric(example, prediction)

    monkeypatch.setattr(run, "metric", observe)
    report = run.evaluate(task, examples(), error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0))
    assert task.calls == metric_calls == ["first", "second", "third"]
    assert report.examples == 3
    assert report.failed_examples == len(failed)
    assert report.valid_predictions == 3 - len(failed)
    assert report.answer_f1 == pytest.approx(100 * (3 - len(failed)) / 3)
    assert len(report.failures) == len(failed)
    expected_indices = [index for index, question in enumerate(("first", "second", "third")) if question in failed]
    assert [failure.index for failure in report.failures] == expected_indices
    assert [failure.example_id for failure in report.failures] == [f"qa-{index}" for index in expected_indices]
    assert all(failure.score == 0 for failure in report.failures)
    assert "AdapterParseError" in json.dumps(report.model_dump(mode="json"))
    assert "truncated output" in json.dumps(report.model_dump(mode="json"))


def test_nonzero_penalty_is_explicit_and_native_metric_is_fraction():
    report = run.evaluate(
        Task({"first": malformed()}),
        examples(),
        error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0.25),
    )
    assert report.answer_f1 == pytest.approx(75)
    assert report.failed_examples == 1


def test_default_remains_fail_fast():
    task = Task({"first": malformed()})
    with pytest.raises(AdapterParseError):
        run.evaluate(task, examples())
    assert task.calls == ["first"]


def test_metric_errors_are_not_handled_as_task_errors(monkeypatch):
    task = Task({})

    def broken_metric(example, prediction):
        raise malformed()

    monkeypatch.setattr(run, "metric", broken_metric)
    with pytest.raises(Exception, match=r"cancelled|truncated"):
        run.evaluate(task, examples(), error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0))
    assert task.calls == ["first"]


@pytest.mark.parametrize("fatal", [ValueError("program bug"), ConnectionError("service down"), KeyboardInterrupt()])
@pytest.mark.parametrize("at", ["first", "second"])
def test_unmatched_errors_propagate_even_after_handled_error(fatal, at):
    failures = {at: fatal}
    if at == "second":
        failures["first"] = malformed()
    task = Task(failures)
    with pytest.raises(type(fatal)) as caught:
        run.evaluate(task, examples(), error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0))
    assert caught.value is fatal
    assert task.calls == (["first"] if at == "first" else ["first", "second"])


@pytest.mark.parametrize("score", [-1, 1.1, float("nan"), float("inf"), True])
def test_bad_scores_are_rejected(score):
    with pytest.raises((TypeError, ValueError)):
        ScoreFailure(exceptions=(AdapterParseError,), score=score)


@pytest.mark.parametrize("exceptions", [(), (KeyboardInterrupt,), ("AdapterParseError",), [AdapterParseError]])
def test_exception_matcher_requires_explicit_exception_types(exceptions):
    with pytest.raises((TypeError, ValueError)):
        ScoreFailure(exceptions=exceptions, score=0)


@pytest.fixture
def traced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    previous_uri = mlflow.get_tracking_uri()
    previous_config = dict(AUTOLOGGING_INTEGRATIONS.get("dspy", {"disable": True}))
    previous_callbacks = list(dspy.settings.callbacks)
    previous_usage = dspy.settings.track_usage
    uri = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.create_experiment("failure-audit", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.dspy.autolog(log_traces=True, log_traces_from_eval=False, log_compiles=False, log_evals=False)
    try:
        yield experiment
    finally:
        mlflow.flush_trace_async_logging()
        while mlflow.active_run() is not None:
            mlflow.end_run(status="KILLED")
        mlflow.dspy.autolog(**previous_config)
        dspy.settings.configure(callbacks=previous_callbacks, track_usage=previous_usage)
        _get_store(uri)._dispose_engine()
        mlflow.set_tracking_uri(previous_uri)


@pytest.mark.parametrize("failed", ["first", "second"])
def test_first_audit_matches_handled_failure_without_stale_feedback(traced, tmp_path, failed):
    task = Task({failed: malformed()})
    with mlflow.start_run(experiment_id=traced):
        report = run.evaluate(
            task,
            examples(),
            callbacks=(FirstTaskTrace(),),
            context=Context("heldout", tmp_path, 7, "decision"),
            error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0),
        )
    assert report.failed_examples == 1
    assert task.calls == ["first", "second", "third"]
    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(locations=[traced], return_type="list")
    assert len(traces) == 1
    trace = traces[0]
    root = next(span for span in trace.data.spans if span.parent_id is None)
    assert root.name == "Task.forward" and root.inputs["question"] == "first"
    assert set(root.inputs) == {"question", "context"}
    assert root.status.status_code.value == ("ERROR" if failed == "first" else "OK")
    feedback = [a for a in trace.info.assessments if a.name == "metric"]
    reference = [a for a in trace.info.assessments if a.name == "expected_answer"]
    assert len(feedback) == len(reference) == 1
    assert feedback[0].feedback.value == (0 if failed == "first" else 1)
    assert reference[0].expectation.value == "right"


def test_annotation_errors_are_not_handled_as_task_errors(traced, tmp_path, monkeypatch):
    task = Task({})
    failure = malformed()

    def broken_annotation(**kwargs):
        raise failure

    monkeypatch.setattr(mlflow, "log_expectation", broken_annotation)
    with mlflow.start_run(experiment_id=traced):
        with pytest.raises(AdapterParseError) as caught:
            run.evaluate(
                task,
                examples(),
                callbacks=(FirstTaskTrace(),),
                context=Context("trial", tmp_path, 7, "random", 0),
                error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0),
            )
    assert caught.value is failure
    assert task.calls == ["first"]


def test_policy_reaches_all_samplers_and_heldout_with_native_errors(traced, hotpot_settings, native_providers):
    settings = hotpot_settings(trials=1)
    native_providers.task_content = "{}"
    logging = MLflowCallback(mlflow.get_tracking_uri(), "failure-policy-runner")
    report = run.execute(
        settings,
        callbacks=(logging, FirstTaskTrace()),
        error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0),
        lm_factory=native_providers,
        decision_lm_factory=native_providers,
    )
    assert report.status == "completed"
    assert {r.sampler for r in report.runs} == {"random", "tpe", "decision"}
    for search in report.runs:
        assert len(search.attempts) == 1
        assert search.attempts[0].state == "COMPLETE"
        assert search.best_score == search.heldout.answer_f1 == 0
        for evaluation in (search.attempts[0].evaluation, search.heldout):
            assert evaluation.examples == evaluation.failed_examples == 2
            assert evaluation.valid_predictions == 0
    assert "AdapterParseError" in json.dumps(report.error_policy.model_dump(mode="json"))
    experiment = mlflow.MlflowClient().get_experiment_by_name("failure-policy-runner").experiment_id
    client = mlflow.MlflowClient()
    records = client.search_runs([experiment])
    evaluations = [record for record in records if record.data.tags.get("record_type") in {"trial", "heldout"}]
    assert len(evaluations) == 6
    for record in evaluations:
        assert record.data.metrics["failed_examples"] == 2
        assert "failures" not in record.data.metrics
        kind = record.data.tags["record_type"]
        artifact = client.download_artifacts(record.info.run_id, f"{kind}.json")
        details = json.loads(Path(artifact).read_text(encoding="utf-8"))
        evaluation = details["evaluation"] if kind == "trial" else details
        assert len(evaluation["failures"]) == 2
    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(locations=[experiment], return_type="list")
    task_traces = [trace for trace in traces if trace.info.tags.get("trace_role") == "task"]
    assert len(task_traces) == 6
    assert sorted(trace.info.tags["split"] for trace in task_traces) == ["heldout"] * 3 + ["selection"] * 3
    for trace in task_traces:
        assert [a.feedback.value for a in trace.info.assessments if a.name == "metric"] == [0]
    assert any(trace.info.tags.get("trace_role") != "task" for trace in traces)
