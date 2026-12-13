"""Conditional reporting observes real evaluation rows without changing selection."""

import json

import dspy
import mlflow
import optuna
import pytest
from dspy.evaluate import EvaluationResult
from dspy.utils.exceptions import AdapterParseError
from mlflow.tracking import MlflowClient
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

from dspy_structure_cookbook_hotpotqa import run
from dspy_structure_cookbook_hotpotqa.callbacks import Context, MLflowCallback
from dspy_structure_cookbook_hotpotqa.data import load_data
from dspy_structure_cookbook_hotpotqa.error_policy import FailedPrediction, ScoreFailure
from dspy_structure_cookbook_hotpotqa.first_task_trace import FirstTaskTrace
from dspy_structure_cookbook_hotpotqa.objective_reporting import (
    ConditionalObjective,
    ObjectiveObservation,
    mean_score,
)
from dspy_structure_cookbook_hotpotqa.portfolio import build_comparison
from dspy_structure_cookbook_hotpotqa.reporting import AttemptReport, EvaluationReport, OptimizationReport


def observation(score, *, failed=False, expected=1, predicted=1):
    prediction = (
        FailedPrediction(ValueError("handled task error"), score) if failed else dspy.Prediction(value=predicted)
    )
    return ObjectiveObservation(dspy.Example(expected=expected), prediction, score)


def test_conditional_mean_excludes_handled_errors_but_retains_wrong_answers_and_penalties():
    rows = [observation(1), observation(0, predicted=0), observation(0.25, failed=True)]
    result = ConditionalObjective(scale=100)(rows)
    assert result.value == pytest.approx(125 / 3)
    assert result.conditional_value == 50
    assert result.examples == 3 and result.successful_examples == 2
    assert mean_score(rows) == pytest.approx(1.25 / 3)


@pytest.mark.parametrize(
    "rows,full,conditional,size,successful",
    [
        ([], None, None, 0, 0),
        ([observation(0.2, failed=True)], 0.2, None, 1, 0),
        ([observation(0), observation(1)], 0.5, 0.5, 2, 2),
        ([observation(-20), observation(200)], 90, 90, 2, 2),
    ],
)
def test_empty_all_failed_healthy_and_unbounded_objectives(rows, full, conditional, size, successful):
    result = ConditionalObjective()(rows)
    assert (result.value, result.conditional_value, result.examples, result.successful_examples) == (
        full,
        conditional,
        size,
        successful,
    )


def test_custom_reducer_receives_original_examples_predictions_and_scores():
    rows = [
        observation(0.25, expected=5, predicted=2),
        observation(0.1, failed=True),
        observation(1, expected=9, predicted=3),
    ]
    calls = []

    def weighted_distance(items):
        calls.append(tuple(items))
        return sum(item.example.expected * getattr(item.prediction, "value", 0) for item in items) / len(items)

    result = ConditionalObjective(aggregate=weighted_distance, scale=2)(rows)
    assert result.value == pytest.approx(74 / 3)
    assert result.conditional_value == 37
    assert calls == [tuple(rows), (rows[0], rows[2])]
    assert calls[0][0].example is rows[0].example and calls[0][0].prediction is rows[0].prediction


@pytest.mark.parametrize("scale", [0, -1, float("inf"), float("nan"), True])
def test_scale_must_be_positive_finite_number(scale):
    with pytest.raises((TypeError, ValueError)):
        ConditionalObjective(scale=scale)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), float("-inf")])
def test_nonfinite_reducer_results_are_rejected(value):
    with pytest.raises((TypeError, ValueError)):
        ConditionalObjective(aggregate=lambda rows: value)([observation(1)])


def test_reducer_errors_propagate_without_being_reclassified():
    error = RuntimeError("reducer bug")

    def broken(rows):
        raise error

    with pytest.raises(RuntimeError) as caught:
        ConditionalObjective(aggregate=broken)([observation(1)])
    assert caught.value is error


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


def evaluation(rows):
    return EvaluationReport(
        examples=len(rows),
        valid_predictions=sum(not isinstance(row.prediction, FailedPrediction) for row in rows),
        answer_f1=0,
        answer_em=0,
        supporting_f1=0,
        supporting_em=0,
        joint_f1=0,
        joint_em=0,
        objective_summary=ConditionalObjective(scale=100)(rows),
    )


def logged(tracking, tmp_path, report, kind, *, configured=True):
    uri, client = tracking
    callback = MLflowCallback(
        uri, "conditional-objective", objective=ConditionalObjective(scale=100) if configured else None
    )
    context = Context(kind, tmp_path, 7, "random", 0 if kind == "trial" else None)
    with callback.scope(Context("study", tmp_path)):
        with callback.scope(context):
            identifier = mlflow.active_run().info.run_id
            callback.record(context, report)
    return client.get_run(identifier)


@pytest.mark.parametrize("kind", ["trial", "heldout"])
def test_native_mlflow_logs_generic_values_and_serializes_summary(tracking, tmp_path, kind):
    report = evaluation([observation(1), observation(0), observation(0.25, failed=True)])
    payload = AttemptReport(number=0, state="COMPLETE", score=41, evaluation=report) if kind == "trial" else report
    record = logged(tracking, tmp_path, payload, kind)
    assert record.data.metrics["objective"] == pytest.approx(125 / 3)
    assert record.data.metrics["conditional_objective"] == 50
    assert record.data.metrics["objective_examples"] == 3
    assert record.data.metrics["conditional_objective_examples"] == 2
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report
    artifact = tracking[1].download_artifacts(record.info.run_id, f"{kind}.json")
    with open(artifact, encoding="utf-8") as stream:
        saved = json.load(stream)
    assert "objective_summary" in (saved["evaluation"] if kind == "trial" else saved)


@pytest.mark.parametrize("rows", [[], [observation(0.25, failed=True)]])
def test_undefined_conditional_metric_is_omitted_not_logged_as_none(tracking, tmp_path, rows):
    record = logged(tracking, tmp_path, evaluation(rows), "heldout")
    assert "conditional_objective" not in record.data.metrics
    assert record.data.metrics["conditional_objective_examples"] == 0
    assert ("objective" in record.data.metrics) == bool(rows)


def test_summary_uses_primary_winner_and_does_not_invent_a_pooled_reducer(tracking, tmp_path):
    winner = evaluation([observation(0.6), observation(0.6)])
    other = evaluation([observation(1), observation(0, failed=True)])
    heldout = evaluation([observation(0.4), observation(0, failed=True)])
    report = OptimizationReport(
        seed=7,
        sampler="random",
        order=0,
        best_architecture="primary",
        best_score=60,
        attempts=[
            AttemptReport(number=0, state="COMPLETE", architecture="primary", score=60, evaluation=winner),
            AttemptReport(number=1, state="COMPLETE", architecture="conditional", score=50, evaluation=other),
        ],
        heldout=heldout,
    )
    record = logged(tracking, tmp_path, report, "optimization")
    assert record.data.metrics["best_objective"] == record.data.metrics["best_conditional_objective"] == 60
    assert record.data.metrics["heldout_objective"] == 20
    assert record.data.metrics["heldout_conditional_objective"] == 40
    assert "conditional_objective" not in record.data.metrics


def test_no_reporting_is_added_without_explicit_configuration(tracking, tmp_path):
    report = evaluation([observation(1)])
    report.objective_summary = None
    record = logged(tracking, tmp_path, report, "heldout", configured=False)
    assert not any("objective" in key for key in record.data.metrics)
    callback = MLflowCallback(tracking[0], "unconfigured")

    def evaluator(program, examples):
        return None

    assert callback.evaluation(Context("heldout", tmp_path), evaluator) is evaluator


def test_evaluation_hook_uses_existing_native_result_once(tracking, tmp_path):
    rows = [observation(1), observation(0.2, failed=True)]
    result = EvaluationResult(score=60, results=[(row.example, row.prediction, row.score) for row in rows])
    calls = []

    def evaluate(program, examples):
        calls.append((program, examples))
        return result

    callback = MLflowCallback(tracking[0], "existing-native-result", objective=ConditionalObjective(scale=100))
    program, examples = object(), [row.example for row in rows]
    received = callback.evaluation(Context("trial", tmp_path, 7, "random", 0), evaluate)(program, examples)
    assert received is result
    assert calls == [(program, examples)]
    assert received.objective_summary.value == 60
    assert received.objective_summary.conditional_value == 100


def test_real_evaluation_reports_once_scored_rows_without_extra_task_or_metric_calls(tracking, tmp_path, monkeypatch):
    calls, metric_calls = [], []

    class Task(dspy.Module):
        def forward(self, question):
            calls.append(question)
            if question == "failed":
                raise AdapterParseError("JSONAdapter", dspy.Signature("question -> answer"), "truncated")
            return dspy.Prediction(answer="wrong" if question == "wrong" else "right", supporting_facts=[])

    examples = [
        dspy.Example(question=question, context=[], answer="right", supporting_facts=[]).with_inputs("question")
        for question in ("right", "wrong", "failed")
    ]
    original_metric = run.metric

    def metric(example, prediction):
        metric_calls.append(example.question)
        return original_metric(example, prediction)

    monkeypatch.setattr(run, "metric", metric)
    callback = MLflowCallback(tracking[0], "actual-evaluation", objective=ConditionalObjective(scale=100))
    report = run.evaluate(
        Task(),
        examples,
        callbacks=(callback,),
        context=Context("heldout", tmp_path, 7, "random"),
        error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0.25),
    )
    assert calls == metric_calls == ["right", "wrong", "failed"]
    assert report.objective_summary.value == pytest.approx(report.answer_f1)
    assert report.objective_summary.conditional_value == 50
    assert report.objective_summary.successful_examples == 2


def test_reporting_preserves_native_task_cache_across_fresh_builds(
    tracking, tmp_path, hotpot_settings, native_providers
):
    settings = hotpot_settings()
    portfolio = build_comparison()
    example = load_data(settings.data_file, selection_size=2, test_size=2, seed=3).selection[0]
    callback = MLflowCallback(tracking[0], "native-cache", objective=ConditionalObjective(scale=100))
    task = native_providers(settings.task)
    reports = []
    try:
        with dspy.context(lm=task, adapter=dspy.JSONAdapter()):
            for number in range(2):
                program = portfolio.registry.build(
                    portfolio.root_signature, optuna.trial.FixedTrial({"root": "all-raw-direct-none"})
                )
                reports.append(
                    run.evaluate(
                        program,
                        [example],
                        callbacks=(callback,),
                        context=Context("trial", tmp_path, 7, "random", number),
                    )
                )
                assert len(native_providers.requests) == 1
    finally:
        task.close()
    assert reports[0].objective_summary == reports[1].objective_summary
    assert reports[0].objective_summary.value == reports[0].objective_summary.conditional_value == 100


def test_reducer_identity_supports_functions_and_callable_objects():
    class Reducer:
        def __call__(self, rows):
            return mean_score(rows)

    for reducer in (mean_score, Reducer()):
        source = reducer if reducer is mean_score else Reducer
        description = ConditionalObjective(aggregate=reducer, scale=100).describe()
        assert description.aggregate == f"{source.__module__}.{source.__qualname__}"
        assert description.scale == 100
    with pytest.raises(TypeError, match="callable"):
        ConditionalObjective(aggregate=None)


def test_execute_records_explicit_reporting_descriptor(tracking, hotpot_settings, native_providers):
    objective = ConditionalObjective(scale=100)
    callback = MLflowCallback(tracking[0], "study-descriptor", objective=objective)
    report = run.execute(
        hotpot_settings(trials=1),
        callbacks=(callback,),
        lm_factory=native_providers,
        decision_lm_factory=native_providers,
    )
    assert report.objective_reporting == objective.describe()
    assert report.model_dump(mode="json")["objective_reporting"] == objective.describe().model_dump(mode="json")


def test_duplicate_reporting_callbacks_fail_before_model_construction(tracking, hotpot_settings):
    callbacks = tuple(MLflowCallback(tracking[0], "duplicate", objective=ConditionalObjective()) for _ in range(2))

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid reporting configuration must not construct clients")

    with pytest.raises(ValueError, match="Only one"):
        run.execute(hotpot_settings(), callbacks=callbacks, lm_factory=forbidden, decision_lm_factory=forbidden)


def test_reporting_and_first_task_trace_do_not_repeat_task_or_metric(tracking, tmp_path, monkeypatch):
    previous = dict(AUTOLOGGING_INTEGRATIONS.get("dspy", {"disable": True}))
    callbacks, usage = list(dspy.settings.callbacks), dspy.settings.track_usage
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    calls, metric_calls = [], []

    class Task(dspy.Module):
        def forward(self, question):
            calls.append(question)
            if question == "failed":
                raise AdapterParseError("JSONAdapter", dspy.Signature("question -> answer"), "truncated")
            return dspy.Prediction(answer="right", supporting_facts=[])

    original_metric = run.metric

    def metric(example, prediction):
        metric_calls.append(example.question)
        return original_metric(example, prediction)

    monkeypatch.setattr(run, "metric", metric)
    examples = [
        dspy.Example(question=question, context=[], answer="right", supporting_facts=[]).with_inputs("question")
        for question in ("failed", "right")
    ]
    logger = MLflowCallback(tracking[0], "first-task-conditional", objective=ConditionalObjective(scale=100))
    context = Context("trial", tmp_path, 7, "random", 0)
    mlflow.dspy.autolog(log_traces=True, log_traces_from_eval=False, log_compiles=False, log_evals=False)
    try:
        with logger.scope(Context("study", tmp_path)):
            with logger.scope(context):
                identifier = mlflow.active_run().info.run_id
                report = run.evaluate(
                    Task(),
                    examples,
                    callbacks=(logger, FirstTaskTrace()),
                    context=context,
                    error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0),
                )
        mlflow.flush_trace_async_logging()
        traces = mlflow.search_traces(
            locations=[tracking[1].get_run(identifier).info.experiment_id], return_type="list"
        )
        assert len(traces) == 1
        assert calls == metric_calls == ["failed", "right"]
        assert report.objective_summary.value == 50 and report.objective_summary.conditional_value == 100
        assert report.objective_summary.examples == 2 and report.objective_summary.successful_examples == 1
    finally:
        mlflow.flush_trace_async_logging()
        mlflow.dspy.autolog(**previous)
        dspy.settings.configure(callbacks=callbacks, track_usage=usage)
