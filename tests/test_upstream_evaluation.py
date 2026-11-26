"""Retained M0 compatibility evidence for DSPy's real native evaluator."""

from threading import Lock

import dspy
import pytest


class Echo(dspy.Module):
    def forward(self, value):
        if value == "program-error":
            raise ValueError("failed before metric")
        return dspy.Prediction(value=value)


def examples(values):
    return [dspy.Example(value=value).with_inputs("value") for value in values]


@pytest.mark.parametrize("num_threads", [1, 4])
def test_native_evaluate_result_scale_and_metric_calls(num_threads):
    calls = []
    lock = Lock()

    def metric(example, prediction, trace=None):
        with lock:
            calls.append((example.value, prediction.value, trace))
        return float(example.value == prediction.value)

    result = dspy.Evaluate(devset=examples(range(16)), metric=metric, num_threads=num_threads)(Echo())
    assert result.score == 100.0
    assert len(result.results) == 16
    assert sorted(calls) == [(i, i, None) for i in range(16)]


@pytest.mark.parametrize("num_threads", [1, 4])
def test_native_caught_failure_counts_only_invoked_metrics(num_threads):
    calls = []
    lock = Lock()

    def metric(example, prediction):
        with lock:
            calls.append(example.value)
        if example.value == "metric-error":
            raise ValueError("failed inside metric")
        return 1.0

    evaluator = dspy.Evaluate(
        devset=examples(["ok", "program-error", "metric-error"]),
        metric=metric,
        num_threads=num_threads,
        max_errors=10,
    )
    result = evaluator(Echo())
    assert result.score == 33.33
    assert sorted(calls) == ["metric-error", "ok"]
    assert [score for _, _, score in result.results] == [1.0, 0.0, 0.0]


def test_native_max_errors_and_empty_dataset_are_explicit():
    evaluator = dspy.Evaluate(devset=examples(["program-error"]), metric=lambda *_: 1.0, max_errors=1)
    with pytest.raises(Exception, match="Execution cancelled"):
        evaluator(Echo())
    with pytest.raises(ValueError, match="at least one"):
        dspy.Evaluate(devset=[], metric=lambda *_: 1.0)(Echo())
