"""Real DSPy scoring parity and the custom scoring contract."""

from dataclasses import replace

import dspy
import numpy as np
import pytest

from dspy_structure.budget import BudgetContractError, MetricBudget
from dspy_structure.scoring import EvaluationContext, ProgramScoring, ScoringResult
from tests.test_upstream_evaluation import Echo, examples


def agreement(example, prediction, trace=None):
    return float(example.value == prediction.value)


@pytest.mark.parametrize("num_threads", [1, 4, None])
def test_program_scoring_native_parity_and_budget(num_threads):
    data = examples(range(17))
    context = EvaluationContext(trainset=data, valset=data, selections={"root": "echo"})
    scorer = ProgramScoring(agreement, num_threads=num_threads)
    native = dspy.Evaluate(devset=data, metric=agreement, num_threads=num_threads)(Echo())
    assert scorer.estimate_metric_calls(context) == len(data)
    budget = MetricBudget(len(data))
    with budget.reserve(len(data)) as reservation:
        score = scorer.score(Echo(), replace(context, budget=reservation))
    assert score.objective == native.score == 100.0
    assert score.observations == {}
    assert budget.used == len(data)
    assert context.budget is None


@pytest.mark.parametrize("num_threads", [1, 4])
def test_native_failure_semantics_count_actual_metrics(num_threads):
    data = examples(["ok", "program-error", "metric-error"])

    def metric(example, prediction):
        if example.value == "metric-error":
            raise ValueError("metric failure")
        return 1.0

    scorer = ProgramScoring(metric, num_threads=num_threads)
    budget = MetricBudget(len(data))
    with dspy.context(max_errors=10):
        with budget.reserve(len(data)) as reservation:
            result = scorer.score(Echo(), EvaluationContext(data, data, budget=reservation))
    assert result.objective == 33.33
    assert budget.used == 2
    assert budget.remaining == 1


def test_native_evaluator_cannot_hide_reservation_breach():
    data = examples(range(3))
    scorer = ProgramScoring(agreement, num_threads=1)
    budget = MetricBudget(1)
    with dspy.context(max_errors=10):
        with pytest.raises(BudgetContractError, match="caught"):
            with budget.reserve(1) as reservation:
                scorer.score(Echo(), EvaluationContext(data, data, budget=reservation))
    assert budget.used == 1


def test_native_evaluator_exception_releases_unused_reservation():
    data = examples(["program-error", "unused"])
    scorer = ProgramScoring(agreement, num_threads=1)
    budget = MetricBudget(2)
    with dspy.context(max_errors=1):
        with pytest.raises(Exception, match="Execution cancelled"):
            with budget.reserve(2) as reservation:
                scorer.score(Echo(), EvaluationContext(data, data, budget=reservation))
    assert budget.used == 0
    assert budget.remaining == 2


def test_scoring_requires_nonempty_data_and_reservation():
    scorer = ProgramScoring(agreement)
    with pytest.raises(ValueError, match="at least one"):
        scorer.estimate_metric_calls(EvaluationContext([], []))
    data = examples([1])
    with pytest.raises(BudgetContractError, match="active"):
        scorer.score(Echo(), EvaluationContext(data, data))


@pytest.mark.parametrize("num_threads", [0, -1, 1.5, True])
def test_scoring_rejects_bad_num_threads(num_threads):
    with pytest.raises(ValueError, match="positive integer"):
        ProgramScoring(agreement, num_threads=num_threads)


def test_scoring_rejects_noncallable_metric():
    with pytest.raises(TypeError, match="callable"):
        ProgramScoring(None)


@pytest.mark.parametrize(
    "objective", [float("nan"), float("inf"), float("-inf"), None, [], "1", True, 1j, np.array([1.0])]
)
def test_scoring_result_rejects_invalid_objective(objective):
    with pytest.raises(ValueError, match="objective"):
        ScoringResult(objective)


@pytest.mark.parametrize("observations", [[], {"bad": object()}, {"bad": float("nan")}, {"bad": {1, 2}}])
def test_scoring_result_rejects_non_json_observations(observations):
    with pytest.raises(ValueError, match="observations"):
        ScoringResult(1.0, observations)


def test_scoring_result_snapshots_observations():
    observations = {"successes": [1, 2], "note": None}
    result = ScoringResult(3, observations)
    observations["successes"].append(3)
    assert result.objective == 3.0
    assert result.observations == {"successes": [1, 2], "note": None}


def test_scoring_result_accepts_numpy_scalar_objective():
    assert ScoringResult(np.float64(3.0)).objective == 3.0


def test_custom_scorer_uses_same_budget_and_variable_upper_bound():
    class CustomScoring:
        def estimate_metric_calls(self, context):
            return 3 if context.selections["root"] == "thorough" else 2

        def score(self, program, context):
            metric = context.budget.wrap(agreement)
            result = metric(context.valset[0], program(**context.valset[0].inputs()))
            return ScoringResult(result, {"samples": 1})

    data = examples([1, 2, 3])
    scorer = CustomScoring()
    context = EvaluationContext(data, data, {"root": "thorough"}, {"root": "root"})
    budget = MetricBudget(3)
    with budget.reserve(scorer.estimate_metric_calls(context)) as reservation:
        result = scorer.score(Echo(), replace(context, budget=reservation))
    assert result.objective == 1.0
    assert result.observations == {"samples": 1}
    assert budget.used == 1
    assert budget.remaining == 2
