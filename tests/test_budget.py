"""Metric reservation invariants, including concurrent calls and failures."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from dspy_structure.budget import BudgetContractError, BudgetExhaustedError, MetricBudget


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, None])
def test_budget_rejects_invalid_limit(limit):
    with pytest.raises(ValueError, match="positive integer"):
        MetricBudget(limit)


@pytest.mark.parametrize("bound", [0, -1, 1.5, True, None])
def test_budget_rejects_invalid_reservation(bound):
    with pytest.raises(ValueError, match="positive integer"):
        MetricBudget(4).reserve(bound)


def test_reservation_prevents_overlap_and_releases_unused_capacity():
    budget = MetricBudget(10)
    with budget.reserve(8) as reservation:
        assert budget.remaining == 2
        with pytest.raises(BudgetExhaustedError, match="complete evaluation"):
            budget.reserve(3)
        reservation.consume()
        assert reservation.used == budget.used == 1
        assert budget.remaining == 2
        with budget.reserve(2) as other:
            other.consume()
        assert budget.used == 2
        assert budget.remaining == 1
    assert budget.remaining == 8
    reservation.close()
    assert budget.remaining == 8
    with pytest.raises(BudgetContractError, match="closed"):
        with reservation:
            pass


def test_failed_metric_counted_and_signature_preserved():
    budget = MetricBudget(2)
    calls = []

    def metric(example, prediction, trace=None):
        calls.append((example, prediction, trace))
        raise ValueError("metric error")

    with pytest.raises(ValueError, match="metric error"):
        with budget.reserve(2) as reservation:
            counted = reservation.wrap(metric)
            assert counted.__name__ == "metric"
            counted("example", "prediction", trace="trace")
    assert calls == [("example", "prediction", "trace")]
    assert budget.used == reservation.used == 1
    assert budget.remaining == 1


def test_sticky_breach_prevents_publishing_a_caught_partial_evaluation():
    budget = MetricBudget(1)
    calls = []
    with pytest.raises(BudgetContractError, match="breached"):
        with budget.reserve(1) as reservation:
            counted = reservation.wrap(lambda: calls.append("executed"))
            counted()
            with pytest.raises(BudgetContractError, match="exceeded"):
                counted()
    assert reservation.breached
    assert calls == ["executed"]
    assert budget.used == 1
    assert budget.remaining == 0


def test_closed_reservation_refuses_late_work_without_consuming_budget():
    budget = MetricBudget(5)
    reservation = budget.reserve(5)
    reservation.close()
    with pytest.raises(BudgetContractError, match="outlived"):
        reservation.consume()
    assert reservation.breached
    assert budget.used == 0
    assert budget.remaining == 5


def test_concurrent_overflow_never_executes_excess_metrics():
    budget = MetricBudget(25)
    calls = []
    reservation = budget.reserve(25)

    def attempt(_):
        try:
            reservation.wrap(lambda: calls.append(1))()
        except BudgetContractError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(attempt, range(100)))
    reservation.close()
    assert sum(results) == len(calls) == reservation.used == budget.used == 25
    assert budget.remaining == 0
    assert reservation.breached


def test_successful_wrap_return_value_and_unused_reservation():
    budget = MetricBudget(3)
    with budget.reserve(3) as reservation:
        assert reservation.wrap(lambda x, *, offset: x + offset)(2, offset=3) == 5
        assert not reservation.breached
    assert budget.remaining == 2
