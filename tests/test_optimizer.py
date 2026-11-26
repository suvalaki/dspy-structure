"""End-to-end native Optuna search, budget, resume and replay invariants."""

import dspy
import optuna
import pytest

from dspy_structure import ComponentRegistry, DecisionSampler, ModuleChoice, StructuralOptimizer
from dspy_structure.budget import BudgetContractError
from dspy_structure.scoring import ScoringResult
from tests.test_upstream_decision import install_provider_response, provider_lm


class Number(dspy.Signature):
    """Transform a number."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Offset(dspy.Module):
    def __init__(self, offset=2):
        super().__init__()
        self.offset = offset
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return dspy.Prediction(y=x + self.offset)


class Nested(dspy.Module):
    def __init__(self):
        super().__init__()
        self.inner = ModuleChoice(Number, candidates=["bad", "good"])

    def forward(self, x):
        return self.inner(x=x)


class Student(dspy.Module):
    def __init__(self):
        super().__init__()
        self.choice = ModuleChoice(Number)

    def forward(self, x):
        return self.choice(x=x)


def metric(example, prediction, trace=None):
    return float(example.y == prediction.y)


@pytest.fixture
def data():
    return [dspy.Example(x=i, y=i + 2).with_inputs("x") for i in range(3)]


@pytest.fixture
def registry():
    components = ComponentRegistry()
    components.register(Number, lambda: Offset(0), id="bad")
    components.register(Number, Offset, id="good")
    components.register(Number, Nested, id="nested")
    return components


@pytest.mark.parametrize("sampler_type", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_real_native_samplers_return_actual_evaluated_winner_and_replay(registry, data, sampler_type):
    study = optuna.create_study(direction="maximize", sampler=sampler_type(seed=7))
    study.enqueue_trial({"root.a:choice": "nested", "root.a:choice::nested.a:inner": "good"})
    student = Student()
    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, metric=metric, study=study, max_full_evals=3, track_stats=True
    )
    winner = optimizer.compile(student, trainset=data, valset=data, n_trials=3)
    assert optimizer.study is study
    assert isinstance(student.choice, ModuleChoice)
    assert isinstance(winner.choice, Nested)
    assert winner.choice.inner.calls == len(data)
    assert study.best_value == 100.0
    assert study.best_trial.number == 0
    assert optimizer.budget.used == 3 * len(data)
    assert optimizer.stats["best_trial_number"] == 0
    assert study.best_trial.user_attrs["metric_calls"] == len(data)
    assert study.best_trial.user_attrs["metric_calls_reserved"] == len(data)
    assert study.best_trial.user_attrs["scoring_observations"] == {}
    assert study.best_trial.user_attrs["structural_selections"] == study.best_params
    assert study.best_trial.user_attrs["structural_occurrences"]
    reconstructed = optimizer.reconstruct(student, trial_number=study.best_trial.number)
    assert isinstance(reconstructed.choice, Nested)
    assert reconstructed.choice.inner.calls == 0
    assert reconstructed(x=4).y == winner(x=4).y == 6
    assert optimizer.budget.used == 3 * len(data)


@pytest.mark.parametrize(
    "kwargs,full_evals",
    [({}, 20), ({"auto": "light"}, 20), ({"auto": "medium"}, 50), ({"auto": "heavy"}, 100), ({"max_full_evals": 2}, 2)],
)
def test_primary_budget_modes_use_validation_set_equivalents(registry, data, kwargs, full_evals):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, **kwargs)
    optimizer.compile(Student(), trainset=data, n_trials=1)
    assert optimizer.budget.limit == full_evals * len(data)
    assert optimizer.budget.used == len(data)


def test_metric_budget_stops_without_partial_evaluation_or_extra_decision(registry, data):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, max_metric_calls=7)
    winner = optimizer.compile(Student(), trainset=data)
    assert winner is not None
    assert optimizer.budget.limit == 7
    assert optimizer.budget.used == 6
    assert len(optimizer.study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))) == 2


def test_student_without_choices_is_copied_and_evaluated_once(registry, data):
    student = Offset()
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, max_metric_calls=100)
    winner = optimizer.compile(student, trainset=data, n_trials=20)
    assert winner is not student
    assert winner.calls == len(data)
    assert student.calls == 0
    assert optimizer.budget.used == len(data)
    assert len(optimizer.study.trials) == 1
    assert optimizer.study.best_params == {}


def test_track_stats_false_retains_only_required_trial_observations(registry, data):
    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, metric=metric, max_full_evals=1, track_stats=False
    )
    winner = optimizer.compile(Student(), trainset=data)
    assert not optimizer.stats
    assert not hasattr(winner, "structural_stats")
    assert optimizer.study.best_trial.user_attrs["scoring_observations"] == {}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_full_evals": 0},
        {"max_metric_calls": -1},
        {"max_metric_calls": True},
        {"max_full_evals": 1.5},
        {"auto": "unknown"},
        {"auto": "light", "max_full_evals": 1},
        {"max_metric_calls": 3, "max_full_evals": 1},
    ],
)
def test_invalid_budget_configuration_fails_explicitly(registry, kwargs):
    with pytest.raises((TypeError, ValueError)):
        StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, **kwargs)


def test_constructor_requires_one_scoring_source_and_one_sampler_source(registry):
    with pytest.raises(ValueError):
        StructuralOptimizer(auto_discover=False, registry=registry)
    with pytest.raises(ValueError):
        StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, scoring=object())
    study = optuna.create_study(direction="maximize")
    with pytest.raises(ValueError):
        StructuralOptimizer(
            auto_discover=False, registry=registry, metric=metric, sampler=optuna.samplers.RandomSampler(), study=study
        )


@pytest.mark.parametrize("directions", [["minimize"], ["maximize", "maximize"]])
def test_non_scalar_maximize_studies_are_rejected(registry, directions):
    study = optuna.create_study(directions=directions)
    with pytest.raises(ValueError):
        StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, study=study)


def test_empty_evaluation_set_and_insufficient_budget_fail_before_search(registry, data):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, max_full_evals=1)
    with pytest.raises(ValueError):
        optimizer.compile(Student(), trainset=[])
    with pytest.raises(ValueError):
        optimizer.compile(Student(), trainset=data, valset=[])
    insufficient = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, max_metric_calls=1)
    with pytest.raises((ValueError, RuntimeError)):
        insufficient.compile(Student(), trainset=data)
    assert insufficient.budget.used == 0


@pytest.mark.parametrize("n_trials", [0, -1, True, 1.5])
def test_compile_rejects_invalid_native_trial_limits(registry, data, n_trials):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric)
    with pytest.raises(ValueError):
        optimizer.compile(Student(), trainset=data, n_trials=n_trials)


def test_reconstruct_rejects_missing_invalid_extra_or_inactive_params(registry, data):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, max_full_evals=1)
    optimizer.compile(Student(), trainset=data)
    for params in (
        {},
        {"root.a:choice": "unknown"},
        {"root.a:choice": "good", "inactive": "bad"},
        {"root.a:choice": "nested"},
    ):
        with pytest.raises((KeyError, ValueError)):
            optimizer.reconstruct(Student(), params=params)
    with pytest.raises(ValueError):
        optimizer.reconstruct(Student())
    with pytest.raises(ValueError):
        optimizer.reconstruct(Student(), trial_number=0, params={"root.a:choice": "good"})
    replay = optimizer.reconstruct(Student(), params={"root.a:choice": "good"})
    assert replay(x=3).y == 5


def test_resume_uses_native_historical_winner_and_current_run_budget(registry, data, tmp_path):
    storage_url = "sqlite:///" + (tmp_path / "optimizer.db").as_posix().replace("{", "{{").replace("}", "}}")
    storages = []
    try:
        initial_storage = optuna.storages.RDBStorage(storage_url)
        storages.append(initial_storage)
        study = optuna.create_study(storage=initial_storage, study_name="structural", direction="maximize")
        study.enqueue_trial({"root.a:choice": "good"})
        first = StructuralOptimizer(
            auto_discover=False, registry=registry, metric=metric, study=study, max_full_evals=1
        )
        assert first.compile(Student(), trainset=data)(x=1).y == 3
        restored_storage = optuna.storages.RDBStorage(storage_url)
        storages.append(restored_storage)
        resumed = optuna.load_study(storage=restored_storage, study_name="structural")
        resumed.enqueue_trial({"root.a:choice": "bad"})
        second = StructuralOptimizer(
            auto_discover=False, registry=registry, metric=metric, study=resumed, max_full_evals=1
        )
        historical_winner = second.compile(Student(), trainset=data)
        assert historical_winner(x=1).y == 3
        assert resumed.best_trial.number == 0
        assert second.budget.used == len(data)
        assert len(resumed.trials) == 2
        registry.register(Number, lambda: Offset(8), id="new")
        with pytest.raises(ValueError):
            StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, study=resumed).compile(
                Student(), trainset=data
            )
    finally:
        for storage in storages:
            storage.remove_session()
            storage.engine.dispose()


def test_resume_rejects_conflicting_study_identity(registry, data):
    study = optuna.create_study(direction="maximize")
    first = StructuralOptimizer(
        auto_discover=False,
        registry=registry,
        metric=metric,
        study=study,
        study_identity="dataset-v1",
        max_full_evals=1,
    )
    first.compile(Student(), trainset=data)
    second = StructuralOptimizer(
        auto_discover=False,
        registry=registry,
        metric=metric,
        study=study,
        study_identity="dataset-v2",
        max_full_evals=1,
    )
    with pytest.raises(ValueError):
        second.compile(Student(), trainset=data)


class VariableScoring:
    def estimate_metric_calls(self, context):
        return 3 if context.selections.get("root.a:choice") == "good" else 1

    def score(self, program, context):
        counted = context.budget.wrap(metric)
        objective = counted(context.valset[0], program(**context.valset[0].inputs()))
        return ScoringResult(objective, {"actual_samples": 1})


def test_custom_variable_scorer_releases_unused_reservations_and_retains_observations(registry, data):
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial({"root.a:choice": "good"})
    study.enqueue_trial({"root.a:choice": "bad"})
    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, scoring=VariableScoring(), study=study, max_metric_calls=4
    )
    winner = optimizer.compile(Student(), trainset=data, n_trials=2)
    assert winner(x=4).y == 6
    assert optimizer.budget.used == 2
    assert [trial.user_attrs["metric_calls_reserved"] for trial in study.trials] == [3, 1]
    assert [trial.user_attrs["metric_calls"] for trial in study.trials] == [1, 1]
    assert study.best_trial.user_attrs["scoring_observations"] == {"actual_samples": 1}


def test_custom_scorer_exception_records_actual_calls_and_releases_reservation(registry, data):
    class FailedScoring(VariableScoring):
        def score(self, program, context):
            super().score(program, context)
            raise RuntimeError("scoring failed")

    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, scoring=FailedScoring(), max_metric_calls=5)
    with pytest.raises(RuntimeError, match="scoring failed"):
        optimizer.compile(Student(), trainset=data)
    assert optimizer.budget.used == 1
    assert optimizer.budget.remaining == 4
    assert optimizer.study.trials[0].user_attrs["metric_calls"] == 1
    assert optimizer.study.trials[0].state is optuna.trial.TrialState.FAIL


def test_caught_custom_scorer_overflow_is_never_published(registry, data):
    class BreachedScoring(VariableScoring):
        def estimate_metric_calls(self, context):
            return 1

        def score(self, program, context):
            context.budget.consume()
            try:
                context.budget.consume()
            except BudgetContractError:
                pass
            return ScoringResult(1.0)

    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, scoring=BreachedScoring(), max_metric_calls=5
    )
    with pytest.raises(BudgetContractError):
        optimizer.compile(Student(), trainset=data)
    assert optimizer.budget.used == 1
    assert optimizer.study.trials[0].state is optuna.trial.TrialState.FAIL


@pytest.mark.parametrize("estimate", [0, -1, True, 1.5])
def test_custom_scorer_requires_positive_integer_bound(registry, data, estimate):
    class InvalidEstimate(VariableScoring):
        def estimate_metric_calls(self, context):
            return estimate

    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, scoring=InvalidEstimate(), max_metric_calls=5
    )
    with pytest.raises(ValueError):
        optimizer.compile(Student(), trainset=data)
    assert optimizer.budget.used == 0


def test_zero_actual_cost_scorer_is_still_bounded_by_native_trial_limit(registry, data):
    class NoCalls(VariableScoring):
        def estimate_metric_calls(self, context):
            return 1

        def score(self, program, context):
            return ScoringResult(1.0)

    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, scoring=NoCalls(), max_metric_calls=4)
    optimizer.compile(Student(), trainset=data)
    assert optimizer.budget.used == 0
    assert len(optimizer.study.trials) <= 4


def test_recursive_architecture_failure_is_pruned_and_no_valid_trial_is_explicit(data):
    class Recursive(dspy.Module):
        def __init__(self):
            super().__init__()
            self.child = ModuleChoice(Number)

    registry = ComponentRegistry()
    registry.register(Number, Recursive, id="recursive")
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, max_metric_calls=1)
    with pytest.raises(RuntimeError):
        optimizer.compile(ModuleChoice(Number), trainset=data[:1], n_trials=2)
    assert optimizer.budget.used == 0
    assert all(trial.state is optuna.trial.TrialState.PRUNED for trial in optimizer.study.trials)


def test_constructor_rejects_invalid_registry_scoring_identity_and_objective(registry):
    with pytest.raises(TypeError, match="registry"):
        StructuralOptimizer(auto_discover=False, registry=object(), metric=metric)
    with pytest.raises(TypeError, match="scoring"):
        StructuralOptimizer(auto_discover=False, registry=registry, scoring=object())
    with pytest.raises(TypeError, match="study_identity"):
        StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, study_identity=1)
    for description in (None, "", 1):
        with pytest.raises(ValueError, match="objective_description"):
            StructuralOptimizer(
                auto_discover=False, registry=registry, metric=metric, objective_description=description
            )


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf"), "1"])
def test_compile_rejects_invalid_native_timeout(registry, data, timeout):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric)
    with pytest.raises(ValueError, match="timeout"):
        optimizer.compile(Student(), trainset=data, timeout=timeout)


def test_compile_rejects_non_native_student(registry, data):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric)
    with pytest.raises(TypeError, match="student"):
        optimizer.compile(object(), trainset=data)


def test_custom_declared_cost_cannot_fit_is_pruned_before_any_metric(registry, data):
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial({"root.a:choice": "good"})
    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, scoring=VariableScoring(), study=study, max_metric_calls=1
    )
    with pytest.raises(RuntimeError, match="completed"):
        optimizer.compile(Student(), trainset=data)
    assert optimizer.budget.used == 0
    assert study.trials[0].state is optuna.trial.TrialState.PRUNED
    assert study.trials[0].user_attrs["metric_calls"] == 0


def test_custom_scorer_must_return_validated_scoring_result(registry, data):
    class WrongResult(VariableScoring):
        def score(self, program, context):
            return 100.0

    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, scoring=WrongResult(), max_metric_calls=5)
    with pytest.raises(TypeError, match="ScoringResult"):
        optimizer.compile(Student(), trainset=data)
    assert optimizer.budget.used == 0
    assert optimizer.budget.remaining == 5
    assert optimizer.study.trials[0].user_attrs["structural_error"] == "TypeError"


def test_custom_scorer_observations_are_revalidated_before_storage(registry, data):
    class MutatedResult(VariableScoring):
        def score(self, program, context):
            result = ScoringResult(1.0, {"examples": []})
            result.observations["examples"].append(object())
            return result

    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, scoring=MutatedResult(), max_metric_calls=5)
    with pytest.raises(ValueError, match="observations"):
        optimizer.compile(Student(), trainset=data)
    trial = optimizer.study.trials[0]
    assert trial.state is optuna.trial.TrialState.FAIL
    assert "scoring_observations" not in trial.user_attrs


def test_native_completed_study_without_structural_metadata_is_not_resumable(registry, data):
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda _: 1.0, n_trials=1)
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, study=study)
    with pytest.raises(ValueError, match="metadata"):
        optimizer.compile(Student(), trainset=data)


def test_historical_winner_returned_when_current_budget_cannot_fund_new_default_score(registry, data):
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial({"root.a:choice": "good"})
    first = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric, study=study, max_full_evals=1)
    first.compile(Student(), trainset=data)
    second = StructuralOptimizer(
        auto_discover=False, registry=registry, metric=metric, study=study, max_metric_calls=1, track_stats=True
    )
    replay = second.compile(Student(), trainset=data)
    assert replay(x=1).y == 3
    assert len(study.trials) == 1
    assert second.budget.used == 0
    assert second.stats["best_trial_number"] == 0


def test_reconstruct_before_compile_and_noncomplete_trial_boundaries(registry, data):
    optimizer = StructuralOptimizer(auto_discover=False, registry=registry, metric=metric)
    with pytest.raises(ValueError, match="No study"):
        optimizer.reconstruct(Student(), trial_number=0)
    assert optimizer.reconstruct(Student(), params={"root.a:choice": "good"})(x=1).y == 3
    optimizer.compile(Student(), trainset=data, n_trials=1)
    with pytest.raises(ValueError, match="completed"):
        optimizer.reconstruct(Student(), trial_number=99)
    optimizer.study.enqueue_trial({"root.a:choice": "good"})
    with pytest.raises(ValueError, match="completed"):
        optimizer.reconstruct(Student(), trial_number=1)


def test_optimizer_rejects_concurrent_compile_without_corrupting_active_run(registry, data):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered = Event()
    release = Event()

    class BlockingScoring:
        def estimate_metric_calls(self, context):
            return 1

        def score(self, program, context):
            entered.set()
            assert release.wait(timeout=10)
            context.budget.consume()
            return ScoringResult(1.0)

    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, scoring=BlockingScoring(), max_metric_calls=1
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(optimizer.compile, Student(), trainset=data)
        try:
            assert entered.wait(timeout=10)
            with pytest.raises(RuntimeError, match="already compiling"):
                optimizer.compile(Student(), trainset=data)
        finally:
            release.set()
        assert first.result(timeout=10) is not None
    assert optimizer.budget.used == 1


@pytest.mark.parametrize("route", ["jev", "generative"])
def test_full_semantic_compile_uses_native_probability_adapters_and_cleans_session(monkeypatch, registry, data, route):
    requests = install_provider_response(monkeypatch, {"bad": 0.0, "good": 1.0})
    lm = provider_lm(route)
    sampler = DecisionSampler(lm=lm, seed=3)
    student = Student()
    student.choice = ModuleChoice(Number, candidates=["bad", "good"])
    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, metric=metric, sampler=sampler, max_metric_calls=7, track_stats=True
    )
    try:
        winner = optimizer.compile(student, trainset=data)
        assert winner(x=1).y == 3
        assert optimizer.study.best_value == 100.0
        assert optimizer.budget.used == 6
        assert len(requests) == sampler.decision_calls == 2
        assert sampler._session is None
        assert sampler._catalog == {}
        replay = optimizer.reconstruct(student, trial_number=0)
        assert replay(x=5).y == 7
        assert len(requests) == 2
        assert optimizer.study.best_trial.user_attrs["decision_probabilities"]["root.a:choice"]["selected"] == "good"
    finally:
        lm.close()


def test_semantic_default_budget_precheck_avoids_unfunded_provider_calls(monkeypatch, registry, data):
    requests = install_provider_response(monkeypatch, {"bad": 0.0, "good": 1.0})
    lm = provider_lm("jev")
    sampler = DecisionSampler(lm=lm)
    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, metric=metric, sampler=sampler, max_metric_calls=1
    )
    try:
        with pytest.raises(RuntimeError, match="fund"):
            optimizer.compile(Student(), trainset=data)
        assert requests == []
        assert sampler.decision_calls == 0
        assert sampler._session is None
        assert sampler._catalog == {}
    finally:
        lm.close()


def test_semantic_invalid_native_evidence_fails_and_cleans_bound_state(monkeypatch, registry, data):
    requests = install_provider_response(monkeypatch, {"bad": -1.0, "good": 2.0})
    lm = provider_lm("jev")
    sampler = DecisionSampler(lm=lm)
    student = Student()
    student.choice = ModuleChoice(Number, candidates=["bad", "good"])
    optimizer = StructuralOptimizer(
        auto_discover=False, registry=registry, metric=metric, sampler=sampler, max_metric_calls=3
    )
    try:
        with pytest.raises(dspy.LMProviderError, match="probabilities"):
            optimizer.compile(student, trainset=data)
        assert len(requests) == 1
        assert optimizer.study.trials[0].state is optuna.trial.TrialState.FAIL
        assert optimizer.study.trials[0].user_attrs["metric_calls"] == 0
        assert optimizer.budget.used == 0
        assert sampler._session is None
        assert sampler._catalog == {}
    finally:
        lm.close()
