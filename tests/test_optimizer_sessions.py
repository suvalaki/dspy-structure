"""Frozen study portfolios, validation-only compilation and scorer cost contracts."""

import dspy
import optuna
import pytest

import dspy_structure.discovery as discovery_module
import dspy_structure.optimizer as optimizer_module
import dspy_structure.registry as registry_module
from dspy_structure import (
    ComponentRegistry,
    ModuleChoice,
    ProgramScoring,
    ScoringResult,
    StructuralOptimizer,
    TypedModule,
    get_default_registry,
    register,
)
from dspy_structure.policy import fixed


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Unrelated(dspy.Signature):
    text: str = dspy.InputField()
    answer: str = dspy.OutputField()


class Increment(TypedModule[Contract]):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return dspy.Prediction(y=x + 1)


def metric(example, prediction):
    return float(example.y == prediction.y)


@pytest.fixture
def data():
    return [dspy.Example(x=x, y=x + 1).with_inputs("x") for x in range(3)]


@pytest.fixture
def registry():
    result = ComponentRegistry()
    result.register(Contract, Increment, id="increment")
    return result


def test_program_scoring_subclass_uses_its_declared_cost_instead_of_validation_size(registry, data):
    class OneExampleScoring(ProgramScoring):
        def estimate_metric_calls(self, context):
            return 1

        def score(self, program, context):
            example = context.valset[0]
            objective = context.budget.wrap(self.metric)(example, program(**example.inputs()))
            return ScoringResult(100.0 * objective)

    optimizer = StructuralOptimizer(registry=registry, scoring=OneExampleScoring(metric), max_metric_calls=1)
    winner = optimizer.compile(Increment(), valset=data)
    assert winner.calls == 1
    assert optimizer.study.best_value == 100.0
    assert optimizer.budget.used == 1
    assert optimizer.study.best_trial.user_attrs["metric_calls_reserved"] == 1


def test_validation_only_default_scoring_keeps_the_actual_evaluated_winner(registry, data):
    student = Increment()
    optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    winner = optimizer.compile(student, valset=data)
    assert winner.calls == 3
    assert student.calls == 0
    assert optimizer.study.best_value == 100.0
    assert optimizer.budget.used == 3


@pytest.mark.parametrize("source", ["validation", "training", "explicit_empty_training"])
def test_custom_scoring_context_defaults_missing_data_to_the_supplied_set(registry, data, source):
    class CaptureData(ProgramScoring):
        def score(self, program, context):
            self.trainset = context.trainset
            self.valset = context.valset
            return super().score(program, context)

    scoring = CaptureData(metric, num_threads=1)
    optimizer = StructuralOptimizer(registry=registry, scoring=scoring, max_full_evals=1)
    arguments = {
        "validation": {"valset": data},
        "training": {"trainset": data},
        "explicit_empty_training": {"trainset": [], "valset": data},
    }[source]
    optimizer.compile(Increment(), **arguments)
    assert scoring.valset == tuple(data)
    assert scoring.trainset == (() if source == "explicit_empty_training" else tuple(data))
    assert optimizer.budget.used == len(data)


@pytest.mark.parametrize("arguments", [{}, {"trainset": []}, {"valset": []}, {"trainset": [], "valset": []}])
def test_missing_or_empty_evaluation_data_fails_before_binding_a_study(registry, arguments):
    optimizer = StructuralOptimizer(registry=registry, metric=metric)
    with pytest.raises(ValueError, match="at least one example"):
        optimizer.compile(Increment(), **arguments)
    assert optimizer.study is None
    assert optimizer.budget is None


def test_historical_winner_restoration_uses_the_compile_snapshot_after_mid_score_registration(registry, data):
    class RegisterDuringScoring(ProgramScoring):
        mutate = False

        def score(self, program, context):
            if self.mutate:
                registry.register(Unrelated, lambda: dspy.Predict(Unrelated), id="new-unrelated")
                self.mutate = False
            return super().score(program, context)

    scoring = RegisterDuringScoring(metric, num_threads=1)
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial({"root": "increment"})
    optimizer = StructuralOptimizer(registry=registry, scoring=scoring, study=study, max_full_evals=1)
    optimizer.compile(Increment(), valset=data)
    scoring.mutate = True
    study.enqueue_trial({"root": "increment"})
    winner = optimizer.compile(Increment(), valset=data)
    assert [trial.value for trial in study.trials] == [100.0, 100.0]
    assert study.best_trial.number == 0
    assert winner.calls == 0  # Historical state is reconstructed, not falsely preserved.
    assert winner(x=1).y == 2
    assert optimizer.budget.used == 3
    assert registry.get("new-unrelated").signature is Unrelated
    assert optimizer.reconstruct(Increment(), trial_number=0)(x=1).y == 2


def test_default_global_imports_and_clear_do_not_change_a_bound_optimizer_portfolio(monkeypatch, data):
    current = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", current)
    current.register(Contract, Increment, id="increment")
    optimizer = StructuralOptimizer(metric=metric, max_full_evals=1)
    optimizer.compile(Increment(), valset=data)

    @register(id="unrelated-import")
    class NewImport(TypedModule[Unrelated]):
        def forward(self, text):
            raise AssertionError("Unrelated global imports must not alter an already bound study")

    assert get_default_registry().get("unrelated-import").factory is NewImport
    optimizer.compile(Increment(), valset=data)
    assert len(optimizer.study.trials) == 2
    assert optimizer.reconstruct(Increment(), trial_number=0)(x=1).y == 2
    current.clear()
    assert optimizer.reconstruct(Increment(), params={"root": "increment"})(x=1).y == 2
    optimizer.compile(Increment(), valset=data)
    assert len(optimizer.study.trials) == 3
    assert all(trial.params == {"root": "increment"} for trial in optimizer.study.trials)
    fresh = StructuralOptimizer(metric=metric, study=optimizer.study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        fresh.compile(Increment(), valset=data)


def test_new_optimizer_rejects_registry_drift_while_existing_optimizer_keeps_its_snapshot(registry, data):
    first = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    first.compile(Increment(), valset=data)
    registry.register(Unrelated, lambda: dspy.Predict(Unrelated), id="extra")
    assert first.reconstruct(Increment(), trial_number=0)(x=1).y == 2
    second = StructuralOptimizer(registry=registry, metric=metric, study=first.study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        second.reconstruct(Increment(), trial_number=0)


def test_reconstruction_before_study_binding_does_not_freeze_future_compilation(registry, data):
    optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    assert optimizer.reconstruct(Increment(), params={"root": "increment"})(x=1).y == 2
    registry.register(Contract, Increment, id="later")
    optimizer.compile(Increment(), valset=data)
    assert optimizer.study.best_trial.distributions["root"].choices == ("increment", "later")


def test_successful_existing_study_reconstruction_binds_the_portfolio_for_future_compile(registry, data):
    first = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    first.compile(Increment(), valset=data)
    resumed = StructuralOptimizer(registry=registry, metric=metric, study=first.study, max_full_evals=1)
    assert resumed.reconstruct(Increment(), trial_number=0)(x=1).y == 2
    registry.clear()
    assert resumed.compile(Increment(), valset=data)(x=1).y == 2
    assert len(first.study.trials) == 2
    assert resumed.budget.used == len(data)


def test_failed_existing_study_binding_can_retry_after_registry_configuration_is_repaired(registry, data):
    first = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    first.compile(Increment(), valset=data)
    repaired = ComponentRegistry()
    resumed = StructuralOptimizer(registry=repaired, metric=metric, study=first.study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        resumed.reconstruct(Increment(), trial_number=0)
    repaired.register(Contract, Increment, id="increment")
    assert resumed.reconstruct(Increment(), trial_number=0)(x=1).y == 2
    repaired.clear()
    assert resumed.reconstruct(Increment(), trial_number=0)(x=1).y == 2


def test_identity_ignores_inactive_placeholders_under_a_registered_replacement_boundary(registry, data):
    class Replaced(TypedModule[Contract]):
        def __init__(self):
            super().__init__()
            self.inactive = ModuleChoice(Unrelated)

        def forward(self, x):
            raise AssertionError("The original registered implementation is replaced before scoring")

    student = Replaced()
    optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    winner = optimizer.compile(student, valset=data)
    assert isinstance(winner, Increment)
    assert optimizer.study.best_params == {"root": "increment"}
    assert isinstance(student.inactive, ModuleChoice)


@pytest.mark.parametrize("typed", [True, False])
def test_schema_four_records_fixed_descent_policy_and_rejects_policy_changes(registry, data, typed):
    class Plain(dspy.Module):
        def forward(self, x):
            return dspy.Prediction(y=x + 1)

    student = fixed(Increment() if typed else Plain(), descend=False)
    optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    optimizer.compile(student, valset=data)
    identity = optimizer.study.user_attrs["dspy_structure_identity"]
    assert identity["schema"] == 4
    assert identity["fixed_modules"][0][-1] is False
    fixed(student, descend=True)
    with pytest.raises(ValueError, match="incompatible"):
        optimizer.compile(student, valset=data)
    assert len(optimizer.study.trials) == 1


def test_old_choice_policy_metadata_is_not_silently_resumed(registry, data):
    optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    optimizer.compile(Increment(), valset=data)
    identity = dict(optimizer.study.user_attrs["dspy_structure_identity"], schema=3)
    optimizer.study.set_user_attr("dspy_structure_identity", identity)
    resumed = StructuralOptimizer(registry=registry, metric=metric, study=optimizer.study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        resumed.compile(Increment(), valset=data)
    assert len(optimizer.study.trials) == 1


@pytest.mark.parametrize("n_trials", [1, 3])
def test_original_analysis_is_once_per_compile_while_copies_and_selected_branches_are_analyzed(
    registry, data, monkeypatch, n_trials
):
    student = Increment()
    analyses = []
    analyze = discovery_module._analyze_contracts

    def observe(program, **kwargs):
        analyses.append((program, kwargs.get("root_contract")))
        return analyze(program, **kwargs)

    # Observe real analysis at its implementation and the optimizer's imported
    # entry point. No contracts, traversal or native library behavior are faked.
    monkeypatch.setattr(discovery_module, "_analyze_contracts", observe)
    monkeypatch.setattr(optimizer_module, "_analyze_contracts", observe)
    optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=n_trials)
    optimizer.compile(student, valset=data, n_trials=n_trials)
    assert sum(program is student for program, _ in analyses) == 1
    assert sum(program is not student and contract is None for program, contract in analyses) >= n_trials
    assert sum(contract is Contract for _, contract in analyses) >= n_trials

    # A resumed historical winner needs replay after the new trials. It must
    # share this compilation's original preflight rather than re-analyzing it.
    optimizer.compile(student, valset=data, n_trials=n_trials)
    assert sum(program is student for program, _ in analyses) == 2
    assert len(optimizer.study.trials) == 2 * n_trials
    assert optimizer.study.best_trial.number == 0
    assert optimizer.budget.used == len(data) * n_trials

    optimizer.reconstruct(student, trial_number=0)
    assert sum(program is student for program, _ in analyses) == 3
    assert sum(program is not student and contract is None for program, contract in analyses) >= 2 * n_trials + 2
    assert sum(contract is Contract for _, contract in analyses) >= 2 * n_trials + 2
    assert student.calls == 0
