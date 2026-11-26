"""Ordinary native DSPy modules become structural choices by nominal typing."""

from typing import Annotated

import dspy
import optuna
import pytest

from dspy_structure import ComponentRegistry, ModuleChoice, StructuralOptimizer, TypedModule
from dspy_structure.errors import LegacyAPIWarning
from dspy_structure.resolver import ArchitectureExpansionError, has_choices, resolve
from examples.conditional import Adjust, Double, Identity, Offset, Transform


class GraphContract(dspy.Signature):
    """Unregistered outer contract for tests of stored child graphs."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class GraphRoot(TypedModule[GraphContract]):
    """Canonical contract for a container-only test graph."""


class OrdinaryStage(TypedModule[Transform]):
    def __init__(self):
        super().__init__()
        self.adjuster = dspy.Predict(Adjust)

    def forward(self, x):
        return self.adjuster(x=2 * x)


class OrdinaryProgram(TypedModule[Transform]):
    def __init__(self):
        super().__init__()
        self.stage = dspy.Predict(Transform)

    def forward(self, x):
        return self.stage(x=x)


class TypedComposite(TypedModule[Transform]):
    def forward(self, x):
        return dspy.Prediction(y=x)


def registry():
    result = ComponentRegistry()
    result.register(Transform, OrdinaryStage, id="staged")
    result.register(Transform, Double, id="double")
    result.register(Adjust, lambda: Offset(1), id="one")
    return result


def data():
    return [dspy.Example(x=x, y=2 * x + 1).with_inputs("x") for x in range(3)]


def agreement(example, prediction):
    return float(example.y == prediction.y)


def test_native_contract_nominal_and_conditional_resolution_without_placeholders():
    student = OrdinaryProgram()
    snapshot = registry().snapshot()
    params = {"root": "staged", "root::staged.a:adjuster": "one"}
    resolution = resolve(student, snapshot, optuna.trial.FixedTrial(params), auto_discover=True)
    assert resolution.program(x=10).y == 21
    assert resolution.selections == params
    assert isinstance(student.stage, dspy.Predict)
    assert student.stage.signature is Transform
    assert not has_choices(resolution.program)


@pytest.mark.parametrize("sampler_type", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_compile_ordinary_hierarchical_program_with_native_samplers(sampler_type):
    study = optuna.create_study(direction="maximize", sampler=sampler_type(seed=0))
    study.enqueue_trial({"root": "staged", "root::staged.a:adjuster": "one"})
    optimizer = StructuralOptimizer(registry=registry(), metric=agreement, study=study, max_full_evals=3)
    student = OrdinaryProgram()
    winner = optimizer.compile(student, trainset=data())
    assert optimizer.study.best_value == 100
    assert winner(x=10).y == 21
    replayed = optimizer.reconstruct(student, trial_number=optimizer.study.best_trial.number)
    assert replayed(x=10).y == 21


def test_selected_native_predictor_root_is_not_reselected_forever():
    components = ComponentRegistry()
    components.register(Transform, lambda: dspy.Predict(Transform), id="native")
    resolved = resolve(
        dspy.Predict(Transform), components.snapshot(), optuna.trial.FixedTrial({"root": "native"}), auto_discover=True
    )
    assert resolved.selections == {"root": "native"}
    assert isinstance(resolved.program, dspy.Predict)


def test_unregistered_native_contract_stays_fixed_and_no_schema_matching():
    class SameSchema(dspy.Signature):
        x: int = dspy.InputField()
        y: int = dspy.OutputField()

    original = dspy.Predict(SameSchema)
    resolved = resolve(original, registry().snapshot(), optuna.trial.FixedTrial({}), auto_discover=True)
    assert resolved.program.signature is SameSchema
    assert resolved.selections == {}
    assert not has_choices(original, registry().snapshot(), auto_discover=True)


def test_aliases_share_one_selection_and_one_concrete_instance():
    student = GraphRoot()
    student.first = dspy.Predict(Transform)
    student.second = student.first
    resolution = resolve(
        student, registry().snapshot(), optuna.trial.FixedTrial({"root.a:first": "double"}), auto_discover=True
    )
    assert resolution.program.first is resolution.program.second
    assert resolution.occurrences == {"root.a:first": "root.a:first", "root.a:second": "root.a:first"}


def test_later_annotated_alias_applies_contract_at_canonical_first_path():
    class Program(dspy.Module):
        signature = GraphContract
        second: Annotated[dspy.Module, Transform]

        def __init__(self):
            super().__init__()
            self.first = Identity()
            self.second = self.first

    with pytest.warns(LegacyAPIWarning):
        resolution = resolve(
            Program(), registry().snapshot(), optuna.trial.FixedTrial({"root.a:first": "double"}), auto_discover=True
        )
    assert resolution.program.first is resolution.program.second
    assert isinstance(resolution.program.first, Double)


@pytest.mark.parametrize("student", [TypedComposite(), dspy.Predict(Transform)])
def test_root_typed_native_modules_supported(student):
    result = resolve(student, registry().snapshot(), optuna.trial.FixedTrial({"root": "double"}), auto_discover=True)
    assert result.program(x=3).y == 6


def test_existing_explicit_mode_and_manual_opt_out():
    snapshot = registry().snapshot()
    student = OrdinaryProgram()
    result = resolve(student, snapshot, optuna.trial.FixedTrial({}), auto_discover=False)
    assert result.selections == {}
    assert isinstance(result.program.stage, dspy.Predict)
    explicit = resolve(ModuleChoice(Transform), snapshot, optuna.trial.FixedTrial({"root": "double"}))
    assert explicit.program(x=3).y == 6
    assert has_choices(student, snapshot, auto_discover=True)


def test_compiled_mode_identity_rejects_incompatible_resume():
    optimizer = StructuralOptimizer(registry=registry(), metric=agreement, max_full_evals=1)
    optimizer.compile(OrdinaryProgram(), trainset=data())
    other = StructuralOptimizer(
        registry=registry(), metric=agreement, study=optimizer.study, max_full_evals=1, auto_discover=False
    )
    with pytest.raises(ValueError, match="incompatible"):
        other.compile(OrdinaryProgram(), trainset=data())


def test_invalid_auto_flag_fails_explicitly():
    with pytest.raises(TypeError, match="auto_discover"):
        StructuralOptimizer(registry=registry(), metric=agreement, auto_discover="yes")


def test_automatic_detection_requires_fixed_portfolio_context():
    with pytest.raises(ValueError, match="registry snapshot"):
        has_choices(OrdinaryProgram(), auto_discover=True)


def test_recursive_ordinary_candidates_have_bounded_expansion():
    class Recursive(TypedModule[Transform]):
        def __init__(self):
            super().__init__()
            self.child = dspy.Predict(Transform)

    components = ComponentRegistry()
    components.register(Transform, Recursive, id="recursive")
    params = {"root": "recursive", "root::recursive.a:child": "recursive"}
    with pytest.raises(ArchitectureExpansionError, match="expansion"):
        resolve(
            dspy.Predict(Transform),
            components.snapshot(),
            optuna.trial.FixedTrial(params),
            auto_discover=True,
            max_depth=2,
        )
