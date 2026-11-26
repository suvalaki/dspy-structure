"""Independent regressions for automatic typing across native integrations."""

from collections import namedtuple

import dspy
import optuna
import pytest

from dspy_structure import ComponentRegistry, DecisionSampler, ScoringResult, StructuralOptimizer
from dspy_structure.resolver import resolve
from examples.offline_provider import offline_decision_lm


class Contract(dspy.Signature):
    """Transform an integer deterministically."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class ChildContract(dspy.Signature):
    """Apply a child integer transformation."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class GraphContract(dspy.Signature):
    """Unregistered contract keeps container-only test roots fixed."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Scale(dspy.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return dspy.Prediction(y=self.factor * x)


class TupleBranch(dspy.Module):
    signature = Contract

    def __init__(self):
        super().__init__()
        self.steps = (dspy.Predict(ChildContract),)

    def forward(self, x):
        return self.steps[0](x=x)


def components():
    registry = ComponentRegistry()
    registry.register(Contract, lambda: Scale(1), id="one")
    registry.register(Contract, lambda: Scale(2), id="two")
    registry.register(Contract, TupleBranch, id="branch")
    registry.register(ChildContract, lambda: Scale(2), id="child")
    return registry


def test_ordinary_predictors_inside_mixed_tuple_containers_are_resolved():
    student = dspy.Module()
    student.signature = GraphContract
    student.steps = (dspy.Predict(Contract), {"next": dspy.Predict(Contract)})
    params = {"root.a:steps.i:0": "two", "root.a:steps.i:1.k:s:next": "one"}
    result = resolve(student, components().snapshot(), optuna.trial.FixedTrial(params), auto_discover=True)
    assert result.selections == params
    assert type(result.program.steps) is tuple
    assert result.program.steps[0](x=5).y == 10
    assert result.program.steps[1]["next"](x=5).y == 5
    assert isinstance(student.steps[0], dspy.Predict)


def test_ordinary_alias_in_tuple_and_dict_uses_canonical_first_occurrence():
    student = dspy.Module()
    student.signature = GraphContract
    predictor = dspy.Predict(Contract)
    student.steps = (predictor,)
    student.mirror = {"alias": predictor}
    params = {"root.a:steps.i:0": "two"}
    result = resolve(student, components().snapshot(), optuna.trial.FixedTrial(params), auto_discover=True)
    assert result.selections == params
    assert result.program.steps[0] is result.program.mirror["alias"]
    assert result.occurrences == {
        "root.a:steps.i:0": "root.a:steps.i:0",
        "root.a:mirror.k:s:alias": "root.a:steps.i:0",
    }


def test_selected_composite_root_is_fulfilled_and_tuple_child_is_conditional():
    params = {"root": "branch", "root::branch.a:steps.i:0": "child"}
    result = resolve(
        dspy.Predict(Contract), components().snapshot(), optuna.trial.FixedTrial(params), auto_discover=True
    )
    assert result.selections == params
    assert isinstance(result.program, TupleBranch)
    assert result.program(x=5).y == 10
    leaf = resolve(
        dspy.Predict(Contract), components().snapshot(), optuna.trial.FixedTrial({"root": "one"}), auto_discover=True
    )
    assert leaf.selections == {"root": "one"}
    assert leaf.program(x=5).y == 5


def test_selected_native_predictor_prototype_keeps_state_without_root_reselection():
    prototype = dspy.Predict(Contract)
    prototype.demos = [dspy.Example(x=3, y=6).with_inputs("x")]
    prototype._compiled = True
    registry = ComponentRegistry()
    registry.register_module(Contract, prototype, id="native")
    result = resolve(
        dspy.Predict(Contract), registry.snapshot(), optuna.trial.FixedTrial({"root": "native"}), auto_discover=True
    )
    assert result.selections == {"root": "native"}
    assert result.program is not prototype
    assert result.program.signature is Contract
    assert result.program._compiled
    assert result.program.demos == prototype.demos
    assert result.program.demos is not prototype.demos


@pytest.mark.parametrize("key", [True, ("unsupported",)])
def test_automatic_predictor_under_unsupported_structural_dictionary_key_fails(key):
    student = dspy.Module()
    student.signature = GraphContract
    student.items = {key: dspy.Predict(Contract)}
    with pytest.raises(TypeError, match="string or integer keys"):
        resolve(student, components().snapshot(), optuna.trial.FixedTrial({}), auto_discover=True)


def test_automatic_predictor_in_native_visible_custom_tuple_fails_explicitly():
    wrapper = namedtuple("Wrapper", ["child"])
    student = dspy.Module()
    student.signature = GraphContract
    student.wrapper = wrapper(dspy.Predict(Contract))
    # Native traversal sees tuple subclasses, but resolver only rebuilds plain
    # tuples. An eligible child must not silently escape structural selection.
    assert any(module is student.wrapper.child for _, module in student.named_sub_modules())
    with pytest.raises(TypeError, match="unsupported container"):
        resolve(student, components().snapshot(), optuna.trial.FixedTrial({}), auto_discover=True)


def test_semantic_optimizer_compiles_ordinary_predictor_without_placeholder_or_task_lm():
    data = [dspy.Example(x=x, y=2 * x).with_inputs("x") for x in range(3)]
    registry = components()
    student = dspy.Predict(Contract)

    def agreement(example, prediction):
        return float(example.y == prediction.y)

    with offline_decision_lm() as (lm, requests):
        sampler = DecisionSampler(lm=lm, seed=7)
        optimizer = StructuralOptimizer(
            registry=registry, metric=agreement, sampler=sampler, max_full_evals=3, track_stats=True
        )
        result = optimizer.compile(student, trainset=data)
        replay = optimizer.reconstruct(student, params=optimizer.study.best_params)
        observed_calls = len(requests)
    assert len(optimizer.study.trials) == 3
    assert optimizer.budget.used == 9
    assert all("root" in trial.params for trial in optimizer.study.trials)
    assert all(trial.user_attrs["decision_probabilities"] for trial in optimizer.study.trials)
    assert observed_calls == sampler.decision_calls == 3
    # All selected task implementations are deterministic native modules.
    assert result(x=10).y == replay(x=10).y
    assert isinstance(student, dspy.Predict)
    assert student.signature is Contract
    assert sampler._session is None


def test_explicit_mode_preserves_native_typed_student_as_single_evaluation():
    class InspectWithoutExecution:
        def estimate_metric_calls(self, context):
            return 1

        def score(self, program, context):
            assert isinstance(program, dspy.Predict)
            assert program.signature is Contract
            context.budget.consume()
            return ScoringResult(1)

    optimizer = StructuralOptimizer(
        registry=components(), scoring=InspectWithoutExecution(), max_metric_calls=5, auto_discover=False
    )
    result = optimizer.compile(dspy.Predict(Contract), trainset=[dspy.Example(x=1, y=2).with_inputs("x")])
    assert result.signature is Contract
    assert len(optimizer.study.trials) == 1
    assert optimizer.study.best_params == {}
    assert optimizer.budget.used == 1
