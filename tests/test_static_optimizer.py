"""Strict static contract preflight through native optimization and replay."""

from types import SimpleNamespace
from typing import Annotated

import dspy
import optuna
import pytest

from dspy_structure import (
    ComponentRegistry,
    ContractError,
    DecisionSampler,
    ScoringResult,
    StructuralOptimizer,
)
from dspy_structure.errors import LegacyAPIWarning
from examples.offline_provider import offline_decision_lm


def legacy_call(operation, *args, **kwargs):
    """Assert the intentional deprecated route used by a compatibility test."""
    with pytest.warns(LegacyAPIWarning, match="deprecated.*next breaking release.*Use"):
        return operation(*args, **kwargs)


class Contract(dspy.Signature):
    """Increment an integer."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class OtherContract(dspy.Signature):
    """A nominally different integer operation."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Unknown(dspy.Module):
    def __init__(self):
        super().__init__()
        self.forward_calls = 0
        self.child = dspy.Predict(Contract)

    def forward(self, x):
        self.forward_calls += 1
        return self.child(x=x)


class Passthrough(dspy.Module):
    def __init__(self, child=None):
        super().__init__()
        self.child = dspy.Predict(Contract) if child is None else child

    def forward(self, x):
        return self.child(x=x)


class NestedAttributeForward(dspy.Module):
    def __init__(self):
        super().__init__()
        self.holder = SimpleNamespace(child=dspy.Predict(Contract))

    def forward(self, x):
        return self.holder.child(x=x)


def test_static_nested_attribute_target_reads_existing_native_contract():
    calls = []
    optimizer = StructuralOptimizer(registry=components(calls), metric=agreement, max_full_evals=1)
    result = legacy_call(optimizer.compile, NestedAttributeForward(), trainset=data())
    assert result(x=4).y == 5
    assert set(optimizer.study.best_params) == {"root"}
    assert calls == ["created"]


@pytest.mark.parametrize("operation", ["compile", "reconstruct"])
@pytest.mark.parametrize("kind", ["lookup", "state"])
def test_custom_module_lookup_rejected_before_traversal_or_copy(operation, kind):
    accesses = []

    class Dynamic(Passthrough):
        def __getattribute__(self, name):
            if name == "__dict__":
                accesses.append("application lookup executed")
            return super().__getattribute__(name)

    class DynamicState(Passthrough):
        @property
        def __dict__(self):
            accesses.append("application state descriptor executed")
            return {}

    student = Dynamic() if kind == "lookup" else DynamicState()
    accesses.clear()
    optimizer = StructuralOptimizer(registry=components([]), metric=agreement, max_full_evals=1)
    with pytest.raises(ContractError, match="static traversal"):
        if operation == "compile":
            optimizer.compile(student, trainset=data())
        else:
            optimizer.reconstruct(student, params={"root": "first"})
    assert accesses == []
    assert optimizer.study is None


class ReturnDeclared(dspy.Module):
    def __init__(self):
        super().__init__()
        self.forward_calls = 0

    def forward(self, x) -> Annotated[dspy.Prediction, Contract]:
        self.forward_calls += 1
        return dspy.Prediction(y=sum([x, 1]))


class InspectScoring:
    """Record whether evaluation started, without executing a task model."""

    def __init__(self):
        self.estimates = 0
        self.scores = 0

    def estimate_metric_calls(self, context):
        self.estimates += 1
        return 1

    def score(self, program, context):
        self.scores += 1
        context.budget.consume()
        return ScoringResult(1.0)


def data():
    return [dspy.Example(x=1, y=2).with_inputs("x")]


def agreement(example, prediction):
    return float(example.y == prediction.y)


def source_unavailable_module():
    namespace = {"dspy": dspy}
    exec(
        compile("def forward(self, x):\n    return dspy.Prediction(y=x + 1)\n", "<source-unavailable>", "exec"),
        namespace,
    )
    return type("SourceUnavailable", (dspy.Module,), {"forward": namespace["forward"]})()


def components(factory_calls):
    registry = ComponentRegistry()

    def factory():
        factory_calls.append("created")
        return source_unavailable_module()

    registry.register(Contract, factory, id="first")
    registry.register(Contract, factory, id="second")
    return registry


@pytest.mark.parametrize("student", [Unknown(), source_unavailable_module()])
def test_unknown_root_fails_before_factories_score_study_or_provider(student):
    calls = []
    scoring = InspectScoring()
    with offline_decision_lm() as (lm, requests):
        sampler = DecisionSampler(lm=lm, seed=3)
        optimizer = StructuralOptimizer(
            registry=components(calls), scoring=scoring, sampler=sampler, max_metric_calls=2
        )
        with pytest.raises(ContractError, match="root"):
            optimizer.compile(student, trainset=data())
        assert requests == []
        assert sampler.decision_calls == 0
        assert sampler._session is None
    assert optimizer.study is None
    assert optimizer.budget is None
    assert calls == []
    assert scoring.estimates == scoring.scores == 0
    assert getattr(student, "forward_calls", 0) == 0


def test_unknown_nested_module_fails_even_with_declared_root_before_selection():
    student = Passthrough(Unknown())
    student.signature = OtherContract
    calls = []
    scoring = InspectScoring()
    optimizer = StructuralOptimizer(registry=components(calls), scoring=scoring, max_metric_calls=2)
    with pytest.raises(ContractError, match="child"):
        legacy_call(optimizer.compile, student, trainset=data())
    assert optimizer.study is None
    assert calls == []
    assert scoring.estimates == scoring.scores == 0
    assert student.child.forward_calls == 0


@pytest.mark.parametrize("sampler_type", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_static_passthrough_inference_optimizes_root_and_replays_same_pipeline(sampler_type):
    calls = []
    study = optuna.create_study(direction="maximize", sampler=sampler_type(seed=7))
    study.enqueue_trial({"root": "second"})
    student = Passthrough(Passthrough())
    optimizer = StructuralOptimizer(registry=components(calls), metric=agreement, study=study, max_full_evals=1)
    result = legacy_call(optimizer.compile, student, trainset=data())
    assert study.best_params == {"root": "second"}
    assert study.best_value == 100.0
    assert result(x=4).y == 5
    assert isinstance(student.child.child, dspy.Predict)
    assert calls == ["created"]
    before = optimizer.budget.used
    replay = legacy_call(optimizer.reconstruct, student, trial_number=study.best_trial.number)
    assert replay(x=4).y == 5
    assert calls == ["created", "created"]
    assert optimizer.budget.used == before
    with pytest.raises(ValueError):
        legacy_call(optimizer.reconstruct, student, params={"root.a:child": "second"})


def test_annotated_return_accepts_arbitrary_code_without_executing_preflight():
    student = ReturnDeclared()
    optimizer = StructuralOptimizer(registry=ComponentRegistry(), metric=agreement, max_full_evals=1)
    result = legacy_call(optimizer.compile, student, trainset=data())
    assert result.forward_calls == 1
    assert student.forward_calls == 0
    assert result(x=5).y == 6
    assert optimizer.study.best_params == {}
    assert optimizer.budget.used == 1


def test_class_annotated_child_bypasses_unavailable_child_source():
    class DeclaredChild(dspy.Module):
        signature = OtherContract
        child: Annotated[dspy.Module, Contract]

        def __init__(self):
            super().__init__()
            self.child = source_unavailable_module()

        def forward(self, x):
            return self.child(x=x)

    calls = []
    optimizer = StructuralOptimizer(registry=components(calls), metric=agreement, max_full_evals=1)
    result = legacy_call(optimizer.compile, DeclaredChild(), trainset=data())
    assert set(optimizer.study.best_params) == {"root.a:child"}
    assert calls == ["created"]
    assert result(x=1).y == 2


def test_native_predictor_contract_and_precompiled_prototype_need_no_source_inference():
    prototype = dspy.Predict(Contract)
    prototype._compiled = True
    prototype.demos = [dspy.Example(x=1, y=2)]
    registry = ComponentRegistry()
    registry.register_module(Contract, prototype, id="native")
    scoring = InspectScoring()
    student = dspy.Predict(Contract)
    optimizer = StructuralOptimizer(registry=registry, scoring=scoring, max_metric_calls=1)
    result = optimizer.compile(student, trainset=data())
    assert result.signature is Contract
    assert result._compiled
    assert result.demos == prototype.demos
    assert result.demos is not prototype.demos
    assert scoring.estimates == scoring.scores == 1
    assert optimizer.study.best_params == {"root": "native"}
    replay = optimizer.reconstruct(student, params={"root": "native"})
    assert replay._compiled
    assert replay.demos == prototype.demos


def test_selected_registered_factory_root_with_unavailable_source_is_supported():
    calls = []
    optimizer = StructuralOptimizer(registry=components(calls), metric=agreement, max_full_evals=1)
    result = optimizer.compile(dspy.Predict(Contract), trainset=data())
    assert result(x=8).y == 9
    assert calls == ["created"]
    assert optimizer.study.best_value == 100.0


def test_unknown_child_in_selected_candidate_fails_as_configuration_before_scoring():
    calls = []

    def factory():
        calls.append("created")
        return Passthrough(Unknown())

    registry = ComponentRegistry()
    registry.register(Contract, factory, id="invalid_child")
    scoring = InspectScoring()
    optimizer = StructuralOptimizer(registry=registry, scoring=scoring, max_metric_calls=1)
    with pytest.raises(ContractError, match="child"):
        optimizer.compile(dspy.Predict(Contract), trainset=data())
    assert calls == ["created"]
    assert scoring.estimates == scoring.scores == 0
    assert optimizer.budget.used == 0
    trial = optimizer.study.trials[0]
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.user_attrs["metric_calls"] == 0
    assert trial.user_attrs["structural_error"] == "ContractError"


def test_replay_preflight_rejects_unknown_student_before_factory_or_forward():
    calls = []
    optimizer = StructuralOptimizer(registry=components(calls), metric=agreement, max_full_evals=1)
    student = Unknown()
    with pytest.raises(ContractError, match="root"):
        optimizer.reconstruct(student, params={"root": "first"})
    assert calls == []
    assert student.forward_calls == 0
    assert optimizer.study is None


def test_resume_identity_tracks_known_unregistered_contracts():
    student = source_unavailable_module()
    student.signature = Contract
    registry = ComponentRegistry()
    optimizer = StructuralOptimizer(registry=registry, metric=agreement, max_full_evals=1)
    legacy_call(optimizer.compile, student, trainset=data())
    student.signature = OtherContract
    resumed = StructuralOptimizer(registry=registry, metric=agreement, study=optimizer.study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        legacy_call(resumed.compile, student, trainset=data())
    assert len(optimizer.study.trials) == 1


def test_explicit_opt_out_preserves_arbitrary_python_student_execution():
    student = source_unavailable_module()
    optimizer = StructuralOptimizer(
        registry=ComponentRegistry(), metric=agreement, max_full_evals=1, auto_discover=False
    )
    result = optimizer.compile(student, trainset=data())
    assert result(x=1).y == 2
    assert optimizer.study.best_params == {}
