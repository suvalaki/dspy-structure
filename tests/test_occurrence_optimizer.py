"""Occurrence-specific construction through native optimization and study replay."""

import json

import dspy
import optuna
import pytest

import dspy_structure.registry as registry_module
from dspy_structure import (
    ComponentRegistry,
    DecisionSampler,
    ModuleChoice,
    StructuralOptimizer,
    TypedModule,
    configure,
    fixed,
    get_default_registry,
    register,
    resolve_program,
)
from examples.offline_provider import offline_decision_lm


class Calculation(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class TwoCalculations(dspy.Signature):
    x: int = dspy.InputField()
    first: int = dspy.OutputField()
    second: int = dspy.OutputField()


class InnerCalculation(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Add(TypedModule[Calculation]):
    def __init__(self, offset, *, events=None, options=None, service=None):
        super().__init__()
        self.offset = offset
        self.options = options
        self.service = service
        self.calls = 0
        if events is not None:
            events.append((type(self).__name__, offset))

    def forward(self, x):
        self.calls += 1
        return dspy.Prediction(y=x + self.offset)


class AlternativeAdd(Add):
    def forward(self, x):
        self.calls += 1
        return dspy.Prediction(y=x + self.offset + 1)


class Pair(TypedModule[TwoCalculations]):
    def __init__(self):
        super().__init__()
        self.left = configure(dspy.Predict(Calculation), init_kwargs={"offset": 2})
        self.right = configure(dspy.Predict(Calculation), init_kwargs={"offset": 9})

    def forward(self, x):
        return dspy.Prediction(first=self.left(x=x).y, second=self.right(x=x).y)


class InnerAdd(TypedModule[InnerCalculation]):
    def __init__(self, increment, *, events=None):
        super().__init__()
        self.increment = increment
        if events is not None:
            events.append(("inner", increment))

    def forward(self, x):
        return dspy.Prediction(y=x + self.increment)


class Pipeline(TypedModule[Calculation]):
    def __init__(self, factor, increment, *, events=None):
        super().__init__()
        self.factor = factor
        self.inner = configure(dspy.Predict(InnerCalculation), init_kwargs={"increment": increment})
        if events is not None:
            events.append(("pipeline", factor, increment))

    def forward(self, x):
        return dspy.Prediction(y=self.factor * self.inner(x=x).y)


@pytest.fixture(autouse=True)
def isolated_default_registry(monkeypatch):
    registry = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", registry)
    return registry


def install_additions(events, *, both=True, defaults=None):
    register(Add, id="add", init_kwargs={"events": events, **(defaults or {})})
    if both:
        register(AlternativeAdd, id="alternative", init_kwargs={"events": events, **(defaults or {})})


def arithmetic_metric(example, prediction):
    return float(example.y == prediction.y)


def pair_metric(example, prediction):
    return float((example.first, example.second) == (prediction.first, prediction.second))


def arithmetic_data(offset=2):
    return [dspy.Example(x=x, y=x + offset).with_inputs("x") for x in (1, 4)]


def compiled_add(*, options=None, service=None, study_identity=None):
    events = []
    install_additions(events, both=False)
    original = configure(dspy.Predict(Calculation), init_kwargs={"offset": 2, "options": options, "service": service})
    optimizer = StructuralOptimizer(
        metric=arithmetic_metric, max_full_evals=1, num_threads=1, study_identity=study_identity
    )
    winner = optimizer.compile(original, valset=arithmetic_data())
    return original, optimizer, winner, events


@pytest.mark.parametrize("sampler_class", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_same_registered_id_uses_different_required_arguments_at_two_native_predictor_occurrences(sampler_class):
    events = []
    install_additions(events)
    assert events == []  # Registering incomplete constructors does not call them.
    original = Pair()
    original.left.demos = [dspy.Example(x=100, y=102)]
    study = optuna.create_study(direction="maximize", sampler=sampler_class(seed=8))
    parameters = {"root.a:left": "add", "root.a:right": "add"}
    study.enqueue_trial(parameters)
    optimizer = StructuralOptimizer(metric=pair_metric, study=study, max_full_evals=1, num_threads=1)
    data = [dspy.Example(x=x, first=x + 2, second=x + 9).with_inputs("x") for x in (1, 4)]
    winner = optimizer.compile(original, valset=data)

    assert study.best_params == parameters
    assert study.best_value == 100.0
    assert events == [("Add", 2), ("Add", 9)]
    assert winner.left is not winner.right
    assert (winner.left.offset, winner.right.offset) == (2, 9)
    assert optimizer.budget.used == 2
    assert type(original.left) is type(original.right) is dspy.Predict
    assert original.left.demos[0].y == 102
    replay = optimizer.reconstruct(original, trial_number=study.best_trial.number)
    assert replay(x=3).first == 5
    assert replay(x=3).second == 12
    assert events == [("Add", 2), ("Add", 9)] * 2
    assert len(study.user_attrs["dspy_structure_identity"]["constructor_configurations"]) == 2


def test_selected_configured_composite_introduces_an_independently_configured_child():
    events = []
    register(Pipeline, id="pipeline", init_kwargs={"events": events})
    register(InnerAdd, id="inner-add", init_kwargs={"events": events})
    original = configure(dspy.Predict(Calculation), init_args=(3,), init_kwargs={"increment": 7})
    parameters = {"root": "pipeline", "root::pipeline.a:inner": "inner-add"}
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=2))
    study.enqueue_trial(parameters)
    optimizer = StructuralOptimizer(metric=arithmetic_metric, study=study, max_full_evals=1)
    winner = optimizer.compile(original, valset=[dspy.Example(x=2, y=27).with_inputs("x")])

    assert study.best_value == 100.0
    assert events == [("pipeline", 3, 7), ("inner", 7)]
    assert (winner.factor, winner.inner.increment) == (3, 7)
    replay = resolve_program(original, params=parameters)
    assert replay(x=5).y == 36
    assert type(original) is dspy.Predict


@pytest.mark.parametrize("operation", ["compile", "reconstruct", "resume"])
def test_changed_literal_constructor_configuration_rejects_study_before_any_construction_or_evaluation(operation):
    secret = "constructor-secret-that-must-never-be-stored"
    original, optimizer, _, events = compiled_add(options={"credential": secret, "retries": 1})
    identity = optimizer.study.user_attrs["dspy_structure_identity"]
    assert identity["schema"] == 5
    assert secret not in json.dumps(optimizer.study.user_attrs)
    assert len(identity["constructor_configurations"][0][1]) == 64
    configure(original, init_kwargs={"offset": 3, "options": {"credential": secret, "retries": 1}, "service": None})
    previous_events = list(events)
    if operation == "resume":
        optimizer = StructuralOptimizer(metric=arithmetic_metric, study=optimizer.study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible") as error:
        if operation == "compile":
            optimizer.compile(original, valset=arithmetic_data())
        else:
            optimizer.reconstruct(original, trial_number=0)
    assert secret not in str(error.value)
    assert events == previous_events
    assert len(optimizer.study.trials) == 1


def test_builtin_mapping_and_set_order_do_not_change_the_configuration_fingerprint():
    options = {"labels": {"a", "b"}, "nested": {"first": [1, 2], "second": (3, None)}}
    original, optimizer, _, events = compiled_add(options=options)
    equivalent = {"nested": {"second": (3, None), "first": [1, 2]}, "labels": {"b", "a"}}
    configure(original, init_kwargs={"service": None, "options": equivalent, "offset": 2})
    replay = optimizer.reconstruct(original, trial_number=0)
    assert replay(x=3).y == 5
    assert events == [("Add", 2)] * 2


@pytest.mark.parametrize(
    "before,after",
    [
        (True, 1),
        ([1, 2], (1, 2)),
        (0.0, -0.0),
        (b"value", "value"),
        (1 + 2j, 2 + 1j),
        (bytearray(b"first"), bytearray(b"second")),
        ({1, 2}, frozenset({1, 2})),
    ],
)
def test_configuration_fingerprint_preserves_native_literal_types(before, after):
    original, optimizer, _, events = compiled_add(options={"value": before})
    configure(original, init_kwargs={"offset": 2, "options": {"value": after}, "service": None})
    with pytest.raises(ValueError, match="incompatible"):
        optimizer.reconstruct(original, trial_number=0)
    assert events == [("Add", 2)]


def test_omitted_and_explicit_empty_positional_overrides_have_distinct_study_identities():
    install_additions([], both=False, defaults={"offset": 2})
    original = configure(dspy.Predict(Calculation))
    optimizer = StructuralOptimizer(metric=arithmetic_metric, max_full_evals=1)
    optimizer.compile(original, valset=arithmetic_data())
    configure(original, init_args=())
    with pytest.raises(ValueError, match="incompatible"):
        optimizer.reconstruct(original, trial_number=0)


def test_cyclic_builtin_configuration_is_deterministic_and_detects_literal_changes():
    options = {"name": "cycle"}
    options["self"] = options
    original, optimizer, _, events = compiled_add(options=options)
    equivalent = {"self": None, "name": "cycle"}
    equivalent["self"] = equivalent
    configure(original, init_kwargs={"offset": 2, "options": equivalent, "service": None})
    assert optimizer.reconstruct(original, trial_number=0)(x=1).y == 3
    equivalent["name"] = "changed"
    with pytest.raises(ValueError, match="incompatible"):
        optimizer.reconstruct(original, trial_number=0)
    assert events == [("Add", 2)] * 2


class OpaqueService:
    def __init__(self):
        self.secret = "private-service-state"

    def __deepcopy__(self, memo):
        # The normal native copy contract is separate from identity hashing.
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        clone.secret = self.secret
        return clone

    def __repr__(self):
        raise AssertionError("No service repr may be requested")

    def __str__(self):
        raise AssertionError("No service string conversion may be requested")

    def __getstate__(self):
        raise AssertionError("No service serialization may be requested")

    @property
    def credentials(self):
        raise AssertionError("No service property may be evaluated")


def test_opaque_resources_are_not_inspected_and_caller_revision_controls_resource_compatibility():
    service = OpaqueService()
    original, optimizer, winner, events = compiled_add(service=service, study_identity="service-v1")
    assert winner.service is not service
    assert winner.service.secret == service.secret
    assert service.secret not in json.dumps(optimizer.study.user_attrs)
    service.secret = "new-private-service-state"
    replay = optimizer.reconstruct(original, trial_number=0)
    assert replay.service.secret == service.secret
    assert events == [("Add", 2)] * 2
    optimizer.study_identity = "service-v2"
    with pytest.raises(ValueError, match="incompatible"):
        optimizer.reconstruct(original, trial_number=0)


def test_identity_does_not_call_opaque_metaclass_getters_or_equality():
    class OpaqueType(type):
        def __getattribute__(cls, name):
            if name in ("__module__", "__qualname__", "__dict__"):
                raise AssertionError("Identity must not invoke application metaclass getters")
            return super().__getattribute__(name)

        def __eq__(cls, other):
            raise AssertionError("Identity must not compare application types by equality")

    class Dependency(metaclass=OpaqueType):
        def __repr__(self):
            raise AssertionError("Identity must not invoke application repr")

    events = []
    install_additions(events, both=False)
    original = configure(dspy.Predict(Calculation), init_kwargs={"offset": 2, "service": Dependency()})
    optimizer = StructuralOptimizer(metric=arithmetic_metric, max_full_evals=1)
    # Isolate identity from DSPy's independent physical-copy implementation.
    identity = optimizer._identity(original, get_default_registry().snapshot())
    assert len(identity["constructor_configurations"][0][1]) == 64
    assert events == []


def test_semantic_decision_context_excludes_constructor_metadata_and_secrets():
    events = []
    install_additions(events)
    secret = "runtime-constructor-secret"
    original = configure(dspy.Predict(Calculation), init_kwargs={"offset": 2, "options": {"credential": secret}})
    contexts = []

    def capture(context, environment):
        contexts.append(context.to_json())
        return context

    with offline_decision_lm() as (lm, requests):
        optimizer = StructuralOptimizer(
            metric=arithmetic_metric,
            sampler=DecisionSampler(lm=lm, middleware=[capture], seed=2),
            max_full_evals=1,
        )
        winner = optimizer.compile(original, valset=arithmetic_data())
    assert len(requests) == len(contexts) == 1
    assert len(events) == 1
    assert winner.options == {"credential": secret}
    assert all(secret not in context and "_dspy_structure_constructor" not in context for context in contexts)
    assert secret not in json.dumps(optimizer.study.user_attrs)


def test_frozen_portfolio_and_fresh_optimizer_resume_use_the_same_occurrence_configuration():
    original, optimizer, _, events = compiled_add()
    resumed = StructuralOptimizer(metric=arithmetic_metric, study=optimizer.study, max_full_evals=1)
    assert resumed.reconstruct(original, trial_number=0)(x=1).y == 3
    get_default_registry().clear()
    assert optimizer.reconstruct(original, trial_number=0)(x=1).y == 3
    assert resumed.reconstruct(original, trial_number=0)(x=1).y == 3
    assert events == [("Add", 2)] * 4
    fresh = StructuralOptimizer(metric=arithmetic_metric, study=optimizer.study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        fresh.reconstruct(original, trial_number=0)


def test_fixed_module_constructor_metadata_does_not_claim_replacement_configuration_identity():
    install_additions([], both=False)
    original = fixed(configure(Add(2), init_kwargs={"offset": 99}), descend=False)
    optimizer = StructuralOptimizer(metric=arithmetic_metric, max_full_evals=1)
    assert optimizer.compile(original, valset=arithmetic_data())(x=1).y == 3
    assert optimizer.study.user_attrs["dspy_structure_identity"]["constructor_configurations"] == []
    configure(original, init_kwargs={"offset": 1000})
    assert optimizer.reconstruct(original, trial_number=0)(x=1).y == 3


def test_explicit_choice_mode_fingerprints_occurrence_configuration_before_replay():
    events = []
    install_additions(events, both=False)
    original = configure(ModuleChoice(Calculation), init_kwargs={"offset": 2})
    optimizer = StructuralOptimizer(metric=arithmetic_metric, max_full_evals=1, auto_discover=False)
    assert optimizer.compile(original, valset=arithmetic_data())(x=1).y == 3
    assert optimizer.study.best_params == {"root": "add"}
    assert optimizer.study.user_attrs["dspy_structure_identity"]["constructor_configurations"][0][0] == "root"
    configure(original, init_kwargs={"offset": 3})
    with pytest.raises(ValueError, match="incompatible"):
        optimizer.reconstruct(original, trial_number=0)
    assert events == [("Add", 2)]


def test_inactive_original_descendant_configuration_is_not_read_or_fingerprinted():
    class Replaced(Add):
        def __init__(self):
            super().__init__(0)
            self.inactive = configure(dspy.Predict(Calculation), init_kwargs={"offset": 99})

    events = []
    install_additions(events, both=False, defaults={"offset": 2})
    original = Replaced()
    optimizer = StructuralOptimizer(metric=arithmetic_metric, max_full_evals=1)
    optimizer.compile(original, valset=arithmetic_data())
    assert optimizer.study.user_attrs["dspy_structure_identity"]["constructor_configurations"] == []
    configure(original.inactive, init_kwargs={"offset": 1000})
    assert optimizer.reconstruct(original, trial_number=0)(x=1).y == 3
    assert events == [("Add", 2)] * 2


def test_native_save_load_preserves_resolved_occurrence_arguments_without_search_registry(tmp_path):
    install_additions([], both=False)
    resolved = resolve_program(Pair(), params={"root.a:left": "add", "root.a:right": "add"})
    get_default_registry().clear()
    target = tmp_path / "configured-occurrences"
    resolved.save(target, save_program=True)
    loaded = dspy.load(target, allow_pickle=True)
    assert (loaded.left.offset, loaded.right.offset) == (2, 9)
    assert loaded(x=3).toDict() == {"first": 5, "second": 12}
    assert get_default_registry().components == ()
