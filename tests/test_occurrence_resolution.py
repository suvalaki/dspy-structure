"""Per-occurrence constructor configuration stays separate from search identity."""

from functools import partial
from typing import ClassVar

import dspy
import optuna
import pytest

from dspy_structure import ComponentRegistry, ModuleChoice, TypedModule, configure, fixed, register, resolve_program
from dspy_structure.configuration import _CONFIG_ATTRIBUTE, _constructor_config
from dspy_structure.discovery import _analyze_contracts
from dspy_structure.resolver import _stop_at, has_choices, resolve


class Transform(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Pair(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Adjustment(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Offset(TypedModule[Transform]):
    constructions: ClassVar[list[str]] = []

    def __init__(self, amount, *, factor=1, label="default", callbacks=None):
        super().__init__(callbacks=callbacks)
        self.amount = amount
        self.factor = factor
        self.label = label
        Offset.constructions.append(type(self).__name__)

    def forward(self, x):
        return dspy.Prediction(y=self.factor * x + self.amount)


class Alternative(Offset):
    def forward(self, x):
        return dspy.Prediction(y=self.factor * x - self.amount)


class TwoLocations(TypedModule[Pair]):
    def __init__(self, typed=False):
        super().__init__()
        self.left = configure(Offset(0) if typed else dspy.Predict(Transform), init_kwargs={"amount": 2})
        self.right = configure(Offset(0) if typed else dspy.Predict(Transform), init_kwargs={"amount": 9})

    def forward(self, x):
        return dspy.Prediction(y=self.left(x=x).y + self.right(x=x).y)


@pytest.fixture(autouse=True)
def clear_constructor_log():
    Offset.constructions.clear()
    yield
    Offset.constructions.clear()


def portfolio():
    result = ComponentRegistry()
    register(id="offset", registry=result)(Offset)
    register(id="alternative", registry=result)(Alternative)
    return result


@pytest.mark.parametrize("typed", [False, True])
def test_same_ids_accept_different_configuration_at_native_or_typed_locations(typed):
    source = TwoLocations(typed=typed)
    Offset.constructions.clear()
    metadata = []
    result = resolve(
        source,
        portfolio().snapshot(),
        optuna.trial.FixedTrial({"root.a:left": "offset", "root.a:right": "offset"}),
        decision_sink=metadata.append,
        auto_discover=True,
    )
    assert result.program.left.amount == 2
    assert result.program.right.amount == 9
    assert result.program(x=3).y == 17
    assert result.program.left is not result.program.right
    assert Offset.constructions == ["Offset", "Offset"]
    assert result.selections == {"root.a:left": "offset", "root.a:right": "offset"}
    assert _constructor_config(result.program.left) == (None, {"amount": 2})
    assert _constructor_config(result.program.right) == (None, {"amount": 9})
    assert all(tuple(spec.id for spec in decision.candidates) == ("offset", "alternative") for decision in metadata)
    assert all(isinstance(spec.factory, partial) for decision in metadata for spec in decision.candidates)
    assert _constructor_config(source.left) == (None, {"amount": 2})
    assert source.left.amount == 0 if typed else isinstance(source.left, dspy.Predict)


def test_aliased_occurrence_is_one_configured_instance_and_one_parameter():
    source = fixed(dspy.Module())
    source.first = configure(dspy.Predict(Transform), init_kwargs={"amount": 4})
    source.alias = source.first
    result = resolve(
        source,
        portfolio().snapshot(),
        optuna.trial.FixedTrial({"root.a:first": "offset"}),
        auto_discover=True,
    )
    assert result.program.first is result.program.alias
    assert result.program.first(x=1).y == 5
    assert result.occurrences["root.a:alias"] == "root.a:first"
    assert Offset.constructions == ["Offset"]
    assert isinstance(source.first, dspy.Predict)


def test_shared_choice_ties_implementation_only_and_keeps_occurrence_configuration():
    source = fixed(dspy.Module())
    source.first = configure(ModuleChoice(Transform, shared_key="implementation"), init_kwargs={"amount": 3})
    source.second = configure(ModuleChoice(Transform, shared_key="implementation"), init_kwargs={"amount": 8})
    result = resolve(
        source,
        portfolio().snapshot(),
        optuna.trial.FixedTrial({"shared::implementation": "offset"}),
        auto_discover=True,
    )
    assert result.selections == {"shared::implementation": "offset"}
    assert result.program.first is not result.program.second
    assert result.program.first(x=0).y == 3
    assert result.program.second(x=0).y == 8
    assert _constructor_config(result.program.second) == (None, {"amount": 8})


def test_configuration_at_supported_container_locations():
    source = fixed(dspy.Module())
    source.sequence = [configure(dspy.Predict(Transform), init_args=[2])]
    source.immutable = (configure(dspy.Predict(Transform), init_args=[3]),)
    source.mapping = {"step": configure(dspy.Predict(Transform), init_args=[4])}
    result = resolve_program(
        source,
        params={"root.a:sequence.i:0": "offset", "root.a:immutable.i:0": "offset", "root.a:mapping.k:s:step": "offset"},
        registry=portfolio(),
    )
    assert [result.sequence[0](x=0).y, result.immutable[0](x=0).y, result.mapping["step"](x=0).y] == [2, 3, 4]


def test_registered_defaults_merge_with_occurrence_keywords_and_positional_replacement():
    components = ComponentRegistry()
    register(id="offset", registry=components, init_args=[3], init_kwargs={"factor": 2, "label": "registered"})(Offset)
    default = resolve_program(dspy.Predict(Transform), params={"root": "offset"}, registry=components)
    assert default(x=2).y == 7
    assert default.label == "registered"
    source = configure(dspy.Predict(Transform), init_args=[5], init_kwargs={"factor": 3, "callbacks": []})
    configured = resolve_program(source, params={"root": "offset"}, registry=components)
    assert configured(x=2).y == 11
    assert configured.label == "registered"
    assert configured.callbacks == []
    assert components.get("offset").factory.args == (3,)
    assert components.get("offset").factory.keywords == {"factor": 2, "label": "registered"}


@pytest.mark.parametrize("selected", ["flat", "nested"])
def test_conditional_candidates_introduce_their_own_child_configuration(selected):
    class Adjust(TypedModule[Adjustment]):
        def __init__(self, step):
            super().__init__()
            self.step = step

        def forward(self, x):
            return dspy.Prediction(y=x + self.step)

    class Flat(TypedModule[Transform]):
        def __init__(self, amount):
            super().__init__()
            self.amount = amount

        def forward(self, x):
            return dspy.Prediction(y=x + self.amount + 1)

    class Nested(TypedModule[Transform]):
        def __init__(self, amount):
            super().__init__()
            self.child = configure(dspy.Predict(Adjustment), init_kwargs={"step": amount + 1})

        def forward(self, x):
            return self.child(x=x)

    components = ComponentRegistry()
    register(id="flat", registry=components)(Flat)
    register(id="nested", registry=components)(Nested)
    register(id="adjust", registry=components)(Adjust)
    params = {"root": selected}
    if selected == "nested":
        params["root::nested.a:child"] = "adjust"
    source = configure(dspy.Predict(Transform), init_kwargs={"amount": 6})
    result = resolve_program(source, params=params, registry=components)
    assert result(x=1).y == 8
    assert _constructor_config(result) == (None, {"amount": 6})
    if selected == "nested":
        assert _constructor_config(result.child) == (None, {"step": 7})


@pytest.mark.parametrize("settings", [None, {"amount": 4}])
def test_every_eligible_constructor_is_validated_before_metadata_suggestion_or_construction(settings):
    calls = []

    class Complete(TypedModule[Transform]):
        def __init__(self, amount=0):
            super().__init__()
            calls.append("constructed")

    class Incomplete(TypedModule[Transform]):
        def __init__(self, required_other_name):
            super().__init__()
            calls.append("constructed")

    class Trial:
        def suggest_categorical(self, name, choices):
            calls.append("suggested")
            return "complete"

    components = ComponentRegistry()
    register(id="complete", registry=components)(Complete)
    register(id="incomplete", registry=components)(Incomplete)
    source = dspy.Predict(Transform)
    if settings is not None:
        configure(source, init_kwargs=settings)
    with pytest.raises(TypeError, match="'incomplete' at root"):
        resolve(
            source,
            components.snapshot(),
            Trial(),
            auto_discover=True,
            decision_sink=lambda spec: calls.append("metadata"),
        )
    assert calls == []


def test_custom_factory_keeps_existing_behavior_but_rejects_occurrence_overrides_before_calling():
    calls = []

    def factory():
        calls.append("factory")
        return Offset(7)

    components = ComponentRegistry()
    components.register(Transform, factory, id="custom")
    result = resolve_program(dspy.Predict(Transform), params={"root": "custom"}, registry=components)
    assert result(x=1).y == 8
    assert calls == ["factory"]
    source = configure(dspy.Predict(Transform), init_kwargs={"amount": 2})
    with pytest.raises(TypeError, match="opaque factories"):
        resolve_program(source, params={"root": "custom"}, registry=components)
    assert calls == ["factory"]


@pytest.mark.parametrize("positional", [False, True])
def test_module_valued_configuration_is_payload_not_a_structural_location(positional):
    class Payload(TypedModule[Transform]):
        def __init__(self, amount, payload):
            super().__init__()
            self.amount = amount

        def forward(self, x):
            return dspy.Prediction(y=x + self.amount)

    components = ComponentRegistry()
    register(id="payload", registry=components)(Payload)
    source = dspy.Predict(Transform)
    payload = ModuleChoice(Pair)
    if positional:
        configure(source, init_args=[4, payload])
    else:
        configure(source, init_kwargs={"amount": 4, "payload": payload})
    metadata = []
    result = resolve(
        source,
        components.snapshot(),
        optuna.trial.FixedTrial({"root": "payload"}),
        auto_discover=True,
        decision_sink=metadata.append,
    )
    assert result.program(x=1).y == 5
    assert not has_choices(result.program)
    assert metadata[0].visible_structure["modules"] == ["self"]
    settings = _constructor_config(result.program)
    copied_payload = settings[0][1] if positional else settings[1]["payload"]
    assert isinstance(copied_payload, ModuleChoice)
    assert copied_payload is not payload
    analysis = _analyze_contracts(result.program, infer=True, stop_at=_stop_at(components.snapshot()))
    assert [path for path, _ in analysis.nodes] == ["root"]


@pytest.mark.parametrize("descend", [True, False])
def test_fixed_configuration_payload_is_excluded_from_discovery_and_unresolved_choice_checks(descend):
    source = configure(fixed(dspy.Module(), descend=descend), init_kwargs={"payload": ModuleChoice(Pair)})
    snapshot = portfolio().snapshot()
    analysis = _analyze_contracts(source, infer=True, stop_at=_stop_at(snapshot))
    assert [path for path, _ in analysis.nodes] == ["root"]
    assert not has_choices(source, snapshot, auto_discover=True)
    result = resolve_program(source, params={}, registry=snapshot)
    assert isinstance(_constructor_config(result)[1]["payload"], ModuleChoice)
    assert not has_choices(result)


def test_config_payload_alias_is_not_rewritten_as_a_structural_reference():
    source = fixed(dspy.Module())
    source.child = configure(dspy.Predict(Transform), init_kwargs={"amount": 3})
    configure(source, init_kwargs={"payload": source.child})
    result = resolve_program(source, params={"root.a:child": "offset"}, registry=portfolio())
    assert isinstance(result.child, Offset)
    assert isinstance(_constructor_config(result)[1]["payload"], dspy.Predict)
    assert _constructor_config(result)[1]["payload"] is not source.child
    assert source.child is _constructor_config(source)[1]["payload"]


@pytest.mark.parametrize("descend", [True, False])
def test_fixed_nodes_do_not_apply_own_constructor_overrides(descend):
    source = configure(fixed(Offset(3), descend=descend), init_kwargs={"nonexistent": "ignored"})
    Offset.constructions.clear()
    result = resolve_program(source, params={}, registry=portfolio())
    assert result(x=1).y == 4
    assert Offset.constructions == []


def test_copied_constructor_payload_remains_isolated_from_original_and_other_replays():
    class Settings(TypedModule[Transform]):
        def __init__(self, settings):
            super().__init__()
            self.settings = settings

    components = ComponentRegistry()
    register(id="settings", registry=components)(Settings)
    settings = {"tags": ["original"]}
    source = configure(dspy.Predict(Transform), init_kwargs={"settings": settings})
    first = resolve_program(source, params={"root": "settings"}, registry=components)
    first.settings["tags"].append("changed")
    second = resolve_program(source, params={"root": "settings"}, registry=components)
    assert settings == second.settings == {"tags": ["original"]}
    assert _constructor_config(source)[1]["settings"] is settings
    assert source.__dict__[_CONFIG_ATTRIBUTE][1] is not first.__dict__[_CONFIG_ATTRIBUTE][1]


def test_physical_copy_still_validates_configuration_payload_isolation():
    class Uncopyable:
        def __deepcopy__(self, memo):
            return self

    source = configure(dspy.Predict(Transform), init_kwargs={"amount": Uncopyable()})
    with pytest.raises(TypeError, match="retained mutable module state"):
        resolve_program(source, params={"root": "offset"}, registry=portfolio())
    assert Offset.constructions == []
