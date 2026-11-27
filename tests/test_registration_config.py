"""Constructor configuration remains explicit, shallow and native to DSPy."""

import importlib
import traceback
from collections import UserList
from functools import partial
from types import MappingProxyType

import dspy
import pytest

from dspy_structure import ComponentRegistry, TypedModule, register


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


def test_required_positional_optional_and_keyword_only_arguments_bind_without_construction():
    registry = ComponentRegistry()
    events = []

    class Implementation(TypedModule[Contract]):
        def __init__(self, required, /, optional="default", *, mode):
            events.append("init")
            super().__init__()
            self.configuration = required, optional, mode

        def forward(self, x):
            raise AssertionError("Registration and construction must not execute forward")

    initializer = Implementation.__init__
    assert (
        register(Implementation, registry=registry, id="configured", init_args=[3], init_kwargs={"mode": "small"})
        is Implementation
    )
    assert events == []
    spec = registry.get("configured")
    assert isinstance(spec.factory, partial)
    assert spec.factory.func is Implementation
    assert spec.instantiate().configuration == (3, "default", "small")
    assert events == ["init"]
    assert Implementation.__init__ is initializer
    assert Implementation.__call__ is dspy.Module.__call__
    assert Implementation(7, "manual", mode="large").configuration == (7, "manual", "large")


def test_empty_configuration_keeps_original_class_factory():
    registry = ComponentRegistry()

    @register(registry=registry, id="empty", init_args=[], init_kwargs={})
    class Implementation(TypedModule[Contract]):
        pass

    assert registry.get("empty").factory is Implementation


def test_optional_configuration_uses_native_constructor_defaults():
    registry = ComponentRegistry()

    @register(registry=registry, id="optional", init_kwargs={"offset": 4})
    class Implementation(TypedModule[Contract]):
        def __init__(self, multiplier=2, *, offset=0):
            super().__init__()
            self.multiplier = multiplier
            self.offset = offset

        def forward(self, x):
            return dspy.Prediction(y=self.multiplier * x + self.offset)

    module = registry.get("optional").instantiate()
    assert module(x=3).y == 10
    assert Implementation()(x=3).y == 6


def test_native_inherited_callbacks_and_default_flags_are_preserved():
    registry = ComponentRegistry()
    callback = dspy.utils.callback.BaseCallback()
    callbacks = [callback]

    @register(registry=registry, id="callbacks", init_kwargs={"callbacks": callbacks})
    class Implementation(TypedModule[Contract]):
        def forward(self, x):
            return dspy.Prediction(y=x)

    configured = registry.get("callbacks").instantiate()
    assert configured.callbacks is callbacks
    assert configured._compiled is False
    assert configured(x=2).y == 2
    assert Implementation().callbacks == []
    assert Implementation(callbacks=callbacks).callbacks is callbacks


def test_outer_containers_are_snapshotted_while_dependencies_are_shared_by_reference():
    registry = ComponentRegistry()
    positional_dependency = ["initial"]
    keyword_dependency = {"initial": True}
    args = UserList([positional_dependency])
    kwargs = {"dependency": keyword_dependency}
    decorator = register(registry=registry, id="snapshot", init_args=args, init_kwargs=kwargs)
    args[0] = "replacement"
    args.append("extra")
    kwargs["dependency"] = "replacement"
    kwargs["extra"] = True
    positional_dependency.append("later")
    keyword_dependency["later"] = True

    @decorator
    class Implementation(TypedModule[Contract]):
        def __init__(self, positional, *, dependency):
            super().__init__()
            self.positional = positional
            self.dependency = dependency

    spec = registry.get("snapshot")
    first, second = spec.instantiate(), spec.instantiate()
    assert first is not second
    assert first.positional is second.positional is positional_dependency
    assert first.dependency is second.dependency is keyword_dependency
    assert first.positional == ["initial", "later"]
    assert first.dependency == {"initial": True, "later": True}


def test_no_dependency_copy_or_repr_and_no_inactive_construction():
    registry = ComponentRegistry()
    events = []

    class Dependency:
        def __deepcopy__(self, memo):
            raise AssertionError("Dependencies must not be copied")

        def __repr__(self):
            raise AssertionError("Dependencies must not be represented")

    dependency = Dependency()

    @register(registry=registry, id="inactive", init_args=(dependency,))
    class Implementation(TypedModule[Contract]):
        def __init__(self, resource):
            events.append(resource)
            super().__init__()

    snapshot = registry.snapshot()
    assert registry.find(Contract) == snapshot.find(Contract)
    assert events == []
    assert snapshot.get("inactive").instantiate().__class__ is Implementation
    assert events == [dependency]


@pytest.mark.parametrize("args", ["text", b"bytes", bytearray(b"bytes"), 3, None, iter([1]), {"x": 1}])
def test_invalid_positional_containers_fail_before_class_application(args):
    with pytest.raises(TypeError, match="init_args must be a non-string sequence"):
        register(init_args=args)


@pytest.mark.parametrize("kwargs", [[], [("x", 1)], "text", 3, {1: "value"}])
def test_invalid_keyword_containers_and_keys_fail_before_class_application(kwargs):
    with pytest.raises(TypeError, match="init_kwargs must be a mapping with string keys"):
        register(init_kwargs=kwargs)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ((1,), {"required": 2, "mode": "small"}),
        ((1,), {"unknown-secret-key": "private-value", "mode": "small"}),
        ((1, 2), {"mode": "small"}),
        ((), {"required": 1, "mode": "small"}),
    ],
)
def test_invalid_bindings_fail_without_exposing_configuration_values(args, kwargs):
    registry = ComponentRegistry()

    class Implementation(TypedModule[Contract]):
        def __init__(self, required, /, *, mode):
            raise AssertionError("Invalid constructor must not run")

    with pytest.raises(TypeError, match="configured constructor cannot bind init_args/init_kwargs") as caught:
        register(Implementation, registry=registry, init_args=args, init_kwargs=kwargs)
    diagnostic = "".join(traceback.format_exception_only(caught.type, caught.value))
    assert "private-value" not in diagnostic
    assert "unknown-secret-key" not in diagnostic
    assert registry.components == ()


def test_duplicate_positional_and_keyword_parameter_is_rejected():
    class Implementation(TypedModule[Contract]):
        def __init__(self, dependency):
            raise AssertionError("Invalid constructor must not run")

    with pytest.raises(TypeError, match="duplicate arguments"):
        register(Implementation, init_args=[1], init_kwargs={"dependency": 2})


def test_missing_configuration_retains_original_zero_argument_error():
    class Implementation(TypedModule[Contract]):
        def __init__(self, dependency):
            raise AssertionError("Invalid constructor must not run")

    registry = ComponentRegistry()
    register(Implementation, registry=registry, id="incomplete", init_args=[], init_kwargs={})
    with pytest.raises(TypeError, match="factory must accept zero arguments"):
        registry.get("incomplete")._configured()
    with pytest.raises(TypeError, match="factory must accept zero arguments"):
        registry.get("incomplete").instantiate()
    with pytest.raises(TypeError, match="factory must accept zero arguments"):
        ComponentRegistry().register(Contract, Implementation, id="direct")


def test_required_new_and_inherited_initializer_are_validated_with_configuration():
    registry = ComponentRegistry()

    class Base(TypedModule[Contract]):
        def __init__(self, *, dependency):
            super().__init__()
            self.dependency = dependency

    @register(registry=registry, id="allocated", init_kwargs={"dependency": 5})
    class Implementation(Base):
        def __new__(cls, *, dependency):
            return super().__new__(cls)

    assert registry.get("allocated").instantiate().dependency == 5
    with pytest.raises(TypeError, match="configured constructor cannot bind"):
        register(Implementation, registry=registry, id="invalid", init_args=[5])


def test_stacked_registrations_keep_class_and_distinct_explicit_configurations():
    registry = ComponentRegistry()

    @register(registry=registry, id="first", init_args=[1])
    @register(registry=registry, id="second", init_kwargs={"offset": 2})
    class Implementation(TypedModule[Contract]):
        def __init__(self, offset):
            super().__init__()
            self.offset = offset

    assert [spec.id for spec in registry.components] == ["second", "first"]
    assert registry.get("first").instantiate().offset == 1
    assert registry.get("second").instantiate().offset == 2
    assert registry.get("first").factory.func is Implementation
    assert registry.get("second").factory.func is Implementation


def test_read_only_keyword_mapping_and_late_default_registry_resolution(monkeypatch):
    registry_module = importlib.import_module("dspy_structure.registry")
    first, second = ComponentRegistry(), ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", first)
    decorator = register(id="configured", init_kwargs=MappingProxyType({"callbacks": None}))
    monkeypatch.setattr(registry_module, "_default_registry", second)

    @decorator
    class Implementation(TypedModule[Contract]):
        pass

    assert first.components == ()
    assert isinstance(second.get("configured").instantiate(), Implementation)


def test_invalid_explicit_registry_is_rejected_even_with_valid_constructor_configuration():
    with pytest.raises(TypeError, match="registry must be a ComponentRegistry"):
        register(registry=object(), init_args=[1])


def test_non_typed_target_stays_invalid_with_constructor_configuration():
    with pytest.raises(TypeError, match="concrete TypedModule subclass"):
        register(dspy.Module, init_kwargs={"callbacks": None})
