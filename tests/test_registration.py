"""Explicit TypedModule decorator registration and process-local lifecycle."""

import importlib
import subprocess
import sys
from typing import Generic, TypeVar

import dspy
import pytest

from dspy_structure.registry import ComponentRegistry, get_default_registry, register
from dspy_structure.typed_module import TypedModule

registry_module = importlib.import_module("dspy_structure.registry")


class Contract(dspy.Signature):
    x: str = dspy.InputField()
    y: str = dspy.OutputField()


class SameSchema(dspy.Signature):
    x: str = dspy.InputField()
    y: str = dspy.OutputField()


@pytest.fixture(autouse=True)
def isolated_default_registry(monkeypatch):
    registry = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", registry)
    return registry


def test_bare_decorator_uses_default_id_and_preserves_native_class_without_execution():
    events = []

    class Implementation(TypedModule[Contract]):
        def __init__(self, callbacks=None):
            events.append("construction")
            super().__init__(callbacks=callbacks)

        def forward(self, x):
            raise AssertionError("Registration must not execute forward")

    original_initializer = Implementation.__init__
    original_forward = Implementation.forward
    assert register(Implementation) is Implementation
    assert Implementation.__init__ is original_initializer
    assert Implementation.forward is original_forward
    assert Implementation.__call__ is dspy.Module.__call__
    assert events == []
    registry = get_default_registry()
    component_id = f"{Implementation.__module__}.{Implementation.__qualname__}"
    spec = registry.get(component_id)
    assert spec.factory is Implementation
    assert spec.signature is Contract
    assert spec.description == ""
    assert dict(spec.metadata) == {}
    first, second = spec.instantiate(), spec.instantiate()
    assert first is not second
    assert events == ["construction", "construction"]
    callback = dspy.utils.callback.BaseCallback()
    instance = Implementation(callbacks=[callback])
    assert instance.callbacks == [callback]


def test_bare_decorator_syntax_registers_class_without_wrapping():
    @register
    class Implementation(TypedModule[Contract]):
        pass

    assert get_default_registry().find(Contract)[0].factory is Implementation


def test_configured_decorator_copies_metadata_and_uses_explicit_registry():
    registry = ComponentRegistry()
    metadata = {"tags": ["deterministic"], "settings": {"mode": "small"}}

    @register(id="configured", description="An explicit implementation", metadata=metadata, registry=registry)
    class Implementation(TypedModule[Contract]):
        pass

    assert get_default_registry().components == ()
    spec = registry.get("configured")
    assert spec.factory is Implementation
    assert spec.description == "An explicit implementation"
    metadata["tags"].append("mutated")
    metadata["settings"]["mode"] = "large"
    assert spec.metadata["tags"] == ("deterministic",)
    assert spec.metadata["settings"]["mode"] == "small"
    with pytest.raises(TypeError):
        spec.metadata["settings"]["mode"] = "other"


def test_configured_decorator_without_options_matches_default_registry_behavior():
    @register()
    class Implementation(TypedModule[Contract]):
        pass

    spec = get_default_registry().components[0]
    assert spec.factory is Implementation
    assert spec.id == f"{Implementation.__module__}.{Implementation.__qualname__}"


def test_no_implicit_subclass_registration_and_inherited_generic_contract():
    signature_type = TypeVar("signature_type", bound=dspy.Signature)

    class Intermediate(TypedModule[signature_type], Generic[signature_type]):
        pass

    class Unregistered(Intermediate[Contract]):
        pass

    assert get_default_registry().components == ()

    @register(id="inherited")
    class Implementation(Unregistered):
        pass

    assert get_default_registry().find(Contract)[0].factory is Implementation
    assert len(get_default_registry().components) == 1


def test_decorator_contract_matching_remains_exact_nominal_identity():
    @register(id="first")
    class First(TypedModule[Contract]):
        pass

    @register(id="same_schema")
    class Second(TypedModule[SameSchema]):
        pass

    registry = get_default_registry()
    assert registry.find(Contract)[0].factory is First
    assert registry.find(SameSchema)[0].factory is Second
    assert [spec.id for spec in registry.components] == ["first", "same_schema"]


def test_default_registry_singleton_and_clear_preserve_existing_snapshots():
    registry = get_default_registry()
    assert get_default_registry() is registry

    @register(id="old")
    class Old(TypedModule[Contract]):
        pass

    snapshot = registry.snapshot()
    registry.clear()
    registry.clear()
    assert registry.components == ()
    assert get_default_registry() is registry
    assert snapshot.find(Contract)[0].factory is Old
    assert isinstance(snapshot.get("old").instantiate(), Old)
    with pytest.raises(KeyError):
        registry.get("old")

    @register(id="old")
    class New(TypedModule[Contract]):
        pass

    assert registry.get("old").factory is New
    assert snapshot.get("old").factory is Old


def test_duplicate_explicit_and_reload_derived_ids_fail_without_replacement():
    @register(id="same")
    class Original(TypedModule[Contract]):
        pass

    with pytest.raises(ValueError, match="Duplicate"):
        register(Original, id="same")
    assert get_default_registry().get("same").factory is Original

    def define_module_class():
        @register
        class Reloaded(TypedModule[Contract]):
            pass

        return Reloaded

    first = define_module_class()
    with pytest.raises(ValueError, match="Duplicate"):
        define_module_class()
    assert get_default_registry().get(f"{first.__module__}.{first.__qualname__}").factory is first


@pytest.mark.parametrize("candidate", [object(), 42, "class_name", dspy.Module, dspy.Predict, lambda: None])
def test_nonclass_and_nontyped_targets_rejected(candidate):
    with pytest.raises(TypeError, match="concrete TypedModule subclass"):
        register(candidate)
    assert get_default_registry().components == ()


def test_unbound_invalid_and_conflicting_generic_declarations_rejected():
    signature_type = TypeVar("signature_type", bound=dspy.Signature)

    class Unbound(TypedModule[signature_type], Generic[signature_type]):
        pass

    class Invalid(TypedModule[int]):
        pass

    class First(TypedModule[Contract]):
        pass

    class Second(TypedModule[SameSchema]):
        pass

    class Conflicting(First, Second):
        pass

    for candidate in (Unbound, Invalid, Conflicting):
        with pytest.raises(TypeError):
            register(candidate)
    assert get_default_registry().components == ()


def test_zero_argument_constructor_enforcement_does_not_instantiate_class():
    class NeedsArgument(TypedModule[Contract]):
        def __init__(self, required):
            raise AssertionError("Constructor must not be invoked during registration")

    register(NeedsArgument)
    spec = get_default_registry().find(Contract)[0]
    with pytest.raises(TypeError, match="zero arguments"):
        spec._configured()
    with pytest.raises(TypeError, match="zero arguments"):
        spec.instantiate()
    with pytest.raises(TypeError, match="zero arguments"):
        ComponentRegistry().register(Contract, NeedsArgument, id="direct")
    assert get_default_registry().components == (spec,)


def test_required_new_argument_is_also_rejected_without_invocation():
    class NeedsNewArgument(TypedModule[Contract]):
        def __new__(cls, required):
            raise AssertionError("New must not execute during registration")

    register(NeedsNewArgument)
    with pytest.raises(TypeError, match="zero arguments"):
        get_default_registry().find(Contract)[0]._configured()


def test_inherited_required_initializer_is_rejected_without_invocation():
    class RequiredBase(TypedModule[Contract]):
        def __init__(self, required):
            raise AssertionError("Inherited constructor must not execute during registration")

    class Implementation(RequiredBase):
        pass

    register(Implementation)
    with pytest.raises(TypeError, match="zero arguments"):
        get_default_registry().find(Contract)[0].instantiate()


def test_configured_decorator_uses_default_registry_at_application_time(monkeypatch):
    first = get_default_registry()
    configured = register(id="applied_later")
    second = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", second)

    @configured
    class Implementation(TypedModule[Contract]):
        pass

    assert first.components == ()
    assert second.get("applied_later").factory is Implementation


def test_public_registration_in_fresh_process_has_no_optuna_dependency():
    script = """
import sys
import dspy
from dspy_structure import TypedModule, register, get_default_registry

class Contract(dspy.Signature):
    x: str = dspy.InputField()
    y: str = dspy.OutputField()

@register
class Implementation(TypedModule[Contract]):
    def __init__(self):
        raise AssertionError("Registration must not instantiate classes")

    def forward(self, x):
        raise AssertionError("Registration must not execute forward")

records = get_default_registry().find(Contract)
assert len(records) == 1
assert records[0].factory is Implementation
assert records[0].signature is Contract
assert "optuna" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("component_id", ["", 3, False])
def test_bad_ids_and_registry_configuration_fail_explicitly(component_id):
    class Implementation(TypedModule[Contract]):
        pass

    with pytest.raises(ValueError, match="nonempty string"):
        register(Implementation, id=component_id)
    with pytest.raises(TypeError, match="registry must be a ComponentRegistry"):
        register(registry=object())
    assert get_default_registry().components == ()


def test_generic_class_contract_lookup_does_not_evaluate_signature_property():
    @register(id="property")
    class Implementation(TypedModule[Contract]):
        @property
        def signature(self):
            raise AssertionError("Registration must inspect generic class metadata only")

        def forward(self, x):
            raise AssertionError("Registration must not execute forward")

    assert get_default_registry().get("property").factory is Implementation
