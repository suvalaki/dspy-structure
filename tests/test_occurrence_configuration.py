"""Native occurrence markers and constructor-default merging without execution."""

import subprocess
import sys
from collections import UserList
from functools import partial
from types import MappingProxyType

import dspy
import pytest

from dspy_structure.configuration import (
    _CONFIG_ATTRIBUTE,
    _constructor_config,
    _copy_constructor_config,
    configure,
)
from dspy_structure.registry import ComponentRegistry, register
from dspy_structure.typed_module import TypedModule


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Implementation(TypedModule[Contract]):
    def __init__(self, dependency, *, offset=0, callbacks=None):
        super().__init__(callbacks=callbacks)
        self.dependency = dependency
        self.offset = offset

    def forward(self, x):
        return dspy.Prediction(y=x + self.offset)


def test_configure_preserves_same_native_module_class_and_execution():
    module = Implementation("original", offset=1)
    initializer = type(module).__init__
    assert _constructor_config(module) is None
    assert configure(module, init_kwargs={"offset": 7}) is module
    assert type(module) is Implementation
    assert type(module).__init__ is initializer
    assert type(module).__call__ is dspy.Module.__call__
    assert module(x=2).y == 3
    assert _constructor_config(module) == (None, {"offset": 7})


def test_none_and_explicit_empty_positional_settings_are_distinct_and_reconfiguration_replaces():
    module = dspy.Module()
    configure(module)
    assert _constructor_config(module) == (None, {})
    configure(module, init_args=[])
    assert _constructor_config(module) == ((), {})
    configure(module, init_args=[1], init_kwargs={"offset": 3})
    assert _constructor_config(module) == ((1,), {"offset": 3})
    configure(module)
    assert _constructor_config(module) == (None, {})


def test_outer_settings_are_snapshotted_and_contained_dependencies_retain_identity():
    module = dspy.Module()
    dependency = ["initial"]
    resource = {"initial": True}
    args = UserList([dependency])
    kwargs = {"resource": resource}
    configure(module, init_args=args, init_kwargs=kwargs)
    args[:] = ["other", "extra"]
    kwargs.clear()
    dependency.append("later")
    resource["later"] = True
    stored_args, stored_kwargs = _constructor_config(module)
    assert stored_args == (["initial", "later"],)
    assert stored_args[0] is dependency
    assert stored_kwargs["resource"] is resource
    stored_kwargs["new"] = True
    assert "new" not in _constructor_config(module)[1]


def test_read_only_mapping_is_accepted_without_copying_dependency():
    dependency = object()
    module = configure(dspy.Module(), init_kwargs=MappingProxyType({"resource": dependency}))
    assert _constructor_config(module)[1]["resource"] is dependency


@pytest.mark.parametrize("module", [None, object(), Implementation, "module"])
def test_nonmodule_configuration_and_reader_inputs_are_rejected(module):
    with pytest.raises(TypeError, match="native DSPy Module"):
        configure(module)
    with pytest.raises(TypeError, match="native DSPy Module"):
        _constructor_config(module)


@pytest.mark.parametrize("args", ["text", b"bytes", bytearray(b"bytes"), 3, iter([1]), {"x": 1}])
def test_invalid_occurrence_positional_containers_are_rejected(args):
    module = dspy.Module()
    with pytest.raises(TypeError, match="init_args must be a non-string sequence"):
        configure(module, init_args=args)
    assert _constructor_config(module) is None


@pytest.mark.parametrize("kwargs", ["text", [], [("x", 1)], 3, {1: "value"}])
def test_invalid_occurrence_keyword_containers_and_keys_are_rejected(kwargs):
    with pytest.raises(TypeError, match="init_kwargs must be a mapping"):
        configure(dspy.Module(), init_kwargs=kwargs)


@pytest.mark.parametrize("marker", [None, [], (), ((),), ((), {}, None), ([], {}), ((), []), ({}, {}), ((), {1: 2})])
def test_malformed_private_metadata_is_rejected(marker):
    module = dspy.Module()
    vars(module)[_CONFIG_ATTRIBUTE] = marker
    with pytest.raises(TypeError, match="invalid constructor configuration"):
        _constructor_config(module)


def test_tampered_container_subclasses_are_rejected_without_running_hooks():
    class UnsafeDict(dict):
        def __iter__(self):
            raise AssertionError("Metadata subclass hooks must not execute")

    class UnsafeTuple(tuple):
        def __len__(self):
            raise AssertionError("Metadata subclass hooks must not execute")

    module = dspy.Module()
    for marker in (((), UnsafeDict()), UnsafeTuple(((), {}))):
        vars(module)[_CONFIG_ATTRIBUTE] = marker
        with pytest.raises(TypeError, match="invalid constructor configuration"):
            _constructor_config(module)


def test_configuration_reads_physical_state_without_custom_lookup_or_descriptor_calls():
    events = []

    class CustomLookup(dspy.Module):
        def __getattribute__(self, name):
            events.append(name)
            return super().__getattribute__(name)

    module = CustomLookup()
    events.clear()
    configure(module, init_args=[1])
    assert _constructor_config(module) == ((1,), {})
    assert events == []

    class CustomStorage(dspy.Module):
        @property
        def __dict__(self):
            raise AssertionError("Storage properties must not execute")

    unsupported = CustomStorage()
    with pytest.raises(TypeError, match="state descriptors"):
        configure(unsupported)


def test_copy_carries_only_root_occurrence_settings_and_snapshots_keyword_container():
    source, target = dspy.Module(), dspy.Module()
    source.child = configure(dspy.Module(), init_kwargs={"child": 1})
    target.child = dspy.Module()
    dependency = object()
    configure(source, init_kwargs={"resource": dependency})
    _copy_constructor_config(source, target)
    assert _constructor_config(target) == (None, {"resource": dependency})
    assert _constructor_config(target.child) is None
    vars(source)[_CONFIG_ATTRIBUTE][1]["other"] = 2
    assert "other" not in _constructor_config(target)[1]
    unchanged = configure(dspy.Module(), init_kwargs={"own": True})
    _copy_constructor_config(dspy.Module(), unchanged)
    assert _constructor_config(unchanged) == (None, {"own": True})


def test_incomplete_decorator_defaults_are_supplied_without_eager_constructor_or_forward():
    registry = ComponentRegistry()
    events = []

    @register(registry=registry, id="required", init_kwargs={"offset": 2})
    class Required(TypedModule[Contract]):
        def __init__(self, dependency, *, offset):
            events.append("init")
            super().__init__()
            self.dependency = dependency
            self.offset = offset

        def forward(self, x):
            raise AssertionError("Preflight must not execute forward")

    spec = registry.get("required")
    assert isinstance(spec.factory, partial)
    assert spec.factory.func is Required
    with pytest.raises(TypeError, match="configured constructor cannot bind"):
        spec._configured()
    with pytest.raises(TypeError, match="configured constructor cannot bind"):
        spec.instantiate()
    dependency = object()
    effective = spec._configured(init_kwargs={"dependency": dependency})
    assert events == []
    assert effective is not spec
    assert effective.id == spec.id
    assert effective.signature is spec.signature
    module = effective.instantiate()
    assert module.dependency is dependency
    assert module.offset == 2
    assert events == ["init"]


def test_unconfigured_incomplete_decorator_stores_standard_partial_and_completes_by_occurrence():
    registry = ComponentRegistry()
    assert register(Implementation, registry=registry, id="incomplete") is Implementation
    spec = registry.get("incomplete")
    assert type(spec.factory) is partial
    assert spec.factory.func is Implementation
    effective = spec._configured(init_args=["occurrence"], init_kwargs={"offset": 3})
    assert effective.instantiate()(x=4).y == 7
    assert spec.factory.args == ()
    assert spec.factory.keywords == {}


def test_registration_partial_defaults_merge_keyword_overrides_and_replace_positional_args():
    registry = ComponentRegistry()
    register(Implementation, registry=registry, id="configured", init_args=["default"], init_kwargs={"offset": 1})
    spec = registry.get("configured")
    assert spec._configured() is spec
    overridden = spec._configured(init_args=["local"], init_kwargs={"offset": 7})
    module = overridden.instantiate()
    assert module.dependency == "local"
    assert module.offset == 7
    assert spec.instantiate().dependency == "default"
    assert spec.instantiate().offset == 1


def test_explicit_empty_positional_arguments_clear_defaults_and_allow_keyword_rebinding():
    registry = ComponentRegistry()
    register(Implementation, registry=registry, id="configured", init_args=["default"], init_kwargs={"offset": 1})
    spec = registry.get("configured")
    with pytest.raises(TypeError, match="configured constructor cannot bind"):
        spec._configured(init_kwargs={"dependency": "local"})
    cleared = spec._configured(init_args=(), init_kwargs={"dependency": "local"})
    assert cleared.instantiate().dependency == "local"
    with pytest.raises(TypeError, match="configured constructor cannot bind"):
        spec._configured(init_args=())


def test_low_level_native_class_and_standard_partial_factories_support_occurrence_overrides():
    registry = ComponentRegistry()

    class Optional(TypedModule[Contract]):
        def __init__(self, dependency="default", *, offset=0):
            super().__init__()
            self.dependency = dependency
            self.offset = offset

    native = registry.register(Contract, Optional, id="native")
    partial_spec = registry.register(Contract, partial(Optional, "partial", offset=2), id="partial")
    assert native._configured() is native
    assert native._configured(init_kwargs={"offset": 3}).instantiate().offset == 3
    assert partial_spec._configured(init_kwargs={"offset": 5}).instantiate().dependency == "partial"
    assert partial_spec._configured(init_args=["local"]).instantiate().dependency == "local"
    with pytest.raises(TypeError, match="configured constructor cannot bind"):
        registry.register(Contract, partial(Implementation, offset=1), id="missing")


def test_nested_standard_partial_layers_preserve_argument_order_and_outer_keyword_precedence():
    registry = ComponentRegistry()

    class Nested(TypedModule[Contract]):
        def __init__(self, first, second, *, offset):
            super().__init__()
            self.settings = first, second, offset

    inner = partial(Nested, "inner", offset=1)
    inner.metadata = "preserve nested partial instead of CPython flattening"
    outer = partial(inner, "outer", offset=2)
    assert outer.func is inner
    spec = registry.register(Contract, outer, id="nested")
    assert spec.instantiate().settings == ("inner", "outer", 2)
    assert spec._configured(init_kwargs={"offset": 3}).instantiate().settings == ("inner", "outer", 3)
    assert spec._configured(init_args=["replacement", "args"]).instantiate().settings == ("replacement", "args", 2)
    assert spec.factory is outer
    assert inner.keywords == {"offset": 1}


@pytest.mark.parametrize("settings", [{"init_args": [1]}, {"init_kwargs": {"unknown": 1}}])
def test_opaque_factories_and_prototypes_reject_nonempty_overrides_without_execution(settings):
    registry = ComponentRegistry()
    events = []

    def factory():
        events.append("factory")
        return dspy.Module()

    opaque = registry.register(Contract, factory, id="opaque")
    prototype = registry.register_module(Contract, dspy.Module(), id="prototype")
    for spec in (opaque, prototype):
        assert spec._configured() is spec
        assert spec._configured(init_args=(), init_kwargs={}) is spec
        with pytest.raises(TypeError, match="opaque factories and prototypes do not support overrides"):
            spec._configured(**settings)
    assert events == []


def test_partial_subclasses_remain_opaque_instead_of_losing_custom_call_behavior():
    class CustomPartial(partial):
        pass

    registry = ComponentRegistry()
    spec = registry.register(Contract, CustomPartial(Implementation, "dependency"), id="custom")
    with pytest.raises(TypeError, match="opaque factories"):
        spec._configured(init_kwargs={"offset": 4})


def test_effective_constructor_validation_rejects_unknown_missing_and_duplicate_arguments():
    registry = ComponentRegistry()
    register(Implementation, registry=registry, id="required")
    spec = registry.get("required")
    for args, kwargs in (((), {}), ((1,), {"unknown": 2}), ((1,), {"dependency": 2}), ((1, 2), {})):
        with pytest.raises(TypeError):
            spec._configured(init_args=args, init_kwargs=kwargs)


def test_occurrence_callbacks_remain_native_and_override_registered_default():
    registry = ComponentRegistry()
    registered_callbacks = [dspy.utils.callback.BaseCallback()]
    local_callbacks = [dspy.utils.callback.BaseCallback()]
    register(
        Implementation,
        registry=registry,
        id="callbacks",
        init_args=["dependency"],
        init_kwargs={"callbacks": registered_callbacks},
    )
    spec = registry.get("callbacks")
    module = spec._configured(init_kwargs={"callbacks": local_callbacks}).instantiate()
    assert module.callbacks is local_callbacks
    assert spec.instantiate().callbacks is registered_callbacks
    assert module(x=2).y == 2


def test_configuration_module_import_has_no_optuna_dependency():
    script = """
import sys
import dspy
from dspy_structure.configuration import configure, _constructor_config
module = dspy.Module()
assert configure(module, init_kwargs={"resource": 1}) is module
assert _constructor_config(module) == (None, {"resource": 1})
assert "optuna" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, timeout=30)
