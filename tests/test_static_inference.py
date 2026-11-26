"""Safe direct-forward inference without running program or model code."""

import inspect
import warnings
from functools import wraps

import dspy
import pytest

from dspy_structure.errors import ContractError, LegacyAPIWarning
from dspy_structure.static_inference import infer_forward_contract


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Delegate(dspy.Module):
    signature = Contract

    def forward(self, x):
        raise AssertionError("Static inference must never execute forward")


class Direct(dspy.Module):
    def __init__(self):
        super().__init__()
        self.child = Delegate()

    def forward(self, x):
        return self.child(x=x)


class Assigned(Direct):
    def forward(self, x):
        """A docstring is permitted before the one forwarding operation."""
        result = self.child(x=x)
        return result


class KeywordOnly(Direct):
    def forward(self, *, x):
        return self.child(x=x)


class MappingForward(Direct):
    def forward(self, **payload):
        return self.child(**payload)


class TypedForward(Direct):
    def forward(self, x: int):
        return self.child(x=x)


class FutureTypedForward(Direct):
    def forward(self, x: "int"):
        return self.child(x=x)


class Indexed(Direct):
    def __init__(self):
        super().__init__()
        self.parts = [{"stage": (self.child,)}]

    def forward(self, x):
        return self.parts[0]["stage"][-1](x=x)


class Nested(Direct):
    def __init__(self):
        super().__init__()
        self.holder = dspy.Module()
        self.holder.child = self.child

    def forward(self, x):
        return self.holder.child(x=x)


def infer(module, callback=None):
    if callback is None:

        def callback(delegate, path):
            return delegate.signature

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LegacyAPIWarning)
        try:
            result = infer_forward_contract(module, path="root.wrapper", contract_for=callback)
        except ContractError:
            assert not caught
            raise
    assert any("Static forwarding contract inference" in str(item.message) for item in caught)
    return result


@pytest.mark.parametrize(
    "module_type", [Direct, Assigned, KeywordOnly, MappingForward, TypedForward, FutureTypedForward, Indexed, Nested]
)
def test_supported_unchanged_delegation_uses_exact_contract_without_execution(module_type):
    program = module_type()
    requests = []

    def lookup(delegate, path):
        requests.append((delegate, path))
        return delegate.signature

    assert infer(program, lookup) is Contract
    assert len(requests) == 1
    assert requests[0][0] is program.child
    assert requests[0][1].startswith("root.wrapper.")


class Branch(Direct):
    def forward(self, x):
        if x:
            return self.child(x=x)
        return self.child(x=x)


class Rewrite(Direct):
    def forward(self, x):
        result = self.child(x=x)
        return dspy.Prediction(y=result.y + 1)


class ReturnField(Direct):
    def forward(self, x):
        return self.child(x=x).y


class Rename(Direct):
    def forward(self, value):
        return self.child(x=value)


class Calculate(Direct):
    def forward(self, x):
        return self.child(x=x + 1)


class Extra(Direct):
    def forward(self, x):
        return self.child(x=x, debug=x)


class Omitted(Direct):
    def forward(self, x):
        return self.child()


class Positional(Direct):
    def forward(self, x):
        return self.child(x)


class DefaultInput(Direct):
    def forward(self, x=1):
        return self.child(x=x)


class PositionalOnly(Direct):
    def forward(self, x, /):
        return self.child(x=x)


class MixedMapping(Direct):
    def forward(self, x, **kwargs):
        return self.child(x=x, **kwargs)


class ArgsForward(Direct):
    def forward(self, *args):
        return self.child(*args)


class ChangedMapping(Direct):
    def forward(self, **kwargs):
        return self.child(**dict(kwargs))


class ExtraMapping(Direct):
    def forward(self, **kwargs):
        return self.child(x=1, **kwargs)


class WrongMapping(Direct):
    def forward(self, **kwargs):
        return self.child(**self.other)


class DynamicIndex(Indexed):
    def forward(self, x):
        return self.parts[x](x=x)


class DynamicGetattr(Direct):
    def forward(self, x):
        return getattr(self, self.name)(x=x)


@pytest.mark.parametrize(
    "module_type,reason",
    [
        (Branch, "without branches"),
        (Rewrite, "without branches"),
        (ReturnField, "unchanged"),
        (Rename, "input names"),
        (Calculate, "input values"),
        (Extra, "every signature input"),
        (Omitted, "every signature input"),
        (Positional, "positional delegated arguments"),
        (DefaultInput, "defaults"),
        (PositionalOnly, "declare self"),
        (MixedMapping, "mixed kwargs"),
        (ArgsForward, "positional delegated arguments"),
        (ChangedMapping, "same kwargs mapping"),
        (ExtraMapping, "only the unchanged kwargs"),
        (WrongMapping, "same kwargs mapping"),
        (DynamicIndex, "constant string or integer"),
        (DynamicGetattr, "static path"),
    ],
)
def test_unsupported_forwarding_fails_explicitly_before_execution(module_type, reason):
    with pytest.raises(ContractError, match=reason) as caught:
        infer(module_type())
    assert caught.value.path == "root.wrapper"
    assert module_type.__qualname__ in caught.value.reason
    assert "TypedModule[Signature]" in str(caught.value)


def test_property_target_is_not_evaluated():
    class PropertyTarget(dspy.Module):
        @property
        def child(self):
            raise AssertionError("Property must not be evaluated")

        def forward(self, x):
            return self.child(x=x)

    with pytest.raises(ContractError, match="descriptors or properties"):
        infer(PropertyTarget())


def test_custom_nested_attribute_lookup_is_not_evaluated():
    class Holder:
        def __getattribute__(self, name):
            raise AssertionError("Dynamic attribute lookup must not execute")

    module = Nested()
    module.holder = Holder()
    with pytest.raises(ContractError, match="custom attribute lookup"):
        infer(module)


def test_nonmodule_callback_target_and_missing_instance_attribute_rejected():
    module = Direct()
    module.child = lambda **kwargs: None
    with pytest.raises(ContractError, match="not a native DSPy module"):
        infer(module)
    del module.child
    with pytest.raises(ContractError, match="existing instance attributes"):
        infer(module)


def test_indexing_custom_containers_and_missing_keys_is_not_guessed():
    class CustomList(list):
        def __getitem__(self, key):
            raise AssertionError("Custom indexing must not execute")

    module = Indexed()
    module.parts = CustomList(module.parts)
    with pytest.raises(ContractError, match="plain list"):
        infer(module)
    module.parts = []
    with pytest.raises(ContractError, match="existing module"):
        infer(module)


def test_async_and_nonfunction_forward_rejected():
    class AsyncForward(Direct):
        async def forward(self, x):
            return self.child(x=x)

    class Nonfunction(Direct):
        forward = None

    for module in (AsyncForward(), Nonfunction()):
        with pytest.raises(ContractError, match="ordinary synchronous Python method"):
            infer(module)


def test_instance_override_and_decorator_rejected():
    module = Direct()
    module.forward = lambda **kwargs: None
    with pytest.raises(ContractError, match="instance-level forward"):
        infer(module)

    def decorate(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            raise AssertionError("Decorator must not execute")

        return wrapper

    class Decorated(Direct):
        @decorate
        def forward(self, x):
            return self.child(x=x)

    with pytest.raises(ContractError, match="decorated forward"):
        infer(Decorated())


def test_unavailable_source_is_an_explicit_failure(monkeypatch):
    def unavailable(function):
        raise OSError("source unavailable")

    monkeypatch.setattr(inspect, "getsource", unavailable)
    with pytest.raises(ContractError, match="source is unavailable"):
        infer(Direct())


def test_invalid_contract_callback_and_cycle_failure_propagate():
    with pytest.raises(ContractError, match="did not return a native DSPy signature"):
        infer(Direct(), lambda module, path: None)
    cycle_error = ContractError("root.cycle", "cyclic forwarding contracts")

    def cycle(module, path):
        raise cycle_error

    with pytest.raises(ContractError) as caught:
        infer(Direct(), cycle)
    assert caught.value is cycle_error


def test_conflicting_input_annotation_fails_without_forward_execution():
    class WrongInputType(Direct):
        def forward(self, x: str):
            return self.child(x=x)

    with pytest.raises(ContractError, match="input annotation conflicts"):
        infer(WrongInputType())


def test_unresolvable_input_annotation_fails_closed():
    class MissingInputType(Direct):
        def forward(self, x):
            return self.child(x=x)

    MissingInputType.forward.__annotations__["x"] = "UnavailableInputType"
    with pytest.raises(ContractError, match="input annotation cannot be resolved"):
        infer(MissingInputType())


def test_annotated_kwargs_forwarding_is_explicitly_unsupported():
    class AnnotatedMapping(Direct):
        def forward(self, **kwargs: int):
            return self.child(**kwargs)

    with pytest.raises(ContractError, match="annotated kwargs forwarding"):
        infer(AnnotatedMapping())


def test_input_name_can_receive_result_after_delegated_call():
    class AssignedToInput(Direct):
        def forward(self, x):
            x = self.child(x=x)
            return x

    assert infer(AssignedToInput()) is Contract


def test_slots_target_is_rejected_without_descriptor_evaluation():
    class Holder:
        __slots__ = "child"

    module = Nested()
    module.holder = Holder()
    module.holder.child = Delegate()
    with pytest.raises(ContractError, match="descriptors or properties"):
        infer(module)


def test_custom_signature_override_rejected():
    class CustomSignature(Direct):
        def forward(self, x):
            return self.child(x=x)

    CustomSignature.forward.__signature__ = inspect.Signature()
    with pytest.raises(ContractError, match="custom forward signature metadata"):
        infer(CustomSignature())


def test_decorator_without_wraps_and_aliased_methods_are_rejected():
    def decorate(function):
        def wrapper(self, x):
            return self.child(x=x)

        return wrapper

    class Decorated(Direct):
        @decorate
        def forward(self, x):
            return self.child(x=x)

    with pytest.raises(ContractError, match="decorated or aliased"):
        infer(Decorated())


def test_no_input_delegate_contract_supported():
    class OutputOnly(dspy.Signature):
        y: int = dspy.OutputField()

    class Wrapper(Direct):
        def forward(self):
            return self.child()

    assert infer(Wrapper(), lambda module, path: OutputOnly) is OutputOnly
