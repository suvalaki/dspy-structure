"""Safe physical inspection and native-copy regression cases from review."""

import re
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import ClassVar

import dspy
import pytest

from dspy_structure.module_state import StateInspectionError, instance_state, state_items, strict_copy


def test_native_immutable_regex_range_and_decimal_state_can_be_copied():
    module = dspy.Module()
    module.pattern = re.compile("word")
    module.positions = range(5)
    module.decimal = Decimal("1.25")
    module.path = Path("example")
    copied = strict_copy(module)
    assert copied is not module
    assert copied.pattern is module.pattern
    assert list(copied.positions) == [0, 1, 2, 3, 4]
    assert copied.decimal == Decimal("1.25")
    assert copied.path == module.path


@pytest.mark.parametrize("base", [int, str])
def test_scalar_subclass_cannot_hide_mutable_shared_state(base):
    class MutableScalar(base):
        def __new__(cls):
            value = super().__new__(cls, 3 if base is int else "value")
            value.values = []
            return value

        def __deepcopy__(self, memo):
            return self

    module = dspy.Module()
    module.value = MutableScalar()
    with pytest.raises(TypeError, match="retained mutable"):
        strict_copy(module)


def test_mutable_enum_payload_and_custom_path_subclass_are_not_atomic():
    class Payload(Enum):
        ITEM: ClassVar[list] = []

    class MutablePath(type(Path())):
        def __deepcopy__(self, memo):
            return self

    path = MutablePath("example")
    path.values = []
    for value in (Payload.ITEM, path):
        module = dspy.Module()
        module.value = value
        with pytest.raises(TypeError, match="retained mutable"):
            strict_copy(module)


def test_physical_state_does_not_invoke_custom_lookup():
    events = []

    class State:
        def __getattribute__(self, name):
            events.append(name)
            return super().__getattribute__(name)

    value = State()
    object.__getattribute__(value, "__dict__")["answer"] = 42
    assert instance_state(value) == {"answer": 42}
    with pytest.raises(StateInspectionError, match="Custom attribute lookup"):
        instance_state(value, require_native_lookup=True)
    assert events == []


def test_custom_dict_and_overridden_slot_getters_are_rejected_without_execution():
    events = []

    class DynamicDictionary:
        @property
        def __dict__(self):
            events.append("dictionary")
            return {}

    class DynamicSlot:
        __slots__ = "value"

    value = DynamicSlot()
    value.value = 1

    def getter(self):
        events.append("slot")
        return 1

    DynamicSlot.value = property(getter)
    with pytest.raises(StateInspectionError, match="state descriptors"):
        list(state_items(DynamicDictionary()))
    with pytest.raises(StateInspectionError, match="slot descriptors"):
        list(state_items(value))
    assert events == []


def test_slot_metadata_is_not_executed_as_an_arbitrary_iterable():
    events = []

    class DynamicSlots:
        def __iter__(self):
            events.append("iteration")
            return iter(())

    class State:
        __slots__ = ()

    State.__slots__ = DynamicSlots()
    with pytest.raises(StateInspectionError, match="slot declaration"):
        list(state_items(State()))
    assert events == []


def test_nonstring_slot_metadata_is_invalid_without_attribute_access():
    class State:
        __slots__ = ()

    State.__slots__ = (1,)
    with pytest.raises(StateInspectionError, match="Slot names"):
        list(state_items(State()))


def test_bound_builtin_mutable_receiver_is_not_accidentally_shared():
    module = dspy.Module()
    module.data = []
    module.append = module.data.append
    with pytest.raises(TypeError, match="shared reference"):
        strict_copy(module)
    module.append = len
    assert strict_copy(module).append([1, 2]) == 2


def test_shared_safe_immutable_unordered_state_is_supported():
    module = dspy.Module()
    module.values = {re.compile("word"), range(2), Decimal("1.25")}
    assert strict_copy(module).values == module.values
