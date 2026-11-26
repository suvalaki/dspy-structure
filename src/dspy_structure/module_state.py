"""Safe instance-state inspection and isolation checks around native DSPy copies."""

import inspect
import re
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path, PosixPath, PurePath, PurePosixPath, PureWindowsPath, WindowsPath
from types import BuiltinFunctionType, FunctionType, GetSetDescriptorType, MemberDescriptorType, MethodType, ModuleType
from typing import Any

import dspy

_IMMUTABLE_TYPES = (
    str,
    bytes,
    int,
    float,
    complex,
    bool,
    type(None),
    range,
    re.Pattern,
    Decimal,
    Fraction,
    date,
    datetime,
    time,
    timedelta,
    timezone,
    Path,
    PosixPath,
    PurePath,
    PurePosixPath,
    PureWindowsPath,
    WindowsPath,
)


class StateInspectionError(TypeError):
    """Application state cannot be inspected without invoking dynamic behavior."""


def instance_state(value: Any, *, require_native_lookup: bool = False) -> dict[str, Any]:
    """Read physical instance storage without application lookup or descriptors.

    Args:
        value: Existing object to inspect.
        require_native_lookup: Reject custom attribute lookup when interpreting
            actual runtime attribute paths. False only reads physical storage.

    Returns:
        The native instance dictionary, or an empty dictionary for slotted values.

    Raises:
        TypeError: Storage uses an application descriptor or lookup is unsupported.
    """
    if require_native_lookup:
        lookup = inspect.getattr_static(type(value), "__getattribute__", None)
        if lookup is not object.__getattribute__ and lookup is not inspect.getattr_static(
            dspy.Module, "__getattribute__"
        ):
            raise StateInspectionError("Custom attribute lookup prevents static traversal")
    descriptor = next((vars(owner)["__dict__"] for owner in type(value).__mro__ if "__dict__" in vars(owner)), None)
    if descriptor is None:
        return {}
    if not isinstance(descriptor, (GetSetDescriptorType, MemberDescriptorType)):
        raise StateInspectionError("Application state descriptors prevent static traversal")
    state = descriptor.__get__(value, type(value))
    if type(state) is not dict:
        raise StateInspectionError("Instance storage must be a native dictionary")
    return state


def state_items(value: Any) -> Iterator[tuple[object, Any]]:
    """Enumerate physical dictionary and initialized native slots across the MRO.

    Application properties replacing ``__dict__`` or a declared slot are rejected
    without invoking their getters. Private and shadowed native slots remain
    distinct through their declaring class.
    """
    yield from instance_state(value).items()
    for base in type(value).__mro__:
        slots = vars(base).get("__slots__", ())
        if type(slots) is str:
            slots = (slots,)
        if type(slots) not in (tuple, list, dict):
            raise StateInspectionError("Unsupported application slot declaration")
        for name in slots:
            if type(name) is not str:
                raise StateInspectionError("Slot names must be native strings")
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                class_name = base.__name__.lstrip("_")
                if class_name:
                    name = "_" + class_name + name
            descriptor = vars(base).get(name)
            if type(descriptor) is not MemberDescriptorType:
                raise StateInspectionError("Application slot descriptors prevent static traversal")
            try:
                item = descriptor.__get__(value, type(value))
            except AttributeError:
                continue
            yield (base, name), item


def _immutable_unordered_member(value: Any) -> bool:
    if type(value) in _IMMUTABLE_TYPES:
        return True
    if type(value) in (tuple, frozenset):
        return all(_immutable_unordered_member(item) for item in value)
    return False


def strict_copy(module: dspy.Module) -> dspy.Module:
    """Use native DSPy copying and reject shared mutable state or broken aliases.

    Exact standard immutable values, including compiled regex patterns, ranges
    and Decimal values, can safely retain identity. Scalar subclasses and custom
    containers are inspected rather than assumed immutable. Unordered members
    must be supported immutable values because they have no stable copy pairing.

    Copying trusts native DSPy and application copy/state protocols, which can
    execute their hooks. The subsequent physical-state validation does not invoke
    application attribute getters; it is not a sandbox for copy implementations.

    Args:
        module: Native student or prototype to copy without resetting its state.

    Returns:
        The isolated native module copy, preserving supported graph aliases.

    Raises:
        TypeError: Native copying cannot preserve the required isolation or state
            inspection would invoke an application descriptor.
    """
    copied = module.deepcopy()
    if not isinstance(copied, dspy.Module):
        raise TypeError("DSPy deepcopy must return a DSPy Module")
    aliases: dict[int, int] = {}
    reverse_aliases: dict[int, int] = {}

    def validate(original: Any, clone: Any) -> None:
        if type(original) in _IMMUTABLE_TYPES or isinstance(original, type) or type(original) is FunctionType:
            return
        if type(original) is MethodType:
            validate(original.__self__, clone.__self__)
            return
        if type(original) is BuiltinFunctionType:
            receiver = original.__self__
            if receiver is not None and type(receiver) is not ModuleType:
                validate(receiver, clone.__self__)
            return
        old_id, new_id = id(original), id(clone)
        if old_id in aliases:
            if aliases[old_id] != new_id:
                raise TypeError("DSPy copy broke a shared reference; unsupported mutable module state")
            return
        if new_id in reverse_aliases and reverse_aliases[new_id] != old_id:
            raise TypeError("DSPy copy merged distinct mutable references")
        aliases[old_id] = new_id
        reverse_aliases[new_id] = old_id
        if isinstance(original, (set, frozenset)) and not all(_immutable_unordered_member(item) for item in original):
            raise TypeError("unsupported mutable unordered module state: members must be supported immutable values")
        immutable_container = type(original) in (tuple, frozenset)
        if isinstance(original, tuple):
            for value, item in zip(original, clone, strict=True):
                validate(value, item)
        state = dict(state_items(original))
        if original is clone and (not immutable_container or state):
            raise TypeError("DSPy copy retained mutable module state; provide copyable state")
        if isinstance(original, dict):
            for (key, value), (new_key, item) in zip(original.items(), clone.items(), strict=True):
                validate(key, new_key)
                validate(value, item)
        elif isinstance(original, list):
            for value, item in zip(original, clone, strict=True):
                validate(value, item)
        copied_state = dict(state_items(clone))
        for name, value in state.items():
            validate(value, copied_state[name])

    validate(module, copied)
    return copied
