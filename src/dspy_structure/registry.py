"""Explicit nominal DSPy component registration, independent of search engines."""

import copy
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from inspect import isbuiltin, isfunction, ismethod
from inspect import signature as inspect_signature
from pathlib import PurePath
from types import MappingProxyType
from typing import Any

import dspy


def validate_signature(signature: type[dspy.Signature]) -> None:
    """Require an actual nominal DSPy signature class."""
    if not isinstance(signature, type) or not issubclass(signature, dspy.Signature):
        raise TypeError("signature must be a DSPy Signature class")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return copy.deepcopy(value)


def _state_items(value: Any) -> Iterator[tuple[object, Any]]:
    """Read instance dictionary and all initialized native slots, including bases.

    Slot descriptors are read from their declaring class so an overridden slot
    name cannot hide a base slot. Private slots use Python's name mangling.
    """
    yield from getattr(value, "__dict__", {}).items()
    for base in type(value).__mro__:
        slots = vars(base).get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                class_name = base.__name__.lstrip("_")
                if class_name:
                    name = "_" + class_name + name
            descriptor = vars(base)[name]
            try:
                item = descriptor.__get__(value, type(value))
            except AttributeError:
                continue
            yield (base, name), item


def _immutable_unordered_member(value: Any) -> bool:
    """Recognize only immutable scalar data and exact immutable containers.

    Unordered mutable members have no stable original-to-copy pairing. Reject
    them rather than guessing a correspondence or silently accepting shared
    mutable state. Exact types prevent custom tuple/scalar subclasses from
    hiding mutable attributes behind an otherwise immutable container.
    """
    if type(value) in (str, bytes, int, float, complex, bool, type(None)):
        return True
    if type(value) in (tuple, frozenset):
        return all(_immutable_unordered_member(item) for item in value)
    return False


def strict_copy(module: dspy.Module) -> dspy.Module:
    """Copy with native DSPy semantics, rejecting unsafe shallow fallbacks.

    Native DSPy may fall back to copying attributes independently. That can share
    mutable state or split aliases. This validation rejects either outcome rather
    than returning a program whose trials could mutate the student/prototype.

    Set/frozenset state is supported only for immutable builtin scalar atoms and
    exact tuples/frozensets recursively containing those atoms. Other unordered
    members raise TypeError because safe copy correspondence cannot be verified.
    """
    copied = module.deepcopy()
    if not isinstance(copied, dspy.Module):
        raise TypeError("DSPy deepcopy must return a DSPy Module")
    aliases: dict[int, int] = {}
    reverse_aliases: dict[int, int] = {}

    def validate(original: Any, clone: Any) -> None:
        if isinstance(original, (str, bytes, int, float, complex, bool, type(None), type, Enum, PurePath)):
            return
        if ismethod(original):
            validate(original.__self__, clone.__self__)
            return
        if isfunction(original) or isbuiltin(original):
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
            raise TypeError(
                "unsupported mutable unordered module state: set/frozenset members must be immutable "
                "scalar atoms or exact tuples/frozensets of those atoms"
            )
        immutable_container = isinstance(original, (tuple, frozenset))
        if immutable_container:
            if isinstance(original, tuple):
                for value, item in zip(original, clone, strict=True):
                    validate(value, item)
        state = dict(_state_items(original))
        if original is clone and (not immutable_container or state):
            raise TypeError("DSPy copy retained mutable module state; provide copyable state")
        if isinstance(original, dict):
            for (key, value), (new_key, item) in zip(original.items(), clone.items(), strict=True):
                validate(key, new_key)
                validate(value, item)
        elif isinstance(original, list):
            for value, item in zip(original, clone, strict=True):
                validate(value, item)
        copied_state = dict(_state_items(clone))
        for name, value in state.items():
            validate(value, copied_state[name])

    validate(module, copied)
    return copied


@dataclass(frozen=True)
class ComponentSpec:
    """A stable ID and asserted nominal contract for a module factory."""

    id: str
    signature: type[dspy.Signature]
    factory: Callable[[], dspy.Module]
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def instantiate(self) -> dspy.Module:
        """Build only this implementation and verify its native module type."""
        module = self.factory()
        if not isinstance(module, dspy.Module):
            raise TypeError(f"Factory {self.id!r} did not return a DSPy Module")
        return module


@dataclass(frozen=True)
class RegistrySnapshot:
    """An ordered immutable portfolio for one compilation."""

    components: tuple[ComponentSpec, ...]

    def find(self, signature: type[dspy.Signature]) -> tuple[ComponentSpec, ...]:
        """Find components by exact signature class identity."""
        validate_signature(signature)
        return tuple(item for item in self.components if item.signature is signature)

    def get(self, component_id: str) -> ComponentSpec:
        """Return an explicitly registered ID or raise KeyError."""
        for item in self.components:
            if item.id == component_id:
                return item
        raise KeyError(f"Unknown component ID: {component_id!r}")


class ComponentRegistry:
    """Application-owned explicit registrations; never instantiates inactive choices."""

    def __init__(self) -> None:
        self._components: dict[str, ComponentSpec] = {}

    @property
    def components(self) -> tuple[ComponentSpec, ...]:
        """Return components in deterministic registration order."""
        return tuple(self._components.values())

    def register(
        self,
        signature: type[dspy.Signature],
        factory: Callable[[], dspy.Module],
        *,
        id: str,
        description: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> ComponentSpec:
        """Register a no-argument factory without executing it.

        IDs may be any nonempty strings. The resolver percent-encodes them in
        structural paths. Factories must return fresh, equivalently initialized
        modules; external behavioral compatibility is the caller's contract.
        """
        validate_signature(signature)
        if not isinstance(id, str) or not id:
            raise ValueError("component id must be a nonempty string")
        if id in self._components:
            raise ValueError(f"Duplicate component ID: {id!r}")
        if not callable(factory):
            raise TypeError("factory must be callable")
        try:
            factory_signature = inspect_signature(factory)
        except (TypeError, ValueError):
            factory_signature = None
        if factory_signature is not None:
            try:
                factory_signature.bind()
            except TypeError as error:
                raise TypeError("factory must accept zero arguments") from error
        spec = ComponentSpec(id, signature, factory, description, _freeze(metadata or {}))
        self._components[id] = spec
        return spec

    def register_module(
        self,
        signature: type[dspy.Signature],
        module: dspy.Module,
        *,
        id: str,
        description: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> ComponentSpec:
        """Register an isolated copy of a prototype, preserving optimized state."""
        if not isinstance(module, dspy.Module):
            raise TypeError("prototype must be a DSPy Module")
        prototype = strict_copy(module)
        return self.register(
            signature, lambda: strict_copy(prototype), id=id, description=description, metadata=metadata
        )

    def find(self, signature: type[dspy.Signature]) -> tuple[ComponentSpec, ...]:
        """Return nominally matching components in registration order."""
        return self.snapshot().find(signature)

    def get(self, component_id: str) -> ComponentSpec:
        """Get a registered component by stable ID."""
        return self._components[component_id]

    def snapshot(self) -> RegistrySnapshot:
        """Freeze the eligible records and metadata for a compilation."""
        return RegistrySnapshot(self.components)
