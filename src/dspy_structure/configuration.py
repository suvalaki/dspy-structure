"""Explicit constructor settings attached to individual native DSPy modules."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

import dspy

from dspy_structure.module_state import instance_state

_CONFIG_ATTRIBUTE = "_dspy_structure_constructor"
ModuleT = TypeVar("ModuleT", bound=dspy.Module)
_constructor_defaults: ContextVar[tuple[tuple[Any, ...] | None, dict[str, Any]] | None] = ContextVar(
    "dspy_structure_constructor_defaults", default=None
)


def _snapshot_config(
    init_args: Sequence[Any] | None,
    init_kwargs: Mapping[str, Any] | None,
) -> tuple[tuple[Any, ...] | None, dict[str, Any]]:
    if init_args is not None and (
        not isinstance(init_args, Sequence) or isinstance(init_args, (str, bytes, bytearray))
    ):
        raise TypeError("init_args must be a non-string sequence or None")
    if init_kwargs is not None and not isinstance(init_kwargs, Mapping):
        raise TypeError("init_kwargs must be a mapping with string keys or None")
    args = tuple(init_args) if init_args is not None else None
    kwargs = dict(init_kwargs) if init_kwargs is not None else {}
    if any(type(key) is not str for key in kwargs):
        raise TypeError("init_kwargs must be a mapping with native string keys")
    return args, kwargs


@contextmanager
def constructor_defaults(
    *,
    init_args: Sequence[Any] | None = None,
    init_kwargs: Mapping[str, Any] | None = None,
) -> Generator[None, None, None]:
    """Scope constructor defaults consumed by explicit configure() calls.

    Nested scopes merge keyword defaults, with inner values taking precedence.
    Settings are captured when configure() is called and survive scope exit.
    Native module constructors, registration and compilation are unaffected by
    ambient defaults. Scopes are local to the current context and restore their
    previous defaults even when the body raises an exception.

    Args:
        init_args: Optional positional defaults, shallowly captured on entry.
            None inherits outer positional defaults; an empty sequence clears
            them. Explicit configure() positional arguments take precedence.
        init_kwargs: Optional keyword defaults, shallowly captured on entry.
            Inner keys override outer keys; configure() keywords override both.
            Values retain their identities, and None adds no keyword defaults.

    Returns:
        A context manager yielding None while these defaults are active.

    Raises:
        TypeError: On scope entry, argument containers are invalid or keyword
            names are not native strings.
    """
    args, kwargs = _snapshot_config(init_args, init_kwargs)
    outer_args, outer_kwargs = _constructor_defaults.get() or (None, {})
    settings = outer_args if args is None else args, {**outer_kwargs, **kwargs}
    token = _constructor_defaults.set(settings)
    try:
        yield
    finally:
        _constructor_defaults.reset(token)


def configure(
    module: ModuleT,
    *,
    init_args: Sequence[Any] | None = None,
    init_kwargs: Mapping[str, Any] | None = None,
) -> ModuleT:
    """Attach constructor settings for replacements of this module occurrence.

    Settings apply to this occurrence only. Calling this function again replaces
    its previous settings. The original native module and its execution remain
    unchanged; no alternative is constructed or inferred.

    Args:
        module: Existing native DSPy module to mark, returned by identity.
        init_args: Optional positional constructor arguments. None uses active
            constructor_defaults(), or retains registration defaults if absent.
            An explicit empty sequence clears positional defaults. The outer
            sequence is copied to a tuple, retaining contained values.
        init_kwargs: Optional constructor keyword arguments overriding registered
            and scoped defaults. The mapping is shallowly copied; values retain
            identity. None supplies no explicit keyword overrides.

    Returns:
        The exact module supplied, carrying private constructor metadata.

    Raises:
        TypeError: The module or argument containers are invalid, keyword names
            are not native strings, or physical instance storage is unsupported.
    """
    if not isinstance(module, dspy.Module):
        raise TypeError("configure requires a native DSPy Module")
    args, kwargs = _snapshot_config(init_args, init_kwargs)
    default_args, default_kwargs = _constructor_defaults.get() or (None, {})
    settings = default_args if args is None else args, {**default_kwargs, **kwargs}
    instance_state(module)[_CONFIG_ATTRIBUTE] = settings
    return module


def _constructor_config(module: dspy.Module) -> tuple[tuple[Any, ...] | None, dict[str, Any]] | None:
    if not isinstance(module, dspy.Module):
        raise TypeError("constructor configuration requires a native DSPy Module")
    state = instance_state(module)
    if _CONFIG_ATTRIBUTE not in state:
        return None
    settings = state[_CONFIG_ATTRIBUTE]
    if type(settings) is not tuple or len(settings) != 2:
        raise TypeError("invalid constructor configuration metadata")
    args, kwargs = settings
    if (args is not None and type(args) is not tuple) or type(kwargs) is not dict:
        raise TypeError("invalid constructor configuration metadata")
    if any(type(key) is not str for key in kwargs):
        raise TypeError("invalid constructor configuration keyword names")
    return args, dict(kwargs)


def _copy_constructor_config(source: dspy.Module, target: dspy.Module) -> None:
    settings = _constructor_config(source)
    if settings is not None:
        args, kwargs = settings
        instance_state(target)[_CONFIG_ATTRIBUTE] = (args, dict(kwargs))
