"""Explicit nominal DSPy component registration, independent of search engines."""

import copy
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from inspect import signature as inspect_signature
from types import MappingProxyType
from typing import Any, TypeVar, overload

import dspy

from dspy_structure.configuration import _snapshot_config
from dspy_structure.errors import warn_legacy
from dspy_structure.module_state import state_items as _module_state_items
from dspy_structure.module_state import strict_copy as _strict_copy
from dspy_structure.typed_module import TypedModule, typed_contract


def validate_signature(signature: type[dspy.Signature]) -> None:
    """Require an actual nominal DSPy signature class.

    Args:
        signature: Class to validate; strings and signature instances are invalid.

    Raises:
        TypeError: The value is not a subclass of ``dspy.Signature``.
    """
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


def _validate_factory_call(
    factory: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
    *,
    allow_partial: bool = False,
) -> None:
    constructor = _module_constructor(factory)
    if constructor is not None:
        factory, defaults, keywords = constructor
        args = defaults + args
        kwargs = {**keywords, **(kwargs or {})}
    callables_to_check: list[tuple[Callable[..., Any], tuple[Any, ...]]] = [(factory, ())]
    if isinstance(factory, type) and issubclass(factory, dspy.Module):
        # DSPy's metaclass exposes (*args, **kwargs), hiding required constructor
        # parameters. Inspect both native allocation and initialization directly.
        callables_to_check += [(factory.__new__, (factory,)), (factory.__init__, (factory,))]
    for callable_to_check, bound_receiver in callables_to_check:
        try:
            factory_signature = inspect_signature(callable_to_check)
        except (TypeError, ValueError):
            continue
        try:
            bind = factory_signature.bind_partial if allow_partial else factory_signature.bind
            bind(*bound_receiver, *args, **(kwargs or {}))
        except TypeError as error:
            if args or kwargs:
                raise TypeError(
                    "configured constructor cannot bind init_args/init_kwargs; "
                    "check required parameters, duplicate arguments and argument names"
                ) from None
            raise TypeError("factory must accept zero arguments") from error


def _module_constructor(
    factory: Callable[..., Any],
) -> tuple[type[dspy.Module], tuple[Any, ...], dict[str, Any]] | None:
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = {}
    while type(factory) is partial:
        args = factory.args + args
        kwargs = {**factory.keywords, **kwargs}
        factory = factory.func
    if isinstance(factory, type) and issubclass(factory, dspy.Module):
        return factory, args, kwargs
    return None


@dataclass(frozen=True)
class ComponentSpec:
    """A stable identity and asserted nominal contract for a module factory.

    Prefer constructing records through ``ComponentRegistry.register`` so IDs,
    callable signatures and metadata receive registration validation. Registration
    asserts external behavioral compatibility; internal predictors need not share
    the registered contract, and task correctness is measured during evaluation.

    Args:
        id: Nonempty registry-wide unique implementation ID.
        signature: Exact nominal DSPy signature class implemented externally.
        factory: Construction callable returning a fresh, equivalently
            initialized native module. Decorated module classes may require
            occurrence settings before their constructor binding is complete.
        description: Optional application description, empty by default. It is
            sent to a decision model only when description middleware is enabled.
        metadata: Optional application metadata, empty by default. Registry
            registration copies and freezes ordinary nested containers.

    Attributes:
        id: Stable implementation identity persisted in native Optuna parameters.
        signature: Nominal contract class, compared by class identity.
        factory: Application-owned construction callable; closures and external
            resources remain the application's stability responsibility.
        description: Human-readable implementation description.
        metadata: Application information, independent of scores/search policy.
    """

    id: str
    signature: type[dspy.Signature]
    factory: Callable[[], dspy.Module]
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def _configured(
        self,
        *,
        init_args: Sequence[Any] | None = None,
        init_kwargs: Mapping[str, Any] | None = None,
    ) -> "ComponentSpec":
        """Bind one occurrence's settings without constructing the implementation."""
        args, kwargs = _snapshot_config(init_args, init_kwargs)
        constructor = _module_constructor(self.factory)
        if constructor is None:
            if args or kwargs:
                raise TypeError(
                    "constructor overrides require a module class or functools.partial of a module class; "
                    "opaque factories and prototypes do not support overrides"
                )
            _validate_factory_call(self.factory)
            return self
        module_class, defaults, keywords = constructor
        effective_args = defaults if args is None else args
        effective_kwargs = {**keywords, **kwargs}
        _validate_factory_call(module_class, effective_args, effective_kwargs)
        if args is None and not kwargs:
            return self
        factory = partial(module_class, *effective_args, **effective_kwargs)
        return replace(self, factory=factory)

    def instantiate(self) -> dspy.Module:
        """Construct this implementation without evaluating or optimizing it.

        Returns:
            The native module returned by the registered factory. Factory
            freshness, equivalent initial state and behavior are caller contracts.

        Raises:
            TypeError: Known constructor arguments remain incomplete or invalid,
                the factory does not return a ``dspy.Module``, or its generic
                contract is invalid or differs from registration.
                Exceptions raised by application factory code propagate unchanged.
        """
        _validate_factory_call(self.factory)
        module = self.factory()
        if not isinstance(module, dspy.Module):
            raise TypeError(f"Factory {self.id!r} did not return a DSPy Module")
        declared = typed_contract(module)
        if declared is not None and declared is not self.signature:
            raise TypeError(
                f"Factory {self.id!r} declares TypedModule[{declared.__qualname__}], "
                f"but is registered for {self.signature.__qualname__}"
            )
        return module


@dataclass(frozen=True)
class RegistrySnapshot:
    """An ordered immutable portfolio for one compilation or replay.

    Obtain snapshots through ``ComponentRegistry.snapshot``. Subsequent registry
    registrations do not alter them. Records preserve registration order; the
    snapshot does not freeze arbitrary factory closures or external resources.

    Args:
        components: Ordered component records eligible for this snapshot.

    Attributes:
        components: Immutable tuple of component records used by resolution.
    """

    components: tuple[ComponentSpec, ...]

    def find(self, signature: type[dspy.Signature]) -> tuple[ComponentSpec, ...]:
        """Find implementations for one exact nominal contract.

        Args:
            signature: Native signature class; matching schemas/names do not match.

        Returns:
            Matching records in registration order, or an empty tuple.

        Raises:
            TypeError: ``signature`` is not a DSPy signature class.
        """
        validate_signature(signature)
        return tuple(item for item in self.components if item.signature is signature)

    def get(self, component_id: str) -> ComponentSpec:
        """Look up one explicitly registered implementation.

        Args:
            component_id: Exact stable ID to retrieve.

        Returns:
            The corresponding component record, without instantiating it.

        Raises:
            KeyError: The snapshot has no record with this ID.
        """
        for item in self.components:
            if item.id == component_id:
                return item
        raise KeyError(f"Unknown component ID: {component_id!r}")


class ComponentRegistry:
    """Application-owned explicit implementations, independent of optimization.

    A registry begins empty. Registration is explicit and preserves order; it
    neither scans application code nor invokes inactive factories. Native module
    contracts and explicit annotations identify eligible occurrences during
    automatic structural compilation. Entries cannot be replaced under an ID.
    """

    def __init__(self) -> None:
        """Create an empty registry without global registration state."""
        self._components: dict[str, ComponentSpec] = {}

    @property
    def components(self) -> tuple[ComponentSpec, ...]:
        """All current records as a tuple in deterministic registration order."""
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

        Args:
            signature: Exact nominal DSPy signature class implemented externally.
            factory: Zero-argument callable or module class. Its return type is
                checked when selected, without constructing inactive candidates.
            id: Nonempty ID unique across this entire registry.
            description: Optional implementation description; defaults to empty.
            metadata: Optional mapping of application information. Ordinary nested
                mappings/lists/sets are copied and frozen; defaults to empty.

        Returns:
            The immutable component record added to the registry.

        Raises:
            TypeError: The signature is invalid, factory is not callable, or its
                inspectable call signature cannot be invoked without arguments.
            ValueError: ``id`` is empty, is not a string, or is already registered.
        """
        return self._register(signature, factory, id=id, description=description, metadata=metadata)

    def _register(
        self,
        signature: type[dspy.Signature],
        factory: Callable[[], dspy.Module],
        *,
        id: str,
        description: str = "",
        metadata: Mapping[str, Any] | None = None,
        allow_partial: bool = False,
    ) -> ComponentSpec:
        validate_signature(signature)
        if not isinstance(id, str) or not id:
            raise ValueError("component id must be a nonempty string")
        if id in self._components:
            raise ValueError(f"Duplicate component ID: {id!r}")
        if not callable(factory):
            raise TypeError("factory must be callable")
        _validate_factory_call(factory, allow_partial=allow_partial)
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
        """Register a copied prototype while preserving native optimized state.

        The prototype is copied at registration, then copied again whenever its
        component is instantiated. Demonstrations, instructions, compilation flags
        and supported aliases survive; subsequent prototype mutations are isolated.

        Args:
            signature: Exact nominal DSPy signature class implemented externally.
            module: Native module prototype with safely copyable mutable state.
            id: Nonempty ID unique across the registry.
            description: Optional description, empty by default.
            metadata: Optional copied/frozen application information; defaults
                to an empty mapping.

        Returns:
            A component record whose factory produces native prototype copies.

        Raises:
            TypeError: The prototype/signature is invalid or native copying cannot
                guarantee supported state isolation. Mutable unordered members
                are unsupported; scalar sets and immutable nested tuples work.
            ValueError: The ID is empty, is not a string, or is already registered.
        """
        if not isinstance(module, dspy.Module):
            raise TypeError("prototype must be a DSPy Module")
        prototype = _strict_copy(module)
        return self.register(
            signature, lambda: _strict_copy(prototype), id=id, description=description, metadata=metadata
        )

    def find(self, signature: type[dspy.Signature]) -> tuple[ComponentSpec, ...]:
        """Inspect all implementations of one exact nominal contract.

        Args:
            signature: DSPy signature class to match by identity.

        Returns:
            Matching records in registration order, or an empty tuple. Factories
            are not invoked.

        Raises:
            TypeError: The supplied contract is not a DSPy signature class.
        """
        return self.snapshot().find(signature)

    def get(self, component_id: str) -> ComponentSpec:
        """Inspect a registered implementation by stable identity.

        Args:
            component_id: Exact registry-wide implementation ID.

        Returns:
            The component record, without instantiating it.

        Raises:
            KeyError: No implementation is registered under this ID.
        """
        return self._components[component_id]

    def snapshot(self) -> RegistrySnapshot:
        """Capture current eligibility in a fixed ordered portfolio.

        Returns:
            A snapshot unaffected by later registrations. Registered metadata is
            already frozen; factories and external resources remain application
            code and must stay stable throughout a study and its reconstruction.
        """
        return RegistrySnapshot(self.components)

    def clear(self) -> None:
        """Remove current registrations for an explicit application lifecycle reset.

        Existing snapshots retain their records and portfolios. Clear between
        independent runs; replay and study resumption still require the original
        compatible registrations and stable factories.
        """
        self._components.clear()


_default_registry = ComponentRegistry()
_scoped_registry: ContextVar[ComponentRegistry | None] = ContextVar("dspy_structure_registry", default=None)
ModuleClassT = TypeVar("ModuleClassT", bound=type[TypedModule[Any]])


def __getattr__(name: str) -> Any:
    """Warn when callers explicitly request historical state-helper locations."""
    if name == "strict_copy":
        warn_legacy(
            "dspy_structure.registry.strict_copy",
            "ComponentRegistry.register_module() or resolve_program(); copying is private to dspy_structure.module_state",
        )
        return _strict_copy
    if name == "_state_items":
        warn_legacy(
            "dspy_structure.registry._state_items",
            "native DSPy module APIs; physical state inspection is private to dspy_structure.module_state",
        )
        return _module_state_items
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_default_registry() -> ComponentRegistry:
    """Return the active scoped registry or the process-local package default.

    The registry begins empty and is populated only by explicit registration or
    the ``register`` decorator. Importing a module that defines decorated classes
    runs those registrations; the package performs no scanning or implicit
    subclass registration. Duplicate IDs, including during reload, remain errors.

    Returns:
        The registry selected by the current registry_scope, or the process-local
        singleton outside a scope. Scopes do not clear either registry on exit.
        Applications may use ``clear`` between independent runs or supply an
        explicit isolated registry.
    """
    scoped = _scoped_registry.get()
    return _default_registry if scoped is None else scoped


@contextmanager
def registry_scope(registry: ComponentRegistry | None = None) -> Generator[ComponentRegistry, None, None]:
    """Select a context-local default registry for registration and optimizers.

    Omitted-registry decorators consult this scope when applied to a class.
    Explicit registry arguments take precedence. StructuralOptimizer captures
    its default registry at construction and may compile after the scope exits.
    Nested scopes restore their previous target, including on exceptions.

    The scope only selects a registry; it does not clear entries, roll back
    registration or reset frozen portfolios. ContextVar propagation follows
    standard Python behavior: newly created async tasks inherit the current
    target, and may independently enter their own scopes.

    Args:
        registry: Existing ComponentRegistry to use, or None to create a fresh
            isolated registry each time the context manager is entered.

    Returns:
        A context manager yielding the selected mutable ComponentRegistry.
        Registrations remain available on that object after scope exit.

    Raises:
        TypeError: A supplied registry is not a ComponentRegistry.
    """
    if registry is not None and not isinstance(registry, ComponentRegistry):
        raise TypeError("registry must be a ComponentRegistry or None")
    target = ComponentRegistry() if registry is None else registry
    token = _scoped_registry.set(target)
    try:
        yield target
    finally:
        _scoped_registry.reset(token)


@overload
def register(
    module_class: ModuleClassT,
    *,
    id: str | None = None,
    description: str = "",
    metadata: Mapping[str, Any] | None = None,
    registry: ComponentRegistry | None = None,
    init_args: Sequence[Any] = (),
    init_kwargs: Mapping[str, Any] | None = None,
) -> ModuleClassT: ...


@overload
def register(
    module_class: None = None,
    *,
    id: str | None = None,
    description: str = "",
    metadata: Mapping[str, Any] | None = None,
    registry: ComponentRegistry | None = None,
    init_args: Sequence[Any] = (),
    init_kwargs: Mapping[str, Any] | None = None,
) -> Callable[[ModuleClassT], ModuleClassT]: ...


def register(
    module_class: ModuleClassT | None = None,
    *,
    id: str | None = None,
    description: str = "",
    metadata: Mapping[str, Any] | None = None,
    registry: ComponentRegistry | None = None,
    init_args: Sequence[Any] = (),
    init_kwargs: Mapping[str, Any] | None = None,
) -> ModuleClassT | Callable[[ModuleClassT], ModuleClassT]:
    """Register a concrete TypedModule class, preserving the original class.

    Use bare ``@register`` or configure ``@register(id="stable_id")``. The exact
    nominal contract comes from the concrete generic class declaration. The class
    is stored directly when its zero-argument constructor is complete, or through
    functools.partial when arguments are supplied or still required. Missing
    required arguments may be supplied with configure() on an occurrence. Unknown
    or duplicate arguments fail at decoration. Decoration never instantiates a
    module, calls forward, or wraps native execution. Subclasses are not auto-registered.

    Args:
        module_class: Concrete TypedModule subclass for bare decoration. Leave
            None, the default, when requesting a configured decorator.
        id: Optional registry-wide implementation ID. None derives
            ``module_class.__module__ + "." + module_class.__qualname__``.
            An explicit nonempty ID is recommended for stability across renames.
        description: Optional implementation description; defaults to empty.
        metadata: Optional copied/frozen application information; defaults to an
            empty mapping through normal registry registration.
        registry: Explicit isolated ComponentRegistry, or None to use the active
            scoped registry or package default returned by get_default_registry
            when the decorator is applied to a class.
        init_args: Constructor positional arguments, empty by default. Must be a
            non-string sequence. The outer sequence is snapshotted as a tuple;
            contained dependencies retain their original identities.
        init_kwargs: Constructor keyword arguments, None by default. Must be a
            mapping with string keys. The outer mapping is copied; contained
            dependencies are retained by reference. No dependencies are copied or
            constructed, and configuration is not included in study identity.

    Returns:
        The same class object for bare decoration, or a decorator returning that
        same class object when called with configuration only.

    Raises:
        TypeError: The target is not a class with a concrete valid TypedModule
            contract, supplied constructor arguments cannot bind, argument containers are
            invalid, or registry is invalid. Known constructor signatures are
            checked without instantiation; application constructor errors still
            propagate when the component is selected.
        ValueError: The implementation ID is invalid or already registered. IDs
            are never silently replaced, including when decorated code reloads.
    """
    if registry is not None and not isinstance(registry, ComponentRegistry):
        raise TypeError("registry must be a ComponentRegistry")
    if not isinstance(init_args, Sequence) or isinstance(init_args, (str, bytes, bytearray)):
        raise TypeError("init_args must be a non-string sequence")
    if init_kwargs is not None and not isinstance(init_kwargs, Mapping):
        raise TypeError("init_kwargs must be a mapping with string keys")
    constructor_args = tuple(init_args)
    constructor_kwargs = dict(init_kwargs) if init_kwargs is not None else {}
    if any(not isinstance(key, str) for key in constructor_kwargs):
        raise TypeError("init_kwargs must be a mapping with string keys")

    def decorate(candidate: ModuleClassT) -> ModuleClassT:
        if not isinstance(candidate, type):
            raise TypeError("register requires a concrete TypedModule subclass")
        signature = typed_contract(candidate)
        if signature is None:
            raise TypeError("register requires a concrete TypedModule subclass")
        component_id = id if id is not None else f"{candidate.__module__}.{candidate.__qualname__}"
        target = get_default_registry() if registry is None else registry
        factory: Callable[[], dspy.Module] = candidate
        _validate_factory_call(candidate, constructor_args, constructor_kwargs, allow_partial=True)
        if constructor_args or constructor_kwargs:
            factory = partial(candidate, *constructor_args, **constructor_kwargs)
        else:
            try:
                _validate_factory_call(candidate)
            except TypeError:
                factory = partial(candidate)
        target._register(
            signature, factory, id=component_id, description=description, metadata=metadata, allow_partial=True
        )
        return candidate

    return decorate if module_class is None else decorate(module_class)
