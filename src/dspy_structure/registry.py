"""Declared strategies, deterministic constructor adapters and native trial choices."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any
from urllib.parse import quote

import dspy
import optuna

from dspy_structure.typed_module import typed_contract

Trial = optuna.Trial | optuna.trial.FixedTrial


def _signature(signature: type[dspy.Signature]) -> None:
    if not isinstance(signature, type) or not issubclass(signature, dspy.Signature):
        raise TypeError("signature must be a native DSPy Signature class")


def _fragment(value: str) -> str:
    return quote(value, safe="").replace(".", "%2E")


@dataclass(frozen=True)
class Candidate:
    """Registered class identity and its fixed direct dependency contracts."""

    id: str
    signature: type[dspy.Signature]
    implementation: type[dspy.Module]
    children: Mapping[str, type[dspy.Signature]]
    description: str = ""


@dataclass(frozen=True)
class _Adapter:
    pattern: tuple[str | None, ...]
    function: Callable[..., Any]


@dataclass(frozen=True)
class _Dependency:
    id: str
    provided_type: type


@dataclass(frozen=True)
class _Selected:
    """Temporary selected calls, discarded after materialisation; never executed at inference."""

    candidate: Candidate
    adapter: Callable[..., dspy.Module]
    children: dict[str, "_Selected"]


class Build:
    """An adapter's access to preselected children and named shared dependencies.

    Dependency names come from registration, not module attributes. A child is
    materialised once with explicit arguments for its own adapter. To share its
    instance, reuse that ordinary module. Shared dependencies are lazy and cached
    by ID for this build only. This context expires on adapter return.
    """

    def __init__(self, selection: _Selected | None, construction: "_Construction"):
        self._selection = selection
        self._construction = construction
        self._requested: set[str] = set()
        self._built: set[str] = set()
        self._active = True

    def child(self, name: str, **kwargs: Any) -> dspy.Module:
        """Materialise one already-selected child, without any sampling.

        Args:
            name: Direct dependency name declared on this implementation.
            **kwargs: Passed directly to the child's selected constructor adapter.

        Returns:
            The exact selected implementation instance with its nominal contract.

        Raises:
            RuntimeError: The owning adapter has returned.
            ValueError: Name is undeclared or already requested.
            TypeError: Child adapter's arguments or result are incompatible.
        """
        if not self._active:
            raise RuntimeError("Build contexts expire when their adapter returns")
        if self._selection is None:
            raise RuntimeError("shared dependency providers cannot request structural children")
        if not isinstance(name, str) or name not in self._selection.children:
            raise ValueError("child name must be a declared direct dependency")
        if name in self._requested:
            raise ValueError("a declared child may only be requested once; reuse its instance explicitly")
        self._requested.add(name)
        program = _materialize(self._selection.children[name], kwargs, self._construction)
        self._built.add(name)
        return program

    def shared(self, dependency: str | type) -> Any:
        """Get one lazily constructed dependency, shared by ID within this build.

        Args:
            dependency: Exact dependency ID, or its uniquely declared type.

        Returns:
            The cached instance, validated with isinstance against its declared type.
            Subclasses are allowed. Application code owns lifetime and cleanup.

        Raises:
            RuntimeError: Context expired or dependency providers form a cycle.
            ValueError: Reference is unknown/ambiguous, wrong-kind, or lacks an adapter.
            TypeError: Reference/result is invalid, or provider binding fails.
            Exception: Provider failures propagate and are retained for this build.
        """
        if not self._active:
            raise RuntimeError("Build contexts expire when their adapter returns")
        return self._construction.shared(dependency)


class Registry:
    """Explicit component classes, shared dependencies and constructor adapters.

    Register classes/dependencies first, then adapters. Type references resolve
    immediately to unique registered string IDs; later enrollment never retargets
    an already resolved ID. Finish all enrollment before the first build freezes
    both components and adapters. No class is auto-enrolled or constructed.

    Builders/factories from 0.2.0rc1 are removed. Adapters own fresh equivalent
    initialization, argument binding and resources. A nominal contract asserts
    execution compatibility; it does not prove behavior or arbitrary Python wiring.

    Args:
        max_depth: Positive maximum selected depth including the root.
        max_choices: Positive maximum selected occurrences per build.
    """

    def __init__(self, *, max_depth: int = 32, max_choices: int = 256):
        for value in (max_depth, max_choices):
            if type(value) is not int or value < 1:
                raise ValueError("selection limits must be positive integers")
        self.max_depth = max_depth
        self.max_choices = max_choices
        self._components: list[Candidate] = []
        self._dependencies: list[_Dependency] = []
        self._adapters: dict[str, list[_Adapter]] = {}
        self._frozen = False

    def _open(self) -> None:
        if self._frozen:
            raise RuntimeError("component, dependency and adapter enrollment is frozen after the first build")

    def _identifier(self, implementation: type, identifier: str | None) -> str:
        if identifier is None:
            identifier = implementation.__module__ + "." + implementation.__qualname__
        if (
            not isinstance(identifier, str)
            or not identifier
            or any(item.id == identifier for item in (*self._components, *self._dependencies))
        ):
            raise ValueError("candidate and dependency IDs must be nonempty unique strings")
        return identifier

    @property
    def components(self) -> tuple[Candidate, ...]:
        """Inspect immutable component records in enrollment order."""
        return tuple(self._components)

    def candidates(self, signature: type[dspy.Signature]) -> tuple[Candidate, ...]:
        """Return alternatives matching exact nominal identity.

        Args:
            signature: Native Signature class whose alternatives are requested.

        Returns:
            Ordered immutable records, or an empty tuple for an unenrolled contract.

        Raises:
            TypeError: Contract is not a native Signature class.
        """
        _signature(signature)
        return tuple(item for item in self._components if item.signature is signature)

    def register(
        self,
        signature: type[dspy.Signature],
        implementation: type[dspy.Module],
        *,
        id: str | None = None,
        children: Mapping[str, type[dspy.Signature]] | None = None,
        description: str = "",
    ) -> None:
        """Declare a pre-existing class and its fixed direct child contracts.

        Args:
            signature: Exact native nominal execution contract.
            implementation: Concrete TypedModule class, or native Predict class.
            id: Stable unique ID; defaults to implementation module + qualified name.
            children: Ordered direct dependency names mapped to nominal contracts.
            description: Public semantic evidence for DecisionSampler.

        Raises:
            RuntimeError: Enrollment is frozen.
            TypeError: Class/contract/dependencies/description are invalid.
            ValueError: ID collides or a child name is empty.
        """
        self._open()
        _signature(signature)
        if not isinstance(implementation, type) or not issubclass(implementation, dspy.Module):
            raise TypeError("implementation must be a native DSPy module class, not a factory")
        declared = typed_contract(implementation)
        if declared is not signature and not (declared is None and issubclass(implementation, dspy.Predict)):
            raise TypeError("implementation must declare the exact TypedModule contract or be a native Predict class")
        if not isinstance(description, str):
            raise TypeError("description must be a string")
        id = self._identifier(implementation, id)
        if children is not None and not isinstance(children, Mapping):
            raise TypeError("children must map direct names to Signature contracts")
        dependencies = dict(children) if children is not None else {}
        for name, contract in dependencies.items():
            if not isinstance(name, str) or not name:
                raise ValueError("child names must be nonempty strings")
            _signature(contract)
        self._components.append(Candidate(id, signature, implementation, MappingProxyType(dependencies), description))

    def dependency(self, provided_type: type, *, id: str | None = None) -> None:
        """Declare a named shared construction target, without calling its provider.

        Args:
            provided_type: Ordinary class used to validate the provider's result
                with isinstance. It needs no DSPy execution signature.
            id: Unique logical instance name; defaults to type module + qualified name.
                Multiple names can declare independent instances of the same type.

        Raises:
            RuntimeError: Enrollment is frozen.
            TypeError: provided_type is not a class.
            ValueError: ID is invalid or collides with a component/dependency ID.
        """
        self._open()
        if not isinstance(provided_type, type):
            raise TypeError("provided_type must be a class")
        self._dependencies.append(_Dependency(self._identifier(provided_type, id), provided_type))

    def _target(self, reference: str | type, kind: type | None = None) -> Candidate | _Dependency:
        targets = (*self._components, *self._dependencies)
        if isinstance(reference, str):
            matches = [item for item in targets if item.id == reference]
            if matches and kind is not None and not isinstance(matches[0], kind):
                raise ValueError("reference has the wrong kind: component versus shared dependency")
        elif isinstance(reference, type):
            matches = [
                item
                for item in targets
                if (kind is None or isinstance(item, kind))
                and (item.implementation if isinstance(item, Candidate) else item.provided_type) is reference
            ]
            if (
                not matches
                and kind is not None
                and any(
                    (item.implementation if isinstance(item, Candidate) else item.provided_type) is reference
                    for item in targets
                )
            ):
                raise ValueError("reference has the wrong kind: component versus shared dependency")
        else:
            raise TypeError("reference must be a registered type or string ID")
        if not matches:
            raise ValueError("unknown registered implementation or dependency reference")
        if len(matches) != 1:
            raise ValueError("ambiguous registered type; use an exact string ID")
        return matches[0]

    def _component(self, reference: str | type) -> Candidate:
        target = self._target(reference, Candidate)
        assert isinstance(target, Candidate)
        return target

    def adapter(
        self,
        implementation: str | type,
        *,
        children: Mapping[str, str | type] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Enroll a component constructor or a named shared dependency provider.

        Args:
            implementation: Uniquely registered component/dependency type, or exact ID.
            children: Partial direct pattern. Omitted slots or their exact Signature
                mean contract fallback. Registered implementation types/IDs mean
                exact selection. Type references resolve now, without auto-enrollment.
                A shared dependency provider has no structural children; its pattern
                must be omitted or empty and it receives only its Build context.

        Returns:
            Decorator preserving the original adapter function unchanged.

        Raises:
            RuntimeError: Enrollment is frozen.
            TypeError: Pattern/function/reference types are invalid.
            ValueError: Unknown/ambiguous/wrong-contract references, unknown slots,
                or duplicate normalized patterns.
        """
        self._open()
        component = self._target(implementation)
        if children is not None and not isinstance(children, Mapping):
            raise TypeError("adapter children must be a direct dependency pattern mapping")
        slots = component.children if isinstance(component, Candidate) else {}
        pattern: dict[str, str | None] = dict.fromkeys(slots)
        for name, reference in (children or {}).items():
            if name not in slots:
                raise ValueError("adapter pattern contains an unknown direct child slot")
            contract = slots[name]
            if isinstance(reference, type) and issubclass(reference, dspy.Signature):
                if reference is not contract:
                    raise ValueError("contract fallback must match the child's exact nominal signature")
            else:
                selected = self._component(reference)
                if selected.signature is not contract:
                    raise ValueError("child candidate has the wrong nominal contract")
                pattern[name] = selected.id
        normalized = tuple(pattern.values())

        def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
            self._open()
            if not callable(function):
                raise TypeError("adapter must be callable")
            adapters = self._adapters.setdefault(component.id, [])
            if any(item.pattern == normalized for item in adapters):
                raise ValueError("duplicate normalized adapter pattern")
            adapters.append(_Adapter(normalized, function))
            return function

        return decorate

    def _dispatch(self, candidate: Candidate | _Dependency, children: Mapping[str, Candidate]) -> Callable[..., Any]:
        chosen = tuple(child.id for child in children.values())
        matches = [
            adapter
            for adapter in self._adapters.get(candidate.id, ())
            if all(
                expected is None or expected == actual for expected, actual in zip(adapter.pattern, chosen, strict=True)
            )
        ]
        if not matches:
            raise ValueError(f"No applicable adapter for {candidate.id!r}")

        def dominates(left: _Adapter, right: _Adapter) -> bool:
            return left.pattern != right.pattern and all(
                other is None or own == other for own, other in zip(left.pattern, right.pattern, strict=True)
            )

        best = [item for item in matches if not any(dominates(other, item) for other in matches)]
        if len(best) != 1:
            raise ValueError(f"Ambiguous incomparable adapter patterns for {candidate.id!r}")
        return best[0].function

    def build(self, signature: type[dspy.Signature], trial: Trial, **kwargs: Any) -> dspy.Module:
        """Select/resolve the complete active structure, then construct its modules.

        Args:
            signature: Root nominal contract; no initial student is required.
            trial: Native Trial for selection or FixedTrial for scorer-free replay.
            **kwargs: Common external arguments to the root's selected adapter.

        Returns:
            Ordinary native program. No trial, registry or selection record is
            attached by this package. Adapters must not retain Build contexts.

        Raises:
            TypeError: Trial/contract/adapter result is invalid; normal Python
                argument-binding and constructor exceptions propagate.
            ValueError: Selection, dispatch, limits or child consumption is invalid.

        Order: choose a parent, choose all its direct children in declaration
        order, resolve its adapter, then recurse through those children. Finish
        all active selection/dispatch before invoking any application adapter.
        Constructor arguments derived by parents can only bind during construction.
        A constructor failure never retries a fallback adapter.

        Replay needs unchanged code/IDs/arguments. FixedTrial ignores extra unused
        params and restores initialization, not evaluation-mutated winning state.
        Each call owns fresh lazy dependency caches. Providers own no automatic
        cleanup; application code manages resources and persistence limitations.
        """
        _signature(signature)
        if not isinstance(trial, (optuna.Trial, optuna.trial.FixedTrial)):
            raise TypeError("build requires a native Optuna Trial or FixedTrial")
        self._frozen = True
        selector = _Selector(self, trial)
        root = selector.choose(signature, "root", 0)
        return _materialize(selector.select(root, "root", 0), kwargs, _Construction(self))


class _Construction:
    """One build's lazy values, failures and in-progress dependency path."""

    def __init__(self, registry: Registry):
        self.registry = registry
        self.values: dict[str, Any] = {}
        self.failures: dict[str, BaseException] = {}
        self.pending: list[str] = []

    def shared(self, reference: str | type) -> Any:
        dependency = self.registry._target(reference, _Dependency)
        assert isinstance(dependency, _Dependency)
        key = dependency.id
        if key in self.values:
            return self.values[key]
        if key in self.failures:
            raise self.failures[key]
        if key in self.pending:
            cycle = self.pending[self.pending.index(key) :]
            error = RuntimeError("Shared dependency cycle: " + " -> ".join((*cycle, key)))
            for member in cycle:
                self.failures[member] = error
            raise error
        self.pending.append(key)
        try:
            context = Build(None, self)
            try:
                value = self.registry._dispatch(dependency, {})(context)
            finally:
                context._active = False
            if key in self.failures:
                raise self.failures[key]
            if not isinstance(value, dependency.provided_type):
                raise TypeError(f"Shared dependency {key!r} must return an instance of its declared type")
            self.values[key] = value
            return value
        except BaseException as error:
            self.failures[key] = error
            raise
        finally:
            self.pending.pop()


class _Selector:
    def __init__(self, registry: Registry, trial: Trial):
        self.registry = registry
        self.trial = trial
        self.count = 0

    def choose(self, signature: type[dspy.Signature], path: str, depth: int) -> Candidate:
        self.count += 1
        if depth >= self.registry.max_depth or self.count > self.registry.max_choices:
            raise ValueError("selection exceeded max_depth or max_choices")
        candidates = self.registry.candidates(signature)
        if not candidates:
            raise ValueError(f"No registered candidates for {signature.__qualname__}")
        metadata = {
            "parameter_id": path,
            "signature": {
                "name": f"{signature.__module__}.{signature.__qualname__}",
                "instructions": signature.instructions,
                "fields": [
                    {
                        "name": name,
                        "type": str(field.annotation),
                        "role": "input" if name in signature.input_fields else "output",
                        "description": (
                            field.json_schema_extra.get("desc", "") if isinstance(field.json_schema_extra, dict) else ""
                        ),
                    }
                    for name, field in signature.fields.items()
                ],
            },
            "candidate_ids": [item.id for item in candidates],
            "descriptions": {item.id: item.description for item in candidates},
            "children": {
                item.id: {
                    name: contract.__module__ + "." + contract.__qualname__ for name, contract in item.children.items()
                }
                for item in candidates
            },
        }
        construction = dict(self.trial.user_attrs.get("construction", {}))
        construction[path] = metadata
        self.trial.set_user_attr("construction", construction)
        selected = self.trial.suggest_categorical(path, metadata["candidate_ids"])
        if selected not in metadata["candidate_ids"]:
            raise ValueError("Trial selected an ineligible candidate")
        return next(item for item in candidates if item.id == selected)

    def select(self, candidate: Candidate, path: str, depth: int) -> _Selected:
        branch = path + "::" + _fragment(candidate.id)
        selected = {
            name: self.choose(contract, branch + ".a:" + _fragment(name), depth + 1)
            for name, contract in candidate.children.items()
        }
        adapter = self.registry._dispatch(candidate, selected)
        children = {
            name: self.select(child, branch + ".a:" + _fragment(name), depth + 1) for name, child in selected.items()
        }
        return _Selected(candidate, adapter, children)


def _materialize(selection: _Selected, kwargs: dict[str, Any], construction: _Construction) -> dspy.Module:
    context = Build(selection, construction)
    try:
        program = selection.adapter(context, **kwargs)
    finally:
        context._active = False
    missing = selection.children.keys() - context._built
    if missing:
        raise ValueError(f"Adapter did not consume declared children: {sorted(missing)}")
    candidate = selection.candidate
    if type(program) is not candidate.implementation:
        raise TypeError(f"Adapter must return the exact selected implementation {candidate.id!r}")
    declared = typed_contract(program)
    if isinstance(program, dspy.Predict):
        if declared is not None and declared is not program.signature:
            raise TypeError("Predict and TypedModule declare conflicting nominal contracts")
        declared = program.signature
    if declared is not candidate.signature:
        raise TypeError("Adapter result has the wrong exact nominal execution contract")
    return program
