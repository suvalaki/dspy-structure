"""Native structural replacement with alias-aware, compile-time choice policy."""

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

import dspy

from dspy_structure.choice import ModuleChoice
from dspy_structure.configuration import _CONFIG_ATTRIBUTE, _constructor_config, _copy_constructor_config
from dspy_structure.decisions import DecisionSpec as _DecisionSpec
from dspy_structure.discovery import ContractAnalysis, discover_contracts, get_contract
from dspy_structure.errors import warn_legacy
from dspy_structure.module_state import instance_state, state_items, strict_copy
from dspy_structure.policy import _fixed_policy
from dspy_structure.registry import ComponentRegistry, RegistrySnapshot, get_default_registry


def __getattr__(name: str) -> Any:
    """Preserve the deprecated decision-record import location during migration."""
    if name == "DecisionSpec":
        warn_legacy("resolver.DecisionSpec", "dspy_structure.decisions.DecisionSpec")
        return _DecisionSpec
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class ArchitectureExpansionError(RuntimeError):
    """A selected recursive architecture exceeded bounded expansion."""


class CategoricalTrial(Protocol):
    """Minimal native Trial/FixedTrial contract."""

    def suggest_categorical(self, name: str, choices: Sequence[str]) -> str: ...


@dataclass(frozen=True)
class Resolution:
    """A concrete native module plus only active structural selections."""

    program: dspy.Module
    selections: dict[str, str]
    occurrences: dict[str, str]


@dataclass(frozen=True)
class _ChoiceRequest:
    signature: type[dspy.Signature]
    candidates: tuple[str, ...] | None = None
    shared_key: str | None = None


def _encode(value: str) -> str:
    return quote(value, safe="").replace(".", "%2E")


def _hidden_choice(
    value: Any,
    seen: set[int],
    automatic_ids: set[int] | None = None,
    automatic_signatures: set[type[dspy.Signature]] | None = None,
) -> bool:
    """Inspect physical state without invoking application properties."""
    if isinstance(value, ModuleChoice):
        return True
    if id(value) in seen or isinstance(value, type):
        return False
    seen.add(id(value))
    if isinstance(value, dspy.Module):
        policy = _fixed_policy(value)
        if policy is False:
            # An atomic module can retain ordinary execution, but cannot hide an
            # unresolved explicit placeholder that would later fail at inference.
            return _hidden_choice_children(value, seen, None, None)
        if policy is None and (
            (automatic_ids is not None and id(value) in automatic_ids)
            or (automatic_signatures is not None and get_contract(value) in automatic_signatures)
        ):
            return True
    return _hidden_choice_children(value, seen, automatic_ids, automatic_signatures)


def _hidden_choice_children(value, seen, automatic_ids, automatic_signatures) -> bool:
    children = []
    if isinstance(value, dict):
        children = list(value.keys()) + list(value.values())
    elif isinstance(value, (list, tuple, set, frozenset)):
        children = list(value)
    children.extend(item for name, item in state_items(value) if name != _CONFIG_ATTRIBUTE)
    return any(_hidden_choice(child, seen, automatic_ids, automatic_signatures) for child in children)


def _stop_at(snapshot: RegistrySnapshot, *, auto_discover: bool = True):
    def stop(module, contract):
        policy = _fixed_policy(module)
        return (
            policy is False
            or isinstance(module, ModuleChoice)
            or (auto_discover and policy is None and contract is not None and bool(snapshot.find(contract)))
        )

    return stop


def _analyze_program(student, snapshot, *, root_contract=None, path="root"):
    return discover_contracts(student, infer=True, root_contract=root_contract, path=path, stop_at=_stop_at(snapshot))


def _native_nodes(program: dspy.Module, *, stop=None):
    """Supplement native traversal with physical-state safety and atomic policy."""
    queue = deque([("self", program)])
    seen = set()
    while queue:
        path, value = queue.popleft()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, dspy.Module):
            yield path, value
            if _fixed_policy(value) is False:
                if _hidden_choice_children(value, {id(value)}, None, None):
                    raise ValueError("Opaque fixed subtree contains an unresolved ModuleChoice")
                continue
            if stop is not None and stop(value):
                continue
            queue.extend(
                (path + "." + name, child) for name, child in instance_state(value).items() if name != _CONFIG_ATTRIBUTE
            )
        elif isinstance(value, (list, tuple)):
            queue.extend((path + f"[{index}]", child) for index, child in enumerate(value))
        elif isinstance(value, dict):
            queue.extend((path + f"[{key}]", child) for key, child in value.items())


def has_choices(
    student: dspy.Module,
    snapshot: RegistrySnapshot | None = None,
    *,
    auto_discover: bool = False,
    _analysis: ContractAnalysis | None = None,
) -> bool:
    """Read the active frontier, preserving explicit and fixed-module semantics."""
    if not isinstance(student, dspy.Module):
        raise TypeError("student must be a DSPy Module")
    if auto_discover and snapshot is None:
        raise ValueError("Automatic discovery requires a registry snapshot")
    contracts = (
        (_analysis.contracts if _analysis is not None else _analyze_program(student, snapshot)) if auto_discover else {}
    )

    def eligible(module):
        return (
            snapshot is not None
            and _fixed_policy(module) is None
            and id(module) in contracts
            and bool(snapshot.find(contracts[id(module)]))
        )

    if _analysis is not None:
        nodes = _analysis.nodes
        for _, module in nodes:
            if _fixed_policy(module) is False and _hidden_choice_children(module, {id(module)}, None, None):
                raise ValueError("Opaque fixed subtree contains an unresolved ModuleChoice")
    else:
        nodes = tuple(_native_nodes(student, stop=lambda module: isinstance(module, ModuleChoice) or eligible(module)))
    native = any(isinstance(module, ModuleChoice) for _, module in nodes)
    if not native and not any(eligible(module) for _, module in nodes) and _hidden_choice(student, set()):
        raise TypeError("ModuleChoice is hidden in an unsupported container")
    return native or any(eligible(module) for _, module in nodes)


def resolve(
    student: dspy.Module,
    snapshot: RegistrySnapshot,
    trial: CategoricalTrial,
    *,
    decision_sink: Callable[[_DecisionSpec], None] | None = None,
    max_depth: int = 32,
    max_choices: int = 256,
    auto_discover: bool = False,
    _analysis: ContractAnalysis | None = None,
) -> Resolution:
    """Resolve native module references on a copy using categorical suggestions.

    Internal explicit-choice mode remains the default. Attribute paths use
    ``.a:name``, sequence indices ``.i:0`` and dictionary keys ``.k:s:key`` or
    ``.k:i:1``. Selected branches append ``::id``; shared keys use ``shared::key``.
    IDs and path fragments are percent-escaped, including dots. First depth-first
    occurrence defines an alias's canonical parameter identity.
    """
    if not isinstance(student, dspy.Module):
        raise TypeError("student must be a DSPy Module")
    if max_depth < 1 or max_choices < 1:
        raise ValueError("expansion limits must be positive")
    if auto_discover and _analysis is None:
        _analyze_program(student, snapshot)
    program = strict_copy(student)
    graph = [program]
    contracts = _analyze_program(program, snapshot) if auto_discover else {}
    automatic_ids = {node_id for node_id, contract in contracts.items() if snapshot.find(contract)}
    automatic_signatures = {item.signature for item in snapshot.components} if auto_discover else None
    selections: dict[str, str] = {}
    occurrences: dict[str, str] = {}
    shared = {}
    memo = {}
    resolved_choices = {}
    selected_instances = {}
    tuple_versions = {}
    retained = []
    active_tuples = set()
    count = 0

    def latest(value):
        while id(value) in tuple_versions:
            value = tuple_versions[id(value)]
        return value

    def references(value, target, seen):
        value = latest(value)
        if value is target:
            return True
        if id(value) in seen or isinstance(value, type):
            return False
        seen.add(id(value))
        if isinstance(value, dspy.Module):
            children = (child for name, child in instance_state(value).items() if name != _CONFIG_ATTRIBUTE)
        elif isinstance(value, (list, tuple)):
            children = value
        elif isinstance(value, dict):
            children = value.values()
        else:
            return False
        return any(references(child, target, seen) for child in children)

    def install(target, replacement):
        replaced = {}
        active = set()

        def rewrite(value):
            value = latest(value)
            if value is target:
                return replacement
            if id(value) in replaced:
                return replaced[id(value)]
            if isinstance(value, dspy.Module):
                if _fixed_policy(value) is False:
                    if references(value, target, set()):
                        raise ValueError("A choice alias crosses an opaque fixed subtree boundary")
                    return value
                replaced[id(value)] = value
                for name, child in list(instance_state(value).items()):
                    if name == _CONFIG_ATTRIBUTE:
                        continue
                    changed = rewrite(child)
                    if changed is not child:
                        setattr(value, name, changed)
            elif isinstance(value, list):
                replaced[id(value)] = value
                for index, child in enumerate(value):
                    changed = rewrite(child)
                    if changed is not child:
                        value[index] = changed
            elif isinstance(value, dict):
                replaced[id(value)] = value
                for key, child in list(value.items()):
                    if not isinstance(key, str) and (not isinstance(key, int) or isinstance(key, bool)):
                        if references(child, target, set()):
                            raise TypeError("Structural dictionaries require string or integer keys")
                        continue
                    changed = rewrite(child)
                    if changed is not child:
                        value[key] = changed
            elif type(value) is tuple and references(value, target, set()):
                if id(value) in active:
                    raise TypeError("Cyclic tuples containing module structure are unsupported")
                active.add(id(value))
                changed = tuple(rewrite(child) for child in value)
                active.remove(id(value))
                tuple_versions[id(value)] = changed
                retained.append(value)
                replaced[id(value)] = changed
                return changed
            return value

        graph[0] = rewrite(graph[0])

    def visit(value, path, depth, *, discover_self=True):
        nonlocal count
        value = latest(value)
        if discover_self and id(value) in selected_instances:
            canonical = selected_instances[id(value)]
            occurrences[path] = occurrences[canonical]
            return value
        if id(value) in resolved_choices:
            concrete, canonical = resolved_choices[id(value)]
            occurrences[path] = occurrences[canonical]
            return concrete
        if id(value) in memo:
            return latest(memo[id(value)])
        retained.append(value)
        request = None
        if isinstance(value, ModuleChoice):
            request = _ChoiceRequest(value.signature, value.candidates, value.shared_key)
        elif discover_self and isinstance(value, dspy.Module) and _fixed_policy(value) is None:
            contract = contracts.get(id(value))
            if contract is not None and snapshot.find(contract):
                request = _ChoiceRequest(contract)
        if request is not None:
            count += 1
            if depth >= max_depth or count > max_choices:
                raise ArchitectureExpansionError("Architecture expansion exceeded configured depth/choice limits")
            candidates = snapshot.find(request.signature)
            if request.candidates is not None:
                requested = set(request.candidates)
                for candidate_id in requested:
                    if snapshot.get(candidate_id).signature is not request.signature:
                        raise ValueError(f"Candidate {candidate_id!r} has an incompatible nominal signature")
                candidates = tuple(item for item in candidates if item.id in requested)
            if not candidates:
                raise ValueError(f"No eligible components for {request.signature.__name__} at {path}")
            constructor_config = _constructor_config(value)
            args, kwargs = constructor_config if constructor_config is not None else (None, None)
            configured = []
            for spec in candidates:
                try:
                    configured.append(spec._configured(init_args=args, init_kwargs=kwargs))
                except TypeError as error:
                    raise TypeError(f"Invalid constructor configuration for {spec.id!r} at {path}: {error}") from error
            candidates = tuple(configured)
            ids = tuple(item.id for item in candidates)
            name = path if request.shared_key is None else "shared::" + _encode(request.shared_key)
            if name in shared and shared[name] != (request.signature, ids):
                raise ValueError(f"Incompatible shared choice portfolio for {name!r}")
            shared[name] = (request.signature, ids)
            occurrences[path] = name
            if name not in selections:
                if decision_sink is not None:
                    decision_sink(
                        _DecisionSpec(
                            name,
                            path,
                            request.signature,
                            candidates,
                            request.shared_key,
                            {
                                "selections": dict(selections),
                                "occurrences": dict(occurrences),
                                "modules": [node_path for node_path, _ in _native_nodes(graph[0])],
                            },
                        )
                    )
                selected = trial.suggest_categorical(name, ids)
                if selected not in ids:
                    raise ValueError(f"Trial selected ineligible component {selected!r}")
                selections[name] = selected
            selected = selections[name]
            concrete = next(spec for spec in candidates if spec.id == selected).instantiate()
            _copy_constructor_config(value, concrete)
            resolved_choices[id(value)] = (concrete, path)
            install(value, concrete)
            branch = path + "::" + _encode(selected)
            if auto_discover:
                added = _analyze_program(concrete, snapshot, root_contract=request.signature, path=branch)
                contracts.update(added)
                automatic_ids.update(node_id for node_id, contract in added.items() if snapshot.find(contract))
            concrete = visit(concrete, branch, depth + 1, discover_self=False)
            resolved_choices[id(value)] = (concrete, path)
            selected_instances[id(concrete)] = path
            return concrete
        if isinstance(value, dspy.Module):
            memo[id(value)] = value
            if _fixed_policy(value) is False:
                if _hidden_choice_children(value, {id(value)}, None, None):
                    raise ValueError("Opaque fixed subtree contains an unresolved ModuleChoice")
                return value
            for name, child in list(instance_state(value).items()):
                if name == _CONFIG_ATTRIBUTE:
                    continue
                changed = visit(child, path + ".a:" + _encode(name), depth)
                if changed is not instance_state(value)[name]:
                    setattr(value, name, changed)
        elif isinstance(value, list):
            if any(
                _hidden_choice(item, set(), automatic_ids, automatic_signatures)
                for name, item in state_items(value)
                if name != _CONFIG_ATTRIBUTE
            ):
                raise TypeError(f"Structural choice is hidden in unsupported container attributes at {path}")
            memo[id(value)] = value
            for index, child in enumerate(value):
                changed = visit(child, path + f".i:{index}", depth)
                if changed is not value[index]:
                    value[index] = changed
        elif isinstance(value, dict):
            if any(
                _hidden_choice(item, set(), automatic_ids, automatic_signatures)
                for name, item in state_items(value)
                if name != _CONFIG_ATTRIBUTE
            ):
                raise TypeError(f"Structural choice is hidden in unsupported container attributes at {path}")
            memo[id(value)] = value
            for key, child in list(value.items()):
                if isinstance(key, str):
                    suffix = ".k:s:" + _encode(key)
                elif isinstance(key, int) and not isinstance(key, bool):
                    suffix = f".k:i:{key}"
                elif _hidden_choice(child, set(), automatic_ids, automatic_signatures):
                    raise TypeError("Structural dictionaries require string or integer keys")
                else:
                    continue
                changed = visit(child, path + suffix, depth)
                if changed is not value[key]:
                    value[key] = changed
        elif type(value) is tuple:
            if not _hidden_choice(value, set(), automatic_ids, automatic_signatures):
                memo[id(value)] = value
                return value
            if id(value) in active_tuples:
                raise TypeError("Cyclic tuples containing module structure are unsupported")
            active_tuples.add(id(value))
            children = tuple(visit(child, path + f".i:{index}", depth) for index, child in enumerate(value))
            active_tuples.remove(id(value))
            current = latest(value)
            result = current if all(child is item for child, item in zip(children, current, strict=True)) else children
            memo[id(value)] = result
            return result
        elif _hidden_choice(value, set(), automatic_ids, automatic_signatures):
            raise TypeError(f"Structural choice is hidden in an unsupported container at {path}")
        return value

    graph[0] = visit(program, "root", 0)
    if _hidden_choice(graph[0], set()):
        raise RuntimeError("Resolution left an unresolved ModuleChoice")
    return Resolution(graph[0], selections, occurrences)


def resolve_program(
    student: dspy.Module,
    *,
    params: Mapping[str, str],
    registry: ComponentRegistry | RegistrySnapshot | None = None,
    auto_discover: bool = True,
) -> dspy.Module:
    """Replay exact active architecture parameters without a scorer or study.

    Args:
        student: Original native program, copied without changing its state.
        params: Exact active native trial parameter-to-component-ID mapping.
        registry: An isolated registry, frozen snapshot, or None for the package
            registry. The current portfolio is snapshotted for this replay.
        auto_discover: True discovers ordinary declared/inferred choices. False
            resolves only explicit ModuleChoice nodes.

    Returns:
        A concrete native DSPy module. No metric, dataset, study, selector model
        or evaluation is required.

    Raises:
        TypeError: Registry, parameters, discovery flag or native state is invalid.
        ValueError: Parameters are missing, invalid, inactive or extra, or module
            policies and declarations conflict.
        KeyError: A selected implementation ID is unknown.
    """
    if not isinstance(auto_discover, bool):
        raise TypeError("auto_discover must be a boolean")
    if not isinstance(params, Mapping):
        raise TypeError("params must be a parameter mapping")
    if registry is None:
        registry = get_default_registry()
    if isinstance(registry, ComponentRegistry):
        snapshot = registry.snapshot()
    elif isinstance(registry, RegistrySnapshot):
        snapshot = registry
    else:
        raise TypeError("registry must be a ComponentRegistry or RegistrySnapshot")
    return _resolve_parameters(student, snapshot, params, auto_discover=auto_discover)


def _resolve_parameters(
    student: dspy.Module,
    snapshot: RegistrySnapshot,
    params: Mapping[str, str],
    *,
    auto_discover: bool,
    _analysis: ContractAnalysis | None = None,
) -> dspy.Module:
    """Internal replay sharing an already validated compilation preflight."""
    import optuna

    fixed_params = dict(params)
    result = resolve(
        student, snapshot, optuna.trial.FixedTrial(fixed_params), auto_discover=auto_discover, _analysis=_analysis
    )
    if result.selections != fixed_params:
        raise ValueError("Replay parameters contain extra or inactive structural choices")
    return result.program
