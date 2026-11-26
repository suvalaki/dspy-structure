"""Alias-aware structural replacement of native DSPy module placeholders."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

import dspy

from dspy_structure.choice import ModuleChoice
from dspy_structure.registry import ComponentSpec, RegistrySnapshot, _state_items, strict_copy


class ArchitectureExpansionError(RuntimeError):
    """A selected recursive architecture exceeded bounded expansion."""


class CategoricalTrial(Protocol):
    """Minimal native Trial/FixedTrial contract."""

    def suggest_categorical(self, name: str, choices: Sequence[str]) -> str: ...


@dataclass(frozen=True)
class DecisionSpec:
    """Metadata registered before the native categorical suggestion hook."""

    parameter_id: str
    path: str
    signature: type[dspy.Signature]
    candidates: tuple[ComponentSpec, ...]
    shared_key: str | None
    visible_structure: Mapping[str, Any]


@dataclass(frozen=True)
class Resolution:
    """A concrete native module plus only active structural selections."""

    program: dspy.Module
    selections: dict[str, str]
    occurrences: dict[str, str]


def _encode(value: str) -> str:
    # Dot is unreserved in URL quoting but is a path separator here.
    return quote(value, safe="").replace(".", "%2E")


def _hidden_choice(value: Any, seen: set[int]) -> bool:
    """Detect accessible choices in unsupported objects without interpreting them."""
    if isinstance(value, ModuleChoice):
        return True
    if id(value) in seen or isinstance(value, type):
        return False
    seen.add(id(value))
    children = []
    if isinstance(value, dict):
        children = list(value.keys()) + list(value.values())
    elif isinstance(value, (list, tuple, set, frozenset)):
        children = list(value)
    children.extend(item for _, item in _state_items(value))
    return any(_hidden_choice(child, seen) for child in children)


def has_choices(student: dspy.Module) -> bool:
    """Use native traversal for ordinary choices, rejecting hidden placeholders."""
    if not isinstance(student, dspy.Module):
        raise TypeError("student must be a DSPy Module")
    native = any(True for _ in student.named_sub_modules(type_=ModuleChoice))
    if not native and _hidden_choice(student, set()):
        raise TypeError("ModuleChoice is hidden in an unsupported container")
    return native


def resolve(
    student: dspy.Module,
    snapshot: RegistrySnapshot,
    trial: CategoricalTrial,
    *,
    decision_sink: Callable[[DecisionSpec], None] | None = None,
    max_depth: int = 32,
    max_choices: int = 256,
) -> Resolution:
    """Resolve active choices on a copy, using native categorical suggestions.

    Paths begin at ``root``. Attributes use ``.a:<escaped name>``, list/tuple
    indices ``.i:<index>``, dictionaries ``.k:s:<escaped string>`` or
    ``.k:i:<integer>``. Candidate expansion uses ``::<escaped ID>``. Shared
    parameters use ``shared::<escaped key>``. First depth-first occurrence wins
    for aliases. Only string and non-boolean integer dictionary keys are
    supported where structural modules occur.
    """
    if not isinstance(student, dspy.Module):
        raise TypeError("student must be a DSPy Module")
    if max_depth < 1 or max_choices < 1:
        raise ValueError("expansion limits must be positive")
    program = strict_copy(student)
    memo: dict[int, Any] = {}
    retained_objects: list[Any] = []
    selections: dict[str, str] = {}
    occurrences: dict[str, str] = {}
    shared: dict[str, tuple[type[dspy.Signature], tuple[str, ...]]] = {}
    count = 0
    active_tuples: set[int] = set()

    def visit(value: Any, path: str, depth: int) -> Any:
        nonlocal count
        if id(value) in memo:
            if isinstance(value, ModuleChoice):
                occurrences[path] = occurrences[memo[id(value)][1]]
                return memo[id(value)][0]
            return memo[id(value)]
        # Replaced placeholders may lose their last graph reference. Keep their
        # identities alive until resolution ends so Python cannot reuse an ID.
        retained_objects.append(value)
        if isinstance(value, ModuleChoice):
            count += 1
            if depth >= max_depth or count > max_choices:
                raise ArchitectureExpansionError("Architecture expansion exceeded configured depth/choice limits")
            candidates = snapshot.find(value.signature)
            if value.candidates is not None:
                requested = set(value.candidates)
                for candidate_id in requested:
                    if snapshot.get(candidate_id).signature is not value.signature:
                        raise ValueError(f"Candidate {candidate_id!r} has an incompatible nominal signature")
                candidates = tuple(item for item in candidates if item.id in requested)
            if not candidates:
                raise ValueError(f"No eligible components for {value.signature.__name__} at {path}")
            ids = tuple(item.id for item in candidates)
            name = path if value.shared_key is None else "shared::" + _encode(value.shared_key)
            if name in shared and shared[name] != (value.signature, ids):
                raise ValueError(f"Incompatible shared choice portfolio for {name!r}")
            shared[name] = (value.signature, ids)
            occurrences[path] = name
            if name not in selections:
                if decision_sink is not None:
                    decision_sink(
                        DecisionSpec(
                            name,
                            path,
                            value.signature,
                            candidates,
                            value.shared_key,
                            {
                                "selections": dict(selections),
                                "occurrences": dict(occurrences),
                                "modules": [node_path for node_path, _ in program.named_sub_modules()],
                            },
                        )
                    )
                selected = trial.suggest_categorical(name, ids)
                if selected not in ids:
                    raise ValueError(f"Trial selected ineligible component {selected!r}")
                selections[name] = selected
            selected = selections[name]
            concrete = snapshot.get(selected).instantiate()
            # Memoize before visiting the candidate so ordinary aliases within it
            # are preserved independently of shared selection keys.
            memo[id(value)] = (concrete, path)
            concrete = visit(concrete, path + "::" + _encode(selected), depth + 1)
            memo[id(value)] = (concrete, path)
            return concrete
        if isinstance(value, dspy.Module):
            memo[id(value)] = value
            for name, child in list(vars(value).items()):
                setattr(value, name, visit(child, path + ".a:" + _encode(name), depth))
        elif isinstance(value, list):
            memo[id(value)] = value
            for index, child in enumerate(value):
                value[index] = visit(child, path + f".i:{index}", depth)
        elif isinstance(value, dict):
            memo[id(value)] = value
            for key, child in list(value.items()):
                if isinstance(key, str):
                    suffix = ".k:s:" + _encode(key)
                elif isinstance(key, int) and not isinstance(key, bool):
                    suffix = f".k:i:{key}"
                elif _hidden_choice(child, set()):
                    raise TypeError("Structural dictionaries require string or integer keys")
                else:
                    continue
                value[key] = visit(child, path + suffix, depth)
        elif type(value) is tuple:
            if not _hidden_choice(value, set()):
                memo[id(value)] = value
                return value
            if id(value) in active_tuples:
                raise TypeError("Cyclic tuples containing module structure are unsupported")
            active_tuples.add(id(value))
            result = tuple(visit(child, path + f".i:{index}", depth) for index, child in enumerate(value))
            active_tuples.remove(id(value))
            memo[id(value)] = result
            return result
        elif _hidden_choice(value, set()):
            raise TypeError(f"ModuleChoice is hidden in an unsupported container at {path}")
        return value

    program = visit(program, "root", 0)
    if has_choices(program):
        raise RuntimeError("Resolution left an unresolved ModuleChoice")
    return Resolution(program, selections, occurrences)
