"""Establish native and TypedModule nominal DSPy module contracts.

Deprecated declarations and forwarding inference are lazy compatibility adapters.
This module neither acquires implementations nor instantiates candidate factories.
"""

import inspect
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType, ModuleType
from typing import Annotated, Any, get_origin

import dspy

from dspy_structure.choice import ModuleChoice
from dspy_structure.configuration import _CONFIG_ATTRIBUTE
from dspy_structure.errors import ContractError
from dspy_structure.module_state import StateInspectionError, instance_state
from dspy_structure.policy import _fixed_policy
from dspy_structure.typed_module import typed_contract


def get_contract(module: dspy.Module) -> type[dspy.Signature] | None:
    """Read canonical native/TypedModule contracts and validate legacy duplicates.

    Args:
        module: Native Predict/ModuleChoice occurrence or a TypedModule composite.

    Returns:
        The exact nominal DSPy signature class, or None when undeclared. Legacy
        non-native .signature declarations remain readable with a warning.

    Raises:
        TypeError: A generic contract is unresolved or invalid.
        ValueError: Generic and exposed legacy declarations conflict.
    """
    generic = typed_contract(module)
    signature = inspect.getattr_static(module, "signature", None)
    if isinstance(signature, type) and issubclass(signature, dspy.Signature):
        if not isinstance(module, (dspy.Predict, ModuleChoice)):
            from dspy_structure.legacy_contracts import composite_contract

            signature = composite_contract(module)
        if generic is not None and generic is not signature:
            raise ValueError("TypedModule and signature attribute declare conflicting nominal contracts")
        return signature
    return generic


def _looks_annotated(hint: Any, owner: type, globalns: dict[str, Any]) -> bool:
    if get_origin(hint) is Annotated:
        return True
    if type(hint) is not str:
        return False
    text = hint.strip().strip("\"'")
    prefix = text.split("[", 1)[0].strip()
    names = prefix.split(".")
    if names[-1] == "Annotated":
        return True
    if not all(name.isidentifier() for name in names):
        return False
    localns = {**vars(owner), owner.__name__: owner}
    value = localns.get(names[0], globalns.get(names[0]))
    for name in names[1:]:
        if type(value) is not ModuleType and not isinstance(value, type):
            return False
        value = inspect.getattr_static(value, name, None)
    return value is Annotated or get_origin(value) is Annotated


def attribute_contracts(module: dspy.Module) -> dict[str, type[dspy.Signature]]:
    """Read deprecated parent annotations only when contract metadata is present."""
    for owner in type(module).__mro__:
        namespace = sys.modules.get(owner.__module__)
        globalns = vars(namespace) if namespace is not None else {}
        annotations = vars(owner).get("__annotations__", {})
        if any(
            not isinstance(name, str) or _looks_annotated(hint, owner, globalns) for name, hint in annotations.items()
        ):
            from dspy_structure.legacy_contracts import attribute_contracts as legacy_attributes

            return legacy_attributes(module)
    return {}


def forward_contract(module: dspy.Module, path: str) -> type[dspy.Signature] | None:
    """Read a deprecated Annotated return declaration only when one is present."""
    forward = inspect.getattr_static(module, "forward", None)
    if not isinstance(forward, FunctionType):
        return None
    owner = next(
        (cls for cls in type(module).__mro__ if vars(cls).get("forward") is forward),
        type(module),
    )
    if _looks_annotated(forward.__annotations__.get("return"), owner, forward.__globals__):
        from dspy_structure.legacy_contracts import forward_contract as legacy_return

        return legacy_return(module, path)
    return None


@dataclass(frozen=True)
class ContractAnalysis:
    """Compilation-local contracts and the active analysis frontier."""

    contracts: dict[int, type[dspy.Signature]]
    nodes: tuple[tuple[str, dspy.Module], ...]


def _analyze_contracts(
    student: dspy.Module,
    *,
    infer: bool = False,
    root_contract: type[dspy.Signature] | None = None,
    path: str = "root",
    stop_at: Callable[[dspy.Module, type[dspy.Signature] | None], bool] | None = None,
) -> ContractAnalysis:
    if not isinstance(student, dspy.Module):
        raise TypeError("student must be a DSPy Module")
    contracts: dict[int, type[dspy.Signature]] = {}
    paths: dict[int, str] = {id(student): path}
    errors: dict[int, Exception] = {}
    declared: set[int] = set()
    children: dict[int, list[tuple[str, dspy.Module]]] = {}

    def merge(module: dspy.Module, signature: type[dspy.Signature]) -> None:
        previous = contracts.get(id(module))
        if previous is not None and previous is not signature:
            raise ValueError(
                f"Conflicting nominal contracts at {paths.get(id(module), path)} for one DSPy module instance"
            )
        contracts[id(module)] = signature

    def declarations(module: dspy.Module, module_path: str) -> None:
        if id(module) in declared:
            return
        if infer:
            # Even a replacement/opaque frontier node will be copied. Validate
            # its own physical storage before stopping, without reading children.
            try:
                instance_state(module, require_native_lookup=True)
            except StateInspectionError as error:
                raise ContractError(module_path, str(error)) from error
        declared.add(id(module))
        paths.setdefault(id(module), module_path)
        selected_root = module is student and root_contract is not None
        generic = typed_contract(module) if selected_root else None
        if not selected_root or generic is not None:
            signature = get_contract(module)
            if signature is not None:
                merge(module, signature)
        if selected_root:
            merge(module, root_contract)
        if infer and (not selected_root or generic is not None):
            signature = forward_contract(module, module_path)
            if signature is not None:
                merge(module, signature)

    def policy(module: dspy.Module) -> bool | None:
        try:
            return _fixed_policy(module)
        except StateInspectionError as error:
            raise ContractError(paths.get(id(module), path), str(error)) from error

    def stopped(module: dspy.Module) -> bool:
        if policy(module) is False:
            return True
        if module is student and root_contract is not None:
            return False
        return stop_at is not None and stop_at(module, contracts.get(id(module)))

    def direct_children(module: dspy.Module, module_path: str) -> list[tuple[str, dspy.Module]]:
        try:
            state = instance_state(module, require_native_lookup=infer)
        except TypeError as error:
            raise ContractError(module_path, str(error)) from error
        for name, signature in attribute_contracts(module).items():
            if name == _CONFIG_ATTRIBUTE:
                continue
            if name not in state:
                raise TypeError(f"Annotated module attribute {name!r} must be initialized on the instance")
            child = state[name]
            if not isinstance(child, dspy.Module):
                raise TypeError(f"Annotated module attribute {name!r} must contain a DSPy Module")
            merge(child, signature)
        result = []
        seen: set[int] = set()

        def collect(value: Any, current_path: str) -> None:
            if isinstance(value, dspy.Module):
                result.append((current_path, value))
                return
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, (list, tuple)):
                items = list.__iter__(value) if isinstance(value, list) else tuple.__iter__(value)
                for index, item in enumerate(items):
                    collect(item, current_path + f"[{index}]")
            elif isinstance(value, dict):
                for key, item in dict.items(value):
                    label = str(key) if type(key) in (str, int, bool) else "unsupported-key"
                    collect(item, current_path + "[" + label + "]")

        for name, value in state.items():
            if name == _CONFIG_ATTRIBUTE:
                continue
            if type(name) is not str:
                raise TypeError("Module state attribute names must be native strings")
            collect(value, module_path + "." + name)
        return result

    # Collect only declaration metadata before inference. This lets annotations on
    # later aliases determine the canonical first occurrence. Errors below a
    # subsequently replaced boundary are deferred and never become active errors.
    queue = deque([(path, student)])
    seen: set[int] = set()
    while queue:
        module_path, module = queue.popleft()
        if id(module) in seen:
            continue
        seen.add(id(module))
        try:
            declarations(module, module_path)
            if stopped(module):
                continue
            children[id(module)] = direct_children(module, module_path)
            queue.extend(children[id(module)])
        except (TypeError, ValueError) as error:
            errors[id(module)] = error

    active: set[int] = set()

    def determine(module: dspy.Module, module_path: str) -> type[dspy.Signature] | None:
        if id(module) in errors:
            raise errors[id(module)]
        declarations(module, module_path)
        known = contracts.get(id(module))
        if known is not None or not infer or policy(module) is not None:
            return known
        if id(module) in active:
            raise ContractError(module_path, "Recursive forwarding has no declared nominal contract")
        active.add(id(module))

        def require_contract(delegate: dspy.Module, delegate_path: str) -> type[dspy.Signature]:
            signature = determine(delegate, delegate_path)
            if signature is None:
                raise ContractError(delegate_path, "Fixed forwarding target has no declared nominal contract")
            return signature

        try:
            from dspy_structure.legacy_contracts import infer_contract

            signature = infer_contract(module, path=module_path, contract_for=require_contract)
            merge(module, signature)
            return signature
        finally:
            active.remove(id(module))

    nodes = []
    queue = deque([(path, student)])
    seen.clear()
    while queue:
        module_path, module = queue.popleft()
        if id(module) in seen:
            continue
        seen.add(id(module))
        determine(module, module_path)
        nodes.append((module_path, module))
        if not stopped(module):
            queue.extend(children.get(id(module), ()))
    return ContractAnalysis(contracts, tuple(nodes))


def discover_contracts(
    student: dspy.Module,
    *,
    infer: bool = False,
    root_contract: type[dspy.Signature] | None = None,
    path: str = "root",
    stop_at: Callable[[dspy.Module, type[dspy.Signature] | None], bool] | None = None,
) -> dict[int, type[dspy.Signature]]:
    """Read nominal contracts with optional boundary-aware strict inference.

    Args:
        student: Native DSPy graph to inspect without constructing alternatives.
        infer: Infer missing active contracts with restricted source analysis.
            False reads explicit declarations only. Explicitly fixed nodes may
            omit their own contract while retaining analysis of their children.
        root_contract: Registration's asserted external contract for an already
            selected factory root. Its children are still analyzed unless opaque.
        path: Diagnostic path prefix, including a selected candidate branch.
        stop_at: Optional predicate stopping at replacement boundaries. The root
            with root_contract bypasses this predicate because it is selected.

    Returns:
        Compilation-local object IDs mapped to exact nominal signature classes.
        Later alias annotations are merged before inference of active modules.

    Raises:
        TypeError: Active declarations or structural attributes are invalid.
        ValueError: Active declarations disagree on a nominal contract.
        ContractError: An active contract cannot be inferred safely.
    """
    return _analyze_contracts(student, infer=infer, root_contract=root_contract, path=path, stop_at=stop_at).contracts
