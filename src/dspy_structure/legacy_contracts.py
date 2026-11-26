"""Deprecated contract declarations retained until the next breaking release.

These adapters are loaded lazily. Canonical native/TypedModule contracts do not
need the annotation reader or the source-inference compatibility adapter.
"""

import inspect
import sys
from collections.abc import Callable
from types import FunctionType
from typing import Annotated, Any, get_args, get_origin

import dspy

from dspy_structure.annotations import declares_annotated, resolve_annotation
from dspy_structure.errors import ContractError, warn_legacy


def composite_contract(module: dspy.Module) -> type[dspy.Signature] | None:
    """Read a deprecated non-native composite's exposed signature declaration."""
    signature = inspect.getattr_static(module, "signature", None)
    if isinstance(signature, type) and issubclass(signature, dspy.Signature):
        warn_legacy("Composite .signature contract declarations", "TypedModule[Signature]")
        return signature
    return None


def infer_contract(
    module: dspy.Module,
    *,
    path: str,
    contract_for: Callable[[dspy.Module, str], type[dspy.Signature]],
) -> type[dspy.Signature]:
    """Load deprecated source inference only when declarations are insufficient."""
    from dspy_structure.static_inference import infer_forward_contract

    return infer_forward_contract(module, path=path, contract_for=contract_for)


def attribute_contracts(module: dspy.Module) -> dict[str, type[dspy.Signature]]:
    """Read inherited class-level ``Annotated[dspy.Module, Signature]`` hints.

    Args:
        module: Native parent module whose class annotations are inspected.

    Returns:
        Attribute names mapped to exact nominal signature classes. Module
        subclasses are valid annotation bases. Plain module type hints, unrelated
        unresolved annotations and Annotated metadata containing no DSPy signature
        are ignored. Each inherited hint resolves in its declaring class's module.

    Raises:
        TypeError: An intended Annotated declaration cannot be resolved, contains
            multiple DSPy signatures, or annotates a non-module base with a
            DSPy contract.
    """
    declarations: dict[str, tuple[type[Any], Any]] = {}
    for owner in reversed(type(module).__mro__):
        for name, hint in vars(owner).get("__annotations__", {}).items():
            if not isinstance(name, str):
                raise TypeError("Class annotation names must be strings")
            declarations[name] = (owner, hint)
    contracts = {}
    for name, (owner, raw_hint) in declarations.items():
        namespace = sys.modules.get(owner.__module__)
        globalns = vars(namespace) if namespace is not None else {}
        localns = {**vars(owner), owner.__name__: owner}

        if not declares_annotated(raw_hint, globalns, localns):
            continue
        try:
            hint = resolve_annotation(raw_hint, globalns, localns)
        except TypeError as error:
            raise TypeError(f"Cannot resolve class annotations for {owner.__qualname__}.{name}") from error
        if get_origin(hint) is not Annotated:
            continue
        base, *metadata = get_args(hint)
        signatures = [item for item in metadata if isinstance(item, type) and issubclass(item, dspy.Signature)]
        if not signatures:
            continue
        if len(signatures) != 1:
            raise TypeError(f"Attribute {name!r} declares multiple DSPy signature contracts")
        if not isinstance(base, type) or not issubclass(base, dspy.Module):
            raise TypeError(f"Attribute {name!r} must annotate a DSPy Module to declare a signature contract")
        warn_legacy("Parent Annotated module contracts", "TypedModule[Signature] on the child class")
        contracts[name] = signatures[0]
    return contracts


def forward_contract(module: dspy.Module, path: str) -> type[dspy.Signature] | None:
    """Read an explicit ``Annotated[Prediction, Signature]`` return contract."""
    forward = inspect.getattr_static(module, "forward", None)
    if not isinstance(forward, FunctionType):
        return None
    annotation = forward.__annotations__.get("return")
    if annotation is None:
        return None

    owner = next(
        (cls for cls in type(module).__mro__ if vars(cls).get("forward") is forward),
        type(module),
    )
    localns = {**vars(owner), owner.__name__: owner}
    if not declares_annotated(annotation, forward.__globals__, localns):
        return None
    try:
        hint = resolve_annotation(annotation, forward.__globals__, localns)
    except TypeError as error:
        raise ContractError(path, "Cannot resolve the declared forward return contract") from error
    if get_origin(hint) is not Annotated:
        return None
    base, *metadata = get_args(hint)
    signatures = [item for item in metadata if isinstance(item, type) and issubclass(item, dspy.Signature)]
    if not signatures:
        return None
    if len(signatures) != 1 or not isinstance(base, type) or not issubclass(base, dspy.Prediction):
        raise ContractError(path, "Use exactly one signature in Annotated[dspy.Prediction, Signature]")
    warn_legacy("Annotated forward return contracts", "TypedModule[Signature] on the module class")
    return signatures[0]
