"""Read explicit nominal contracts from native DSPy modules and type annotations.

This module discovers declared contracts, not implementations or source code.
It neither instantiates candidates nor imports an optimization engine.
"""

import ast
import sys
from typing import Annotated, Any, get_args, get_origin, get_type_hints

import dspy


def get_contract(module: dspy.Module) -> type[dspy.Signature] | None:
    """Read an exposed native ``signature`` without schema or name inference.

    Args:
        module: Native module or composite exposing a ``signature`` attribute.

    Returns:
        The exact DSPy signature class, or None when the attribute is absent,
        a string, or other metadata. A ChainOfThought's generated predictor
        signature does not identify its original external contract.
    """
    signature = getattr(module, "signature", None)
    if isinstance(signature, type) and issubclass(signature, dspy.Signature):
        return signature
    return None


def _declares_annotated(hint: Any, globalns: dict[str, Any], localns: dict[str, Any]) -> bool:
    """Recognize explicit Annotated syntax without evaluating annotations."""
    if get_origin(hint) is Annotated:
        return True
    while isinstance(hint, str):
        try:
            expression = ast.parse(hint, mode="eval").body
        except SyntaxError:
            return False
        if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
            hint = expression.value
            continue
        if not isinstance(expression, ast.Subscript):
            return False
        target = expression.value
        if isinstance(target, ast.Name):
            return target.id == "Annotated" or localns.get(target.id, globalns.get(target.id)) is Annotated
        return isinstance(target, ast.Attribute) and target.attr == "Annotated"
    return False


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

        def annotated_attribute():
            pass

        annotated_attribute.__annotations__ = {"return": raw_hint}
        try:
            hint = get_type_hints(annotated_attribute, globalns=globalns, localns=localns, include_extras=True)[
                "return"
            ]
        except (NameError, TypeError, SyntaxError) as error:
            if _declares_annotated(raw_hint, globalns, localns):
                raise TypeError(f"Cannot resolve class annotations for {owner.__qualname__}.{name}") from error
            continue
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
        contracts[name] = signatures[0]
    return contracts


def discover_contracts(student: dspy.Module) -> dict[int, type[dspy.Signature]]:
    """Collect native and annotated contracts before any module is replaced.

    The prepass merges aliases by object identity so an annotation on a later
    reference applies at the first canonical occurrence. Native traversal visits
    compiled submodules too. It creates no modules and changes no student state.

    Args:
        student: Native DSPy module graph to inspect.

    Returns:
        Module object IDs mapped to their exact declared signature classes.
        IDs are compilation-local lookup keys, never persisted parameter names.

    Raises:
        TypeError: The student is not a DSPy module, annotations are invalid,
            or an annotated attribute is missing, class-owned, or not a module.
        ValueError: Native or aliased annotations declare conflicting nominal
            contracts for the same module object.
    """
    if not isinstance(student, dspy.Module):
        raise TypeError("student must be a DSPy Module")
    contracts = {}
    nodes = [module for _, module in student.named_sub_modules(skip_compiled=False) if isinstance(module, dspy.Module)]

    def merge(module: dspy.Module, signature: type[dspy.Signature]) -> None:
        previous = contracts.get(id(module))
        if previous is not None and previous is not signature:
            raise ValueError("Conflicting nominal contracts for one DSPy module instance")
        contracts[id(module)] = signature

    for module in nodes:
        signature = get_contract(module)
        if signature is not None:
            merge(module, signature)
    for module in nodes:
        for name, signature in attribute_contracts(module).items():
            if name not in vars(module):
                raise TypeError(f"Annotated module attribute {name!r} must be initialized on the instance")
            child = vars(module)[name]
            if not isinstance(child, dspy.Module):
                raise TypeError(f"Annotated module attribute {name!r} must contain a DSPy Module")
            merge(child, signature)
    return contracts
