"""Establish declared or statically forwarded nominal DSPy module contracts.

Declarations take precedence over restricted nonexecuting forwarding inference.
This module neither acquires implementations nor instantiates candidate factories.
"""

import ast
import inspect
import sys
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType
from typing import Annotated, Any, get_args, get_origin, get_type_hints

import dspy

from dspy_structure.static_inference import StaticInferenceError, infer_forward_contract
from dspy_structure.typed_module import typed_contract


def get_contract(module: dspy.Module) -> type[dspy.Signature] | None:
    """Read native or generic contracts without schema or name inference.

    Args:
        module: Native module or composite declaring a signature attribute or
            a concrete ``TypedModule[Signature]`` class base.

    Returns:
        The exact DSPy signature class, or None when no contract is declared.
        A ChainOfThought's generated predictor
        signature does not identify its original external contract.

    Raises:
        TypeError: A generic contract is unresolved or invalid.
        ValueError: Generic and exposed signature declarations conflict.
    """
    signature = inspect.getattr_static(module, "signature", None)
    generic = typed_contract(module)
    if isinstance(signature, type) and issubclass(signature, dspy.Signature):
        if generic is not None and generic is not signature:
            raise ValueError("TypedModule and signature attribute declare conflicting nominal contracts")
        return signature
    return generic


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


def forward_contract(module: dspy.Module, path: str) -> type[dspy.Signature] | None:
    """Read an explicit ``Annotated[Prediction, Signature]`` return contract."""
    forward = inspect.getattr_static(module, "forward", None)
    if not isinstance(forward, FunctionType):
        return None
    annotation = forward.__annotations__.get("return")
    if annotation is None:
        return None

    def return_annotation():
        pass

    return_annotation.__annotations__ = {"return": annotation}
    owner = next(
        (cls for cls in type(module).__mro__ if vars(cls).get("forward") is forward),
        type(module),
    )
    localns = {**vars(owner), owner.__name__: owner}
    try:
        hint = get_type_hints(return_annotation, globalns=forward.__globals__, localns=localns, include_extras=True)[
            "return"
        ]
    except (NameError, TypeError, SyntaxError) as error:
        if _declares_annotated(annotation, forward.__globals__, localns):
            raise StaticInferenceError(path, "Cannot resolve the declared forward return contract") from error
        return None
    if get_origin(hint) is not Annotated:
        return None
    base, *metadata = get_args(hint)
    signatures = [item for item in metadata if isinstance(item, type) and issubclass(item, dspy.Signature)]
    if not signatures:
        return None
    if len(signatures) != 1 or not isinstance(base, type) or not issubclass(base, dspy.Prediction):
        raise StaticInferenceError(path, "Use exactly one signature in Annotated[dspy.Prediction, Signature]")
    return signatures[0]


def discover_contracts(
    student: dspy.Module,
    *,
    infer: bool = False,
    root_contract: type[dspy.Signature] | None = None,
    path: str = "root",
) -> dict[int, type[dspy.Signature]]:
    """Collect native and annotated contracts before any module is replaced.

    The prepass merges aliases by object identity so an annotation on a later
    reference applies at the first canonical occurrence. Native traversal visits
    compiled submodules too. It creates no modules and changes no student state.

    Args:
        student: Native DSPy module graph to inspect.
        infer: Require a contract for every discovered module, inferring missing
            composites through restricted source analysis. False reads declarations only.
        root_contract: Asserted external contract of a selected registered factory
            result. Its root implementation does not require source inference.
        path: Diagnostic path prefix, including the active candidate branch.

    Returns:
        Module object IDs mapped to their exact declared signature classes.
        IDs are compilation-local lookup keys, never persisted parameter names.

    Raises:
        TypeError: The student is not a DSPy module, annotations are invalid,
            or an annotated attribute is missing, class-owned, or not a module.
        ValueError: Native or aliased annotations declare conflicting nominal
            contracts for the same module object.
        StaticInferenceError: Strict analysis cannot establish a module contract
            without executing forward, or encounters recursive forwarding.
    """
    if not isinstance(student, dspy.Module):
        raise TypeError("student must be a DSPy Module")
    contracts = {}
    named_nodes = []
    # Native traversal yields a module before reading its state. Validate that
    # access first, and call the native method unbound to avoid application lookup.
    for name, module in dspy.Module.named_sub_modules(student, skip_compiled=False):
        if not isinstance(module, dspy.Module):
            continue
        module_path = path + name.removeprefix("self")
        if infer:
            lookup = inspect.getattr_static(type(module), "__getattribute__", None)
            if lookup is not object.__getattribute__ and lookup is not inspect.getattr_static(
                dspy.Module, "__getattribute__"
            ):
                raise StaticInferenceError(module_path, "Custom module attribute lookup prevents static traversal")
            state = inspect.getattr_static(type(module), "__dict__", None)
            if not isinstance(state, (GetSetDescriptorType, MemberDescriptorType)):
                raise StaticInferenceError(module_path, "Custom module state descriptors prevent static traversal")
        named_nodes.append((module_path, module))
    nodes = [module for _, module in named_nodes]
    paths = {id(module): name for name, module in named_nodes}

    def merge(module: dspy.Module, signature: type[dspy.Signature]) -> None:
        previous = contracts.get(id(module))
        if previous is not None and previous is not signature:
            raise ValueError(
                f"Conflicting nominal contracts at {paths.get(id(module), path)} for one DSPy module instance"
            )
        contracts[id(module)] = signature

    for module in nodes:
        selected_root = module is student and root_contract is not None
        generic = typed_contract(module) if selected_root else None
        if selected_root and generic is not None:
            # Registration asserts arbitrary native implementation behavior, but
            # must not override an explicit generic declaration on a typed root.
            declared = get_contract(module)
            if declared is not None:
                merge(module, declared)
        signature = root_contract if module is student and root_contract is not None else get_contract(module)
        if signature is not None:
            merge(module, signature)
        if infer and (not selected_root or generic is not None):
            declared_return = forward_contract(module, paths[id(module)])
            if declared_return is not None:
                merge(module, declared_return)
    for module in nodes:
        for name, signature in attribute_contracts(module).items():
            if name not in vars(module):
                raise TypeError(f"Annotated module attribute {name!r} must be initialized on the instance")
            child = vars(module)[name]
            if not isinstance(child, dspy.Module):
                raise TypeError(f"Annotated module attribute {name!r} must contain a DSPy Module")
            merge(child, signature)
    if infer:
        active: set[int] = set()

        def determine(module: dspy.Module, module_path: str) -> type[dspy.Signature]:
            known = contracts.get(id(module))
            if known is not None:
                return known
            # Static target paths can reach an existing native module through
            # plain object state outside native module traversal. Read its own
            # declaration before considering any source inference.
            if id(module) not in paths:
                declared = get_contract(module) or forward_contract(module, module_path)
                if declared is not None:
                    merge(module, declared)
                    return declared
            if id(module) in active:
                raise StaticInferenceError(module_path, "Recursive forwarding has no declared nominal contract")
            active.add(id(module))
            try:
                signature = infer_forward_contract(module, path=module_path, contract_for=determine)
                merge(module, signature)
                return signature
            finally:
                active.remove(id(module))

        for module_path, module in named_nodes:
            determine(module, module_path)
    return contracts
