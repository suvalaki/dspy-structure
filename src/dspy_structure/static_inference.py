"""Restricted, nonexecuting contract inference for direct forwarding modules."""

import ast
import inspect
import textwrap
from collections.abc import Callable
from types import GetSetDescriptorType, MemberDescriptorType
from typing import Any, NoReturn, get_type_hints

import dspy


class StaticInferenceError(ValueError):
    """A module's contract cannot be established safely without executing it.

    Args:
        path: Structural occurrence path identifying the unsupported module.
        reason: Concise diagnostic without source text, prompts or credentials.

    Attributes:
        path: The supplied structural occurrence path.
        reason: The supplied diagnostic reason.
    """

    def __init__(self, path: str, reason: str):
        self.path = path
        self.reason = reason
        super().__init__(
            f"Cannot determine contract at {path}: {reason}. "
            "Declare a TypedModule[Signature], native signature or Annotated contract, or use auto_discover=False."
        )


def infer_forward_contract(
    module: dspy.Module,
    *,
    path: str,
    contract_for: Callable[[dspy.Module, str], type[dspy.Signature]],
) -> type[dspy.Signature]:
    """Infer only an unchanged direct delegation to one existing native module.

    Supported bodies are ``return self.child(...)`` or a single assignment of
    that call followed by returning the assigned name, optionally after a
    docstring. Named external inputs must exactly match the delegate signature
    and be passed unchanged by keyword. An otherwise parameterless ``**kwargs``
    forward may pass that same mapping directly. No model or program is executed.

    Existing instance attributes and constant string/integer indexing into plain
    lists, dictionaries and tuples may identify the delegate. Properties, custom
    lookup/indexing and decorated methods are unsupported. Explicit named-input
    annotations must resolve to exactly the delegate field annotations; omitted
    annotations inherit the delegate contract. Annotated kwargs are unsupported.

    Args:
        module: Existing native DSPy module whose forward source is inspected.
        path: Canonical occurrence path used for diagnostic and delegate lookup.
        contract_for: Contract lookup for the existing delegate. The caller owns
            recursion and cycle detection; it must not execute the delegate.

    Returns:
        The exact nominal contract of the delegated native module.

    Raises:
        StaticInferenceError: Source or forwarding syntax is unsupported, target
            access is dynamic, or input forwarding changes the nominal interface.
    """

    def fail(reason: str) -> NoReturn:
        name = f"{type(module).__module__}.{type(module).__qualname__}"
        raise StaticInferenceError(path, name + ": " + reason)

    def instance_state(owner: Any) -> dict[str, Any]:
        attribute_lookup = inspect.getattr_static(type(owner), "__getattribute__", None)
        if attribute_lookup is not object.__getattribute__ and attribute_lookup is not inspect.getattr_static(
            dspy.Module, "__getattribute__"
        ):
            fail("delegate paths cannot use custom attribute lookup")
        descriptor = inspect.getattr_static(type(owner), "__dict__", None)
        if not isinstance(descriptor, (GetSetDescriptorType, MemberDescriptorType)):
            fail("delegate paths require plain instance attribute storage")
        return descriptor.__get__(owner, type(owner))

    if "forward" in instance_state(module):
        fail("instance-level forward overrides are unsupported")
    forward = inspect.getattr_static(type(module), "forward", None)
    if not inspect.isfunction(forward) or inspect.iscoroutinefunction(forward):
        fail("forward must be an ordinary synchronous Python method")
    if inspect.getattr_static(forward, "__wrapped__", None) is not None:
        fail("decorated forward methods are unsupported")
    if inspect.getattr_static(forward, "__signature__", None) is not None:
        fail("custom forward signature metadata is unsupported")
    try:
        source = textwrap.dedent(inspect.getsource(forward))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        fail("forward source is unavailable or cannot be parsed")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        fail("forward source must contain one ordinary method definition")
    definition = tree.body[0]
    if definition.decorator_list or definition.name != "forward" or forward.__name__ != "forward":
        fail("decorated or aliased forward methods are unsupported")
    body = definition.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        if isinstance(body[0].value.value, str):
            body = body[1:]
    if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Call):
        call = body[0].value
    elif (
        len(body) == 2
        and isinstance(body[0], ast.Assign)
        and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Name)
        and isinstance(body[0].value, ast.Call)
        and isinstance(body[1], ast.Return)
        and isinstance(body[1].value, ast.Name)
        and body[1].value.id == body[0].targets[0].id
    ):
        call = body[0].value
    else:
        fail("forward must return one delegated call unchanged, without branches or result rewriting")

    def target(node: ast.expr) -> tuple[Any, str]:
        if isinstance(node, ast.Name) and node.id == "self":
            return module, path
        if isinstance(node, ast.Attribute):
            owner, owner_path = target(node.value)
            descriptor = inspect.getattr_static(type(owner), node.attr, None)
            if descriptor is not None and inspect.getattr_static(type(descriptor), "__get__", None) is not None:
                fail("delegate paths cannot use descriptors or properties")
            state = instance_state(owner)
            if node.attr not in state:
                fail("delegate paths require existing instance attributes")
            return state[node.attr], owner_path + "." + node.attr
        if isinstance(node, ast.Subscript):
            container, container_path = target(node.value)
            index = node.slice
            if isinstance(index, ast.Constant) and type(index.value) in (str, int):
                key = index.value
            elif (
                isinstance(index, ast.UnaryOp)
                and isinstance(index.op, ast.USub)
                and isinstance(index.operand, ast.Constant)
                and type(index.operand.value) is int
            ):
                key = -index.operand.value
            else:
                fail("delegate indexing requires a constant string or integer")
            if type(container) not in (list, dict, tuple):
                fail("delegate indexing requires a plain list, dictionary or tuple")
            try:
                value = container[key]
            except (IndexError, KeyError, TypeError):
                fail("delegate index does not identify an existing module")
            return value, container_path + "[" + repr(key) + "]"
        fail("delegate target must be a static path rooted at self")

    delegate, delegate_path = target(call.func)
    if not isinstance(delegate, dspy.Module):
        fail("delegated target is not a native DSPy module")
    signature = contract_for(delegate, delegate_path)
    if not isinstance(signature, type) or not issubclass(signature, dspy.Signature):
        fail("delegate contract lookup did not return a native DSPy signature class")
    parameters = list(inspect.signature(forward, follow_wrapped=False).parameters.values())
    if not parameters or parameters[0].name != "self" or parameters[0].kind != inspect.Parameter.POSITIONAL_OR_KEYWORD:
        fail("forward must declare self followed by named inputs")
    inputs = parameters[1:]
    if call.args:
        fail("positional delegated arguments are unsupported; forward each input by its existing keyword")
    if len(inputs) == 1 and inputs[0].kind == inspect.Parameter.VAR_KEYWORD:
        if inputs[0].annotation is not inspect.Parameter.empty:
            fail("annotated kwargs forwarding is unsupported")
        if len(call.keywords) != 1 or call.keywords[0].arg is not None:
            fail("kwargs delegation must pass only the unchanged kwargs mapping")
        value = call.keywords[0].value
        if not isinstance(value, ast.Name) or value.id != inputs[0].name:
            fail("kwargs delegation must pass the same kwargs mapping unchanged")
        return signature
    if any(
        item.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        or item.default is not inspect.Parameter.empty
        for item in inputs
    ):
        fail("named forwarding inputs cannot have defaults, positional-only parameters, args or mixed kwargs")
    names = {item.name for item in inputs}
    if names != set(signature.input_fields):
        fail("forward input names do not exactly match the delegated signature")
    localns = {owner.__name__: owner for owner in type(module).__mro__}
    for owner in reversed(type(module).__mro__):
        localns.update(vars(owner))
    for item in inputs:
        if item.annotation is inspect.Parameter.empty:
            continue

        def input_annotation():
            pass

        input_annotation.__annotations__ = {"return": item.annotation}
        try:
            annotation = get_type_hints(
                input_annotation, globalns=forward.__globals__, localns=localns, include_extras=True
            )["return"]
        except (NameError, TypeError, SyntaxError):
            fail("forward input annotation cannot be resolved for " + item.name)
        if annotation != signature.input_fields[item.name].annotation:
            fail("forward input annotation conflicts with the delegated signature for " + item.name)
    if len(call.keywords) != len(names) or {item.arg for item in call.keywords} != names:
        fail("delegation must pass every signature input exactly once with the same keyword")
    if any(not isinstance(item.value, ast.Name) or item.value.id != item.arg for item in call.keywords):
        fail("delegation cannot rename, calculate or replace input values")
    return signature
