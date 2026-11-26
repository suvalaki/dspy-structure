"""Resolve a restricted annotation syntax without evaluating application code."""

import ast
import builtins
import inspect
import re
import typing
from collections import abc
from types import ModuleType
from typing import Any, ForwardRef, get_origin

_GENERICS = (
    list,
    dict,
    tuple,
    set,
    frozenset,
    type,
    typing.Annotated,
    typing.Union,
    typing.Optional,
    typing.Literal,
    typing.ClassVar,
    typing.Final,
    typing.Sequence,
    typing.Mapping,
    typing.MutableMapping,
    typing.Iterable,
    typing.Callable,
    abc.Sequence,
    abc.Mapping,
    abc.MutableMapping,
    abc.Iterable,
    abc.Callable,
) + tuple(vars(typing)[name] for name in ("List", "Dict", "Tuple", "Set", "FrozenSet", "Type"))
_UNION = vars(typing)["Union"]


def resolve_annotation(hint: Any, globalns: dict[str, Any], localns: dict[str, Any]) -> Any:
    """Resolve names, static namespace attributes and trusted typing constructs.

    Calls, comprehensions, application subscriptions and dynamic attribute access
    are rejected. Already constructed annotations are returned unchanged; their
    construction is the application's ordinary class-definition responsibility.
    """
    if isinstance(hint, ForwardRef):
        hint = hint.__forward_arg__
    if type(hint) is not str:
        return hint

    def read(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            if type(node.value) is str:
                return resolve_annotation(node.value, globalns, localns)
            return type(None) if node.value is None else node.value
        if isinstance(node, ast.Name):
            if node.id in localns:
                return localns[node.id]
            if node.id in globalns:
                return globalns[node.id]
            if node.id in vars(builtins):
                return vars(builtins)[node.id]
            raise TypeError("Annotation name is unavailable")
        if isinstance(node, ast.Attribute):
            owner = read(node.value)
            if type(owner) is not ModuleType and not isinstance(owner, type):
                raise TypeError("Annotation attributes require a module or class namespace")
            missing = object()
            value = inspect.getattr_static(owner, node.attr, missing)
            if value is missing or inspect.getattr_static(type(value), "__get__", None) is not None:
                raise TypeError("Annotation attributes cannot invoke application descriptors")
            return value
        if isinstance(node, ast.Subscript):
            base = read(node.value)
            if not any(base is allowed for allowed in _GENERICS):
                raise TypeError("Application generic subscriptions are unsupported in annotations")
            nodes = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            # Literal/Annotated string metadata is data, not a forward type name.
            arguments = []
            for index, item in enumerate(nodes):
                if (
                    isinstance(item, ast.Constant)
                    and type(item.value) is str
                    and (base is typing.Literal or (base is typing.Annotated and index > 0))
                ):
                    arguments.append(item.value)
                else:
                    arguments.append(read(item))
            argument = arguments[0] if len(arguments) == 1 else tuple(arguments)
            return base[argument]
        if isinstance(node, ast.List):
            return [read(item) for item in node.elts]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return _UNION[read(node.left), read(node.right)]
        raise TypeError("Annotation expressions cannot execute application code")

    try:
        expression = ast.parse(hint, mode="eval").body
    except SyntaxError as error:
        raise TypeError("Annotation syntax is unsupported") from error
    return read(expression)


def declares_annotated(hint: Any, globalns: dict[str, Any], localns: dict[str, Any]) -> bool:
    """Identify an intended top-level Annotated declaration without execution."""
    if get_origin(hint) is typing.Annotated:
        return True
    while type(hint) is str:
        try:
            expression = ast.parse(hint, mode="eval").body
        except SyntaxError:
            return bool(re.search(r"\bAnnotated\s*\[", hint))
        if isinstance(expression, ast.Constant) and type(expression.value) is str:
            hint = expression.value
            continue
        target = expression.value if isinstance(expression, ast.Subscript) else expression
        if isinstance(target, ast.Name) and target.id == "Annotated":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "Annotated":
            return True
        if isinstance(target, (ast.Name, ast.Attribute)):
            try:
                resolved = resolve_annotation(ast.unparse(target), globalns, localns)
            except TypeError:
                return False
            return resolved is typing.Annotated or get_origin(resolved) is typing.Annotated
        return False
    return False
