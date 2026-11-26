"""Restricted annotation reading never evaluates application expressions."""

import typing
from types import SimpleNamespace
from typing import Annotated, ForwardRef, get_args, get_origin

import dspy
import pytest

from dspy_structure.annotations import declares_annotated, resolve_annotation


class Contract(dspy.Signature):
    answer: str = dspy.OutputField()


def namespaces():
    return {"typing": typing, "dspy": dspy, "Contract": Contract, "Annotated": Annotated}, {}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("int", int),
        ("'int'", int),
        ("list['int']", list[int]),
        ("dict[str, list[int]]", dict[str, list[int]]),
        ("typing.List[int]", list[int]),
        ("int | None", int | None),
        ("typing.Optional[str]", str | None),
        ("tuple[int, ...]", tuple[int, ...]),
        ("typing.Callable[[int, str], bool]", typing.Callable[[int, str], bool]),
    ],
)
def test_trusted_type_syntax(text, expected):
    result = resolve_annotation(text, *namespaces())
    if text == "typing.List[int]":
        assert get_origin(result) is list and get_args(result) == (int,)
    else:
        assert result == expected


def test_actual_forwardrefs_local_aliases_and_metadata_are_preserved():
    globalns, localns = namespaces()
    localns["Input"] = int
    assert resolve_annotation(ForwardRef("Input"), globalns, localns) is int
    hint = resolve_annotation("Annotated[dspy.Module, Contract, 'description']", globalns, localns)
    assert get_args(hint) == (dspy.Module, Contract, "description")
    assert resolve_annotation("typing.Literal['a', 1]", globalns, localns) == typing.Literal["a", 1]
    assert resolve_annotation(int, globalns, localns) is int


def test_calls_and_application_subscription_are_never_invoked():
    events = []

    def dangerous():
        events.append("call")
        return Contract

    class Dynamic:
        def __class_getitem__(cls, item):
            events.append("subscription")
            return int

    globalns, localns = namespaces()
    globalns.update(dangerous=dangerous, Dynamic=Dynamic)
    for text in ("dangerous()", "Annotated[dspy.Module, dangerous()]", "Dynamic[int]", "[dangerous()]"):
        with pytest.raises(TypeError):
            resolve_annotation(text, globalns, localns)
    assert events == []


def test_dynamic_attribute_owners_and_class_properties_are_not_evaluated():
    events = []

    class Dynamic:
        @property
        def contract(self):
            events.append("property")
            return Contract

    globalns, localns = namespaces()
    globalns.update(Dynamic=Dynamic, instance=Dynamic(), namespace=SimpleNamespace(contract=Contract))
    for text in ("Dynamic.contract", "instance.contract", "namespace.contract", "dspy.nonexistent"):
        with pytest.raises(TypeError):
            resolve_annotation(text, globalns, localns)
    assert events == []


@pytest.mark.parametrize("text", ["UnknownName", "list[", "int + str", "lambda: int", "[x for x in []]"])
def test_unavailable_or_executable_syntax_is_explicitly_unsupported(text):
    with pytest.raises(TypeError):
        resolve_annotation(text, *namespaces())


def test_annotated_detection_skips_unrelated_expressions_and_keeps_aliases():
    globalns, localns = namespaces()
    hint = Annotated[dspy.Module, Contract]
    localns.update(Alias=hint, Ann=Annotated)
    for declaration in (
        hint,
        "Alias",
        "Ann[dspy.Module, Contract]",
        "'Annotated[dspy.Module, Contract]'",
        "typing.Annotated[dspy.Module, Contract]",
        "Annotated[",
    ):
        assert declares_annotated(declaration, globalns, localns)
    for unrelated in (int, "MissingClient", "dangerous()", "typing.Missing", "list[int]", "bad["):
        assert not declares_annotated(unrelated, globalns, localns)


def test_union_does_not_use_an_application_metaclass_operator():
    events = []

    class Meta(type):
        def __or__(cls, other):
            events.append("operator")
            return int

    class Value(metaclass=Meta):
        pass

    assert get_args(resolve_annotation("Value | None", {"Value": Value}, {})) == (Value, type(None))
    assert events == []
