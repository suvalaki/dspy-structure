"""Native conditional resolution, branch identity, aliases and expansion limits."""

from collections import namedtuple
from types import SimpleNamespace

import dspy
import optuna
import pytest

from dspy_structure.choice import ModuleChoice
from dspy_structure.registry import ComponentRegistry
from dspy_structure.resolver import ArchitectureExpansionError, has_choices, resolve
from tests.test_registry import Contract, Deterministic, SameSchema


class Wrapper(dspy.Module):
    def __init__(self, child=None):
        super().__init__()
        self.child = child if child is not None else ModuleChoice(Contract)

    def forward(self, **kwargs):
        return self.child(**kwargs)


@pytest.fixture
def registry():
    registry = ComponentRegistry()
    registry.register(Contract, lambda: Deterministic("a"), id="a")
    registry.register(Contract, lambda: Deterministic("b"), id="b")
    registry.register(Contract, Wrapper, id="nested")
    registry.register(SameSchema, Deterministic, id="other")
    return registry


def replay(student, registry, params, **kwargs):
    return resolve(student, registry.snapshot(), optuna.trial.FixedTrial(params), **kwargs)


def test_root_and_nested_choice_and_inactive_factory(registry):
    calls = []
    registry.register(Contract, lambda: calls.append(1) or Deterministic(), id="inactive")
    student = ModuleChoice(Contract)
    metadata = []
    result = replay(student, registry, {"root": "nested", "root::nested.a:child": "b"}, decision_sink=metadata.append)
    assert result.program(text="x").answer == "b"
    assert result.selections == {"root": "nested", "root::nested.a:child": "b"}
    assert len(metadata) == 2
    assert metadata[1].visible_structure["selections"] == {"root": "nested"}
    assert metadata[0].parameter_id == metadata[0].path == "root"
    assert metadata[0].signature is Contract
    assert calls == []
    assert has_choices(student) and not has_choices(result.program)


def test_branch_qualified_identity_and_escaped_ids(registry):
    registry.register(Contract, Wrapper, id="nested/other.id")
    first = replay(ModuleChoice(Contract), registry, {"root": "nested", "root::nested.a:child": "a"})
    second = replay(
        ModuleChoice(Contract),
        registry,
        {
            "root": "nested/other.id",
            "root::nested%2Fother%2Eid.a:child": "a",
        },
    )
    assert list(first.selections)[1] != list(second.selections)[1]


def test_independent_shared_and_aliased_placeholders(registry):
    student = dspy.Module()
    student.independent = ModuleChoice(Contract)
    student.other = ModuleChoice(Contract)
    student.shared = ModuleChoice(Contract, shared_key="key")
    student.shared2 = ModuleChoice(Contract, shared_key="key", candidates=["nested", "b", "a"])
    student.alias = student.independent
    student.ordinary = Deterministic()
    student.ordinary_alias = student.ordinary
    result = replay(student, registry, {"root.a:independent": "a", "root.a:other": "b", "shared::key": "a"})
    assert result.program.independent.answer == "a"
    assert result.program.other.answer == "b"
    assert result.program.independent is result.program.alias
    assert result.program.shared is not result.program.shared2
    assert result.program.shared.answer == result.program.shared2.answer == "a"
    assert result.program.ordinary is result.program.ordinary_alias
    assert result.program.ordinary is not student.ordinary
    assert result.occurrences["root.a:alias"] == "root.a:independent"
    assert result.occurrences["root.a:shared2"] == "shared::key"
    assert isinstance(student.independent, ModuleChoice)


def test_shared_parents_do_not_tie_nested_children(registry):
    student = dspy.Module()
    student.a = ModuleChoice(Contract, shared_key="parent")
    student.b = ModuleChoice(Contract, shared_key="parent")
    result = replay(
        student,
        registry,
        {
            "shared::parent": "nested",
            "root.a:a::nested.a:child": "a",
            "root.a:b::nested.a:child": "b",
        },
    )
    assert result.program.a.child.answer == "a"
    assert result.program.b.child.answer == "b"


def test_list_dictionary_tuple_and_container_aliases(registry):
    student = dspy.Module()
    choice = ModuleChoice(Contract)
    student.parts = [choice, {"a.b": (choice, ModuleChoice(Contract)), 1: ModuleChoice(Contract)}]
    student.parts_alias = student.parts
    student.tuple_alias = student.parts[1]["a.b"]
    result = replay(
        student,
        registry,
        {
            "root.a:parts.i:0": "a",
            "root.a:parts.i:1.k:s:a%2Eb.i:1": "b",
            "root.a:parts.i:1.k:i:1": "a",
        },
    )
    assert result.program.parts is result.program.parts_alias
    assert result.program.parts[0] is result.program.parts[1]["a.b"][0]
    assert result.program.tuple_alias is result.program.parts[1]["a.b"]
    assert result.program.parts[1]["a.b"][1].answer == "b"
    assert result.program.parts[1][1].answer == "a"


@pytest.mark.parametrize("restriction,error", [(["missing"], KeyError), (["other"], ValueError)])
def test_unknown_or_nominally_wrong_candidates(registry, restriction, error):
    with pytest.raises(error):
        replay(ModuleChoice(Contract, candidates=restriction), registry, {})


def test_no_portfolio_and_canonical_subset(registry):
    with pytest.raises(ValueError, match="No eligible"):
        replay(ModuleChoice(Contract), ComponentRegistry(), {})
    metadata = []
    result = replay(
        ModuleChoice(Contract, candidates=["b", "a"]), registry, {"root": "a"}, decision_sink=metadata.append
    )
    assert [item.id for item in metadata[0].candidates] == ["a", "b"]
    assert result.program.answer == "a"


@pytest.mark.parametrize(
    "second", [ModuleChoice(Contract, shared_key="k", candidates=["a"]), ModuleChoice(SameSchema, shared_key="k")]
)
def test_incompatible_sharing_rejected(registry, second):
    student = dspy.Module()
    student.a = ModuleChoice(Contract, shared_key="k")
    student.b = second
    with pytest.raises(ValueError, match="Incompatible shared"):
        replay(student, registry, {"shared::k": "a"})


def test_fixed_trial_missing_and_ineligible_params(registry):
    with pytest.raises(ValueError):
        replay(ModuleChoice(Contract), registry, {})
    with pytest.raises(ValueError):
        replay(ModuleChoice(Contract), registry, {"root": "other"})


class InvalidTrial:
    def suggest_categorical(self, name, choices):
        return "not-valid"


def test_trial_contract_validation(registry):
    with pytest.raises(ValueError, match="ineligible"):
        resolve(ModuleChoice(Contract), registry.snapshot(), InvalidTrial())


@pytest.mark.parametrize("max_depth,max_choices", [(2, 256), (32, 1)])
def test_bounded_recursive_expansion(registry, max_depth, max_choices):
    class RecursiveTrial:
        def suggest_categorical(self, name, choices):
            return "nested"

    with pytest.raises(ArchitectureExpansionError):
        resolve(
            ModuleChoice(Contract), registry.snapshot(), RecursiveTrial(), max_depth=max_depth, max_choices=max_choices
        )
    # Repeated nominal contracts may terminate in a selected leaf.
    assert (
        replay(ModuleChoice(Contract), registry, {"root": "nested", "root::nested.a:child": "a"}).program.child.answer
        == "a"
    )


def test_cycle_traversal_and_no_choice(registry):
    student = Deterministic()
    student.parent = student
    student.items = []
    student.items.append(student.items)
    result = replay(student, registry, {})
    assert result.program.parent is result.program
    assert result.program.items[0] is result.program.items
    assert result.selections == result.occurrences == {}


@pytest.mark.parametrize("container", [lambda choice: {choice}, lambda choice: SimpleNamespace(choice=choice)])
def test_hidden_unsupported_locations_fail(registry, container):
    student = dspy.Module()
    student.hidden = container(ModuleChoice(Contract))
    with pytest.raises(TypeError, match="unsupported"):
        has_choices(student)
    with pytest.raises(TypeError, match="unsupported"):
        replay(student, registry, {})


def test_hidden_slotted_object_and_nonstructural_dictionary_key(registry):
    class SlotContainer:
        __slots__ = "choice"

        def __init__(self):
            self.choice = ModuleChoice(Contract)

    student = Deterministic()
    student.hidden = SlotContainer()
    with pytest.raises(TypeError, match="unsupported"):
        replay(student, registry, {})
    student.hidden = {0.5: "ordinary data"}
    result = replay(student, registry, {})
    assert result.program.hidden == {0.5: "ordinary data"}


def test_custom_tuple_state_type_preserved_and_hidden_choices_rejected(registry):
    record = namedtuple("Record", ["data"])
    student = Deterministic()
    student.record = record(data=[1, 2])
    result = replay(student, registry, {})
    assert type(result.program.record) is record
    assert result.program.record.data == [1, 2]
    student.record = record(data=ModuleChoice(Contract))
    with pytest.raises(TypeError, match="unsupported"):
        replay(student, registry, {})


def test_hidden_choices_detected_in_mixed_and_inherited_private_slots(registry):
    class BaseContainer:
        __slots__ = ("__choice", "uninitialized")

        def __init__(self):
            self.__choice = ModuleChoice(Contract)

    class MixedContainer(BaseContainer):
        __slots__ = ("__dict__", "__weakref__")

        def __init__(self):
            super().__init__()
            self.regular = "ordinary state"

    student = dspy.Module()
    student.hidden = MixedContainer()
    with pytest.raises(TypeError, match="unsupported"):
        has_choices(student)
    with pytest.raises(TypeError, match="unsupported"):
        replay(student, registry, {})


@pytest.mark.parametrize("base", [dict, list, tuple, set, frozenset])
def test_container_subclass_attributes_cannot_hide_unresolved_choices(registry, base):
    class HiddenContainer(base):
        pass

    student = dspy.Module()
    student.hidden = HiddenContainer()
    student.hidden.choice = ModuleChoice(Contract)
    with pytest.raises(TypeError, match="unsupported"):
        has_choices(student)
    with pytest.raises(TypeError, match="unsupported"):
        replay(student, registry, {})


def test_unsupported_dictionary_key_and_tuple_cycle(registry):
    student = dspy.Module()
    student.hidden = {object(): ModuleChoice(Contract)}
    with pytest.raises(TypeError, match=r"dictionary|dictionaries"):
        replay(student, registry, {})
    student = dspy.Module()
    sequence = []
    student.circular = (sequence,)
    sequence.append(student.circular)
    result = replay(student, registry, {})
    assert result.program.circular[0][0] is result.program.circular
    sequence.append(ModuleChoice(Contract))
    with pytest.raises(TypeError, match="Cyclic tuples"):
        replay(student, registry, {})


def test_invalid_root_and_limits(registry):
    with pytest.raises(TypeError, match="student"):
        has_choices(object())
    with pytest.raises(TypeError, match="student"):
        replay(object(), registry, {})
    with pytest.raises(ValueError, match="limits"):
        replay(ModuleChoice(Contract), registry, {}, max_depth=0)
